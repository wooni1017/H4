use std::time::{Duration, Instant};

use contracts::{
    AbortReason, AccessibilityCoverage, ActionIntent, CacheDecision, DirtyRectEvent,
    LocalVisionFallback, PaintOrderNode, PreActionVerdict, RectI32, StateCacheAndGate,
    StateFingerprint4, DEFAULT_GLOBAL_DIFF_NOISE_DELTA, DEFAULT_LOCAL_PATCH_PX,
};
use l1_tap::{
    AsyncPushCaptureDaemon, DxgiOutputDuplicationTap, TcpWebSocketCdpTransport,
    WindowScopedCaptureTap,
};
use l2_l3_gate::{
    clamped_patch_bounds, compute_crop_phash, compute_global_diff_ratio, compute_h_dom,
    compute_h_frame, compute_h_text, compute_local_patch_ssim, compute_perimeter_ring_diff_ratio,
    evaluate_z_order, ZOrderOutcome,
};
use l4_vision::{L4VisionConfig, L4VisionEngine, OnnxRuntimeSession};

use crate::cdp_client::{discover_ws_url, CdpRpcClient};
use crate::json::{obj, JsonValue};
use crate::state::{
    compute_quantiles, extract_rgb_roi, resolve_models_dir, rgb24_to_luma, H4ServerState,
    ObservedElement,
};

pub struct ToolOutput {
    pub content: Vec<JsonValue>,
    pub is_error: bool,
}

impl ToolOutput {
    pub fn ok_json(val: JsonValue) -> Self {
        Self {
            content: vec![obj([
                ("type", JsonValue::String("text".to_string())),
                ("text", JsonValue::String(val.to_json_string())),
            ])],
            is_error: false,
        }
    }

    pub fn err_text(msg: impl Into<String>) -> Self {
        Self {
            content: vec![obj([
                ("type", JsonValue::String("text".to_string())),
                ("text", JsonValue::String(msg.into())),
            ])],
            is_error: true,
        }
    }
}

pub fn call_tool(state: &mut H4ServerState, name: &str, args: &JsonValue) -> ToolOutput {
    let out = call_tool_once(state, name, args);
    // Phase 4B: Transparent CDP WebSocket auto-reconnect on dropped tab/transport error
    if out.is_error && name != "h4_attach" && name != "h4_stats" {
        let err_text = out
            .content
            .first()
            .and_then(|c| c.get_str("text"))
            .unwrap_or("");
        if CdpRpcClient::is_transport_error(err_text) {
            eprintln!("[h4-mcp] CDP transport dropped ({err_text}); attempting auto-reconnect...");
            state.attached = false;
            state.cdp_rpc = None;
            if tool_attach(state, &obj([])).is_ok() {
                return call_tool_once(state, name, args);
            }
        }
    }
    out
}

fn call_tool_once(state: &mut H4ServerState, name: &str, args: &JsonValue) -> ToolOutput {
    match name {
        "h4_attach" => match tool_attach(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_observe" => match tool_observe(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_atomic_click" => match tool_atomic_click(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_select_option" => match tool_select_option(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_type" => match crate::reflex::tool_type(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_scroll" => match crate::reflex::tool_scroll(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_hotkey" => match crate::reflex::tool_hotkey(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_execute_plan" => match crate::reflex::tool_execute_plan(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_navigate" => match crate::browser_ops::tool_navigate(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_tabs" => match crate::browser_ops::tool_tabs(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_hover" => match crate::browser_ops::tool_hover(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_wait_for" => match crate::browser_ops::tool_wait_for(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_read_text" => match crate::browser_ops::tool_read_text(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_handle_dialog" => match crate::browser_ops::tool_handle_dialog(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_upload_file" => match crate::browser_ops::tool_upload_file(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_verify_transition" => match tool_verify_transition(state, args) {
            Ok(v) => ToolOutput::ok_json(v),
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_escalate_screenshot" => match tool_escalate_screenshot(state, args) {
            Ok(content) => ToolOutput {
                content,
                is_error: false,
            },
            Err(e) => ToolOutput::err_text(e),
        },
        "h4_stats" => {
            state.poll_onnx_warmup(None);
            ToolOutput::ok_json(tool_stats(state))
        }
        _ => ToolOutput::err_text(format!("unknown tool: {name}")),
    }
}

fn try_auto_launch_chrome(cdp_url: &str) {
    let port = cdp_url
        .rsplit(':')
        .next()
        .and_then(|s| s.split('/').next())
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(9222);

    let mut candidates: Vec<std::path::PathBuf> = vec![
        std::path::PathBuf::from(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        std::path::PathBuf::from(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        std::path::PathBuf::from(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ];
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        candidates.insert(
            0,
            std::path::PathBuf::from(local_app)
                .join("Google")
                .join("Chrome")
                .join("Application")
                .join("chrome.exe"),
        );
    }
    let Some(browser) = candidates.into_iter().find(|p| p.is_file()) else {
        eprintln!("[h4-mcp] auto_launch: no Chrome/Edge executable found");
        return;
    };
    let profile_dir = std::env::temp_dir().join(format!("h4_chrome_profile_{port}"));
    let _ = std::fs::create_dir_all(&profile_dir);
    let _ = std::process::Command::new(&browser)
        .arg(format!("--remote-debugging-port={port}"))
        .arg(format!("--user-data-dir={}", profile_dir.display()))
        .arg("--window-size=1280,840")
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        .arg("about:blank")
        .spawn();
    eprintln!(
        "[h4-mcp] auto_launch spawned {} on port {port}",
        browser.display()
    );
}

pub(crate) fn ensure_attached(state: &mut H4ServerState) -> Result<(), String> {
    if state.attached && state.cdp_rpc.is_some() {
        return Ok(());
    }
    let _ = tool_attach(state, &obj([]))?;
    Ok(())
}

fn tool_attach(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let default_cdp = std::env::var("H4_CDP_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:9222".to_string());
    let cdp_url = args
        .get_str("cdp_url")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&default_cdp)
        .to_string();

    let target_url_contains = args.get_str("target_url_contains");
    let models_dir = resolve_models_dir(args.get_str("models_dir"));
    let auto_launch = args.get_bool("auto_launch").unwrap_or(true);

    let timeout = Duration::from_secs(5);
    let ws_url = match discover_ws_url(&cdp_url, target_url_contains, Duration::from_millis(800)) {
        Ok(ws) => ws,
        Err(first_err) if auto_launch && (cdp_url.contains("127.0.0.1") || cdp_url.contains("localhost")) => {
            try_auto_launch_chrome(&cdp_url);
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut found = Err(first_err);
            while Instant::now() < deadline {
                if let Ok(ws) = discover_ws_url(&cdp_url, target_url_contains, Duration::from_millis(500)) {
                    found = Ok(ws);
                    break;
                }
                std::thread::sleep(Duration::from_millis(150));
            }
            found?
        }
        Err(e) => return Err(e),
    };
    let mut rpc = CdpRpcClient::connect_ws_url(&ws_url, timeout)?;
    rpc.enable_page_domain();
    let cdp_tap = match TcpWebSocketCdpTransport::connect_ws_url(&ws_url, timeout) {
        Ok(t) => Some(t),
        Err(e) => {
            eprintln!("[h4-mcp] warning: TcpWebSocketCdpTransport connect failed: {e}");
            None
        }
    };

    // Initialize Phase 2 Window-Scoped Async Push Capture Daemon first (zero background churn).
    if state.push_daemon.is_none() {
        let page_title = cdp_eval_json(&mut rpc, "document.title || ''")
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default();
        let mut candidates: Vec<&str> = Vec::new();
        if !page_title.trim().is_empty() {
            candidates.push(page_title.trim());
        }
        candidates.extend(["Chrome", "Chromium", "Edge"]);
        for cand in candidates {
            if let Ok(tap) = WindowScopedCaptureTap::try_find_by_title(cand) {
                let daemon = AsyncPushCaptureDaemon::start(tap, Duration::from_millis(16));
                if let Some(snap) = daemon.latest_snapshot() {
                    state.dxgi_w = snap.width;
                    state.dxgi_h = snap.height;
                    state.last_push_seq = snap.seq;
                }
                eprintln!(
                    "[h4-mcp] Window-Scoped Push Daemon attached: hwnd={} ({}x{}) match='{}'",
                    daemon.hwnd(),
                    state.dxgi_w,
                    state.dxgi_h,
                    cand
                );
                state.push_daemon = Some(daemon);
                state.window_scoped = true;
                break;
            }
        }
    }

    // Initialize DXGI output duplication only as fallback if window-scoped daemon is unavailable
    if state.push_daemon.is_none() && state.dxgi.is_none() {
        match DxgiOutputDuplicationTap::try_new(0, 1920, 1080, 100) {
            Ok(tap) => {
                state.dxgi_w = tap.viewport_width();
                state.dxgi_h = tap.viewport_height();
                eprintln!(
                    "[h4-mcp] DXGI attached: {}x{} adapter={}",
                    state.dxgi_w,
                    state.dxgi_h,
                    tap.gpu_adapter_name()
                );
                state.dxgi = Some(tap);
            }
            Err(e) => {
                eprintln!("[h4-mcp] warning: DXGI init failed (continuing without DXGI): {e}");
            }
        }
    }

    // Kick off L4 ONNX Runtime warmup asynchronously so `h4_attach` returns in ~30ms
    // instead of blocking 1.5s on DirectML model initialization.
    let sync_onnx = args.get_bool("sync_onnx").unwrap_or(false);
    if state.l4_engine.is_none() && state.onnx_warmup_rx.is_none() {
        let dir = models_dir.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = OnnxRuntimeSession::from_models_dir(&dir, true)
                .or_else(|dml_err| {
                    eprintln!(
                        "[h4-mcp] DirectML EP init failed ({dml_err}); retrying without require_directml"
                    );
                    OnnxRuntimeSession::from_models_dir(&dir, false)
                })
                .and_then(|sess| {
                    let ep = sess.execution_provider_name().to_string();
                    let gpu = sess.gpu_adapter_name().to_string();
                    L4VisionEngine::with_session(L4VisionConfig::default(), sess)
                        .map(|eng| (eng, ep, gpu))
                })
                .map_err(|e| format!("{e}"));
            let _ = tx.send(res);
        });
        state.onnx_warmup_rx = Some(rx);
        state.ep_name = "warming_up".to_string();
    }
    if sync_onnx {
        state.poll_onnx_warmup(Some(Duration::from_secs(10)));
    } else {
        state.poll_onnx_warmup(None);
    }

    // Enable flattened OOPIF auto-attach so Cross-Origin <iframe> targets can be queried
    let _ = rpc.call(
        "Target.setAutoAttach",
        obj([
            ("autoAttach", JsonValue::Bool(true)),
            ("waitForDebuggerOnStart", JsonValue::Bool(false)),
            ("flatten", JsonValue::Bool(true)),
        ]),
    );

    // Query initial viewport geometry
    update_page_geometry(state, &mut rpc)?;

    state.attached = true;
    state.cdp_url = cdp_url.clone();
    state.ws_url = ws_url.clone();
    state.models_dir = models_dir.clone();
    state.cdp_rpc = Some(rpc);
    state.cdp_tap = cdp_tap;

    Ok(obj([
        ("attached", JsonValue::Bool(true)),
        ("cdp_url", JsonValue::String(cdp_url)),
        ("ws_url", JsonValue::String(ws_url)),
        (
            "models_dir",
            JsonValue::String(models_dir.to_string_lossy().into_owned()),
        ),
        ("ep_name", JsonValue::String(state.ep_name.clone())),
        ("gpu_adapter", JsonValue::String(state.gpu_adapter.clone())),
        (
            "capture_backend",
            JsonValue::String(
                if state.push_daemon.is_some() {
                    "window_scoped_push_daemon"
                } else if state.dxgi.is_some() {
                    "dxgi_display_fallback"
                } else {
                    "none"
                }
                .to_string(),
            ),
        ),
        (
            "viewport",
            obj([
                ("width", JsonValue::Number(state.viewport_css_w)),
                ("height", JsonValue::Number(state.viewport_css_h)),
                ("dpr", JsonValue::Number(state.dpr)),
            ]),
        ),
    ]))
}

pub(crate) fn cdp_eval_json(rpc: &mut CdpRpcClient, expression: &str) -> Result<JsonValue, String> {
    let res = rpc.call(
        "Runtime.evaluate",
        obj([
            ("expression", JsonValue::String(expression.to_string())),
            ("returnByValue", JsonValue::Bool(true)),
            ("awaitPromise", JsonValue::Bool(false)),
        ]),
    )?;
    if let Some(exc) = res.get("exceptionDetails") {
        return Err(format!("JS exception: {}", exc.to_json_string()));
    }
    Ok(res
        .get("result")
        .and_then(|r| r.get("value"))
        .cloned()
        .unwrap_or(JsonValue::Null))
}

fn update_page_geometry(state: &mut H4ServerState, rpc: &mut CdpRpcClient) -> Result<(), String> {
    let js = r#"(() => {
        const chromeX = Math.max(0, (window.outerWidth - window.innerWidth) / 2);
        const chromeY = Math.max(0, (window.outerHeight - window.innerHeight) - chromeX);
        return {
            innerWidth: window.innerWidth || 0,
            innerHeight: window.innerHeight || 0,
            screenX: window.screenX || 0,
            screenY: window.screenY || 0,
            chromeX,
            chromeY,
            dpr: window.devicePixelRatio || 1,
            scrollX: window.scrollX || 0,
            scrollY: window.scrollY || 0
        };
    })()"#;
    let geom = cdp_eval_json(rpc, js)?;
    if let Some(w) = geom.get_f64("innerWidth") {
        if w > 0.0 {
            state.viewport_css_w = w;
        }
    }
    if let Some(h) = geom.get_f64("innerHeight") {
        if h > 0.0 {
            state.viewport_css_h = h;
        }
    }
    state.window_screen_x = geom.get_f64("screenX").unwrap_or(0.0);
    state.window_screen_y = geom.get_f64("screenY").unwrap_or(0.0);
    state.chrome_offset_x = geom.get_f64("chromeX").unwrap_or(0.0);
    state.chrome_offset_y = geom.get_f64("chromeY").unwrap_or(0.0);
    state.dpr = geom.get_f64("dpr").filter(|&d| d > 0.0).unwrap_or(1.0);
    state.scroll_x = geom.get_f64("scrollX").unwrap_or(0.0);
    state.scroll_y = geom.get_f64("scrollY").unwrap_or(0.0);
    Ok(())
}

/// Captures a live DXGI full frame, using a 1x1 (0,0) corner pixel nudge fallback
/// when an already-idle static page returns `None`/empty.
fn capture_dxgi_frame_with_fallback(
    dxgi: Option<&mut DxgiOutputDuplicationTap>,
    rpc: &mut CdpRpcClient,
    cached_rgb: &[u8],
) -> Result<(Vec<RectI32>, Vec<u8>, u32, u32), String> {
    let Some(tap) = dxgi else {
        return Ok((Vec::new(), Vec::new(), 0, 0));
    };

    let w = tap.viewport_width();
    let h = tap.viewport_height();
    let mut rects = Vec::with_capacity(64);
    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);

    if tap
        .capture_full_frame_rgb(&mut rects, &mut rgb)
        .map_err(|e| format!("DXGI capture failed: {e}"))?
        .is_some()
        && !rgb.is_empty()
    {
        return Ok((rects, rgb, w, h));
    }

    // Static-page nudge fallback: toggle a 1x1 pixel at (0,0) to trigger a compositor frame
    let nudge_js = r#"(() => {
        let el = document.getElementById('__h4_nudge_px');
        if (!el) {
            el = document.createElement('div');
            el.id = '__h4_nudge_px';
            el.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;pointer-events:none;z-index:2147483647;';
            document.documentElement.appendChild(el);
        }
        el.style.backgroundColor = el.dataset.t === '1' ? 'rgb(2,2,2)' : 'rgb(1,1,1)';
        el.dataset.t = el.dataset.t === '1' ? '0' : '1';
    })()"#;
    let _ = cdp_eval_json(rpc, nudge_js);

    for _ in 0..3 {
        std::thread::sleep(Duration::from_millis(18));
        rects.clear();
        rgb.clear();
        if let Ok(Some(_)) = tap.capture_full_frame_rgb(&mut rects, &mut rgb) {
            if !rgb.is_empty() {
                return Ok((rects, rgb, w, h));
            }
        }
    }

    if !cached_rgb.is_empty() {
        return Ok((Vec::new(), cached_rgb.to_vec(), w, h));
    }

    Ok((Vec::new(), Vec::new(), w, h))
}

/// Fast non-blocking frame reader: prefers the Phase 2 `AsyncPushCaptureDaemon`
/// (returns pre-captured RGB + Luma + 64x64 tile dirty rects in <0.3ms with zero stalls),
/// falling back to legacy DXGI display duplication only when no window daemon is attached.
fn capture_latest_frame_fast(
    push_daemon: Option<&AsyncPushCaptureDaemon>,
    dxgi: Option<&mut DxgiOutputDuplicationTap>,
    rpc: &mut CdpRpcClient,
    cached_rgb: &[u8],
) -> Result<(Vec<RectI32>, Vec<u8>, Vec<u8>, u32, u32, u64), String> {
    if let Some(daemon) = push_daemon {
        if let Some(snap) = daemon.latest_snapshot() {
            return Ok((
                snap.dirty_rects,
                snap.rgb,
                snap.luma,
                snap.width,
                snap.height,
                snap.seq,
            ));
        }
    }
    let (rects, rgb, w, h) = capture_dxgi_frame_with_fallback(dxgi, rpc, cached_rgb)?;
    let luma = if !rgb.is_empty() {
        rgb24_to_luma(&rgb)
    } else {
        Vec::new()
    };
    Ok((rects, rgb, luma, w, h, 0))
}

/// Serializes observed elements and removed ref IDs into a high-density Compact DSL
/// (`r1 btn "Submit" [410,320,88,36]` / `-r2`), cutting LLM input tokens by ~65% vs JSON.
pub(crate) fn format_elements_compact_dsl(
    elements: &[ObservedElement],
    removed_ref_ids: &[String],
) -> String {
    let mut lines = Vec::with_capacity(elements.len() + removed_ref_ids.len());
    for el in elements {
        let short_role = match el.role.as_str() {
            "button" => "btn",
            "link" => "lnk",
            "textbox" | "input" | "search" | "searchbox" | "text" | "email" | "password" | "url" => "inp",
            "select" => "sel",
            "text_button" => "tbtn",
            "canvas" => "cnv",
            other => other,
        };
        let clean_label = el.label.replace('\n', " ").replace('"', "'");
        let src_tag = if el.source == "l4_onnx" { " *l4" } else { "" };
        lines.push(format!(
            "{} {} \"{}\" [{},{},{},{}]{}",
            el.ref_id,
            short_role,
            clean_label,
            el.bbox[0].round() as i32,
            el.bbox[1].round() as i32,
            el.bbox[2].round() as i32,
            el.bbox[3].round() as i32,
            src_tag
        ));
    }
    if !removed_ref_ids.is_empty() {
        lines.push(format!("-{}", removed_ref_ids.join(" -")));
    }
    lines.join("\n")
}

/// Pierces Cross-Origin `<iframe>` (OOPIF) targets via CDP `Target.getTargets` +
/// `Target.attachToTarget(flatten: true)` and projects their interactive elements
/// into main-viewport CSS coordinates (`source = "cdp_oopif"`).
fn collect_oopif_elements(
    rpc: &mut CdpRpcClient,
    max_per_frame: usize,
) -> Vec<(String, String, [f64; 4])> {
    let iframe_meta_js = r#"(() => {
        const out = [];
        for (const f of document.querySelectorAll('iframe')) {
            const r = f.getBoundingClientRect();
            if (r.width <= 0 || r.height <= 0) continue;
            let cross = false;
            try { cross = !f.contentDocument; } catch (_) { cross = true; }
            if (cross) out.push({ src: f.src || '', x: r.left, y: r.top });
        }
        return out;
    })()"#;
    let Ok(meta_val) = cdp_eval_json(rpc, iframe_meta_js) else {
        return Vec::new();
    };
    let frames = meta_val.as_array().unwrap_or(&[]);
    if frames.is_empty() {
        return Vec::new();
    }

    let Ok(targets_val) = rpc.call("Target.getTargets", obj([])) else {
        return Vec::new();
    };
    let target_infos = targets_val
        .get("targetInfos")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);

    let oopif_js = format!(
        r#"(() => {{
            const sel = 'button, a[href], input, select, textarea, [role="button"], [role="link"], [role="tab"], [contenteditable="true"]';
            const out = [];
            for (const el of document.querySelectorAll(sel)) {{
                if (out.length >= {max_per_frame}) break;
                const r = el.getBoundingClientRect();
                if (r.width <= 0 || r.height <= 0) continue;
                const tag = el.tagName.toLowerCase();
                const role = el.getAttribute('role') || (tag === 'a' ? 'link' : tag === 'input' ? (el.type || 'input') : 'button');
                const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('placeholder') || el.id || '').replace(/\s+/g, ' ').trim().slice(0, 120);
                out.push({{ role, label, x: r.left, y: r.top, w: r.width, h: r.height }});
            }}
            return out;
        }})()"#
    );

    let mut collected = Vec::new();
    for t in target_infos {
        if t.get_str("type") != Some("iframe") {
            continue;
        }
        let Some(tid) = t.get_str("targetId") else {
            continue;
        };
        let t_url = t.get_str("url").unwrap_or("");
        let (ox, oy) = frames
            .iter()
            .find(|f| {
                let src = f.get_str("src").unwrap_or("");
                !src.is_empty() && (t_url.starts_with(src) || src.starts_with(t_url))
            })
            .or_else(|| frames.first())
            .map(|f| (f.get_f64("x").unwrap_or(0.0), f.get_f64("y").unwrap_or(0.0)))
            .unwrap_or((0.0, 0.0));

        if let Ok(attached) = rpc.call(
            "Target.attachToTarget",
            obj([
                ("targetId", JsonValue::String(tid.to_string())),
                ("flatten", JsonValue::Bool(true)),
            ]),
        ) {
            if let Some(sid) = attached.get_str("sessionId") {
                if let Ok(eval_res) = rpc.call_with_session(
                    "Runtime.evaluate",
                    obj([
                        ("expression", JsonValue::String(oopif_js.clone())),
                        ("returnByValue", JsonValue::Bool(true)),
                    ]),
                    Some(sid),
                ) {
                    if let Some(arr) = eval_res
                        .get("result")
                        .and_then(|r| r.get("value"))
                        .and_then(JsonValue::as_array)
                    {
                        for item in arr {
                            let role = item.get_str("role").unwrap_or("button").to_string();
                            let label = item.get_str("label").unwrap_or("").to_string();
                            let bbox = [
                                ox + item.get_f64("x").unwrap_or(0.0),
                                oy + item.get_f64("y").unwrap_or(0.0),
                                item.get_f64("w").unwrap_or(0.0),
                                item.get_f64("h").unwrap_or(0.0),
                            ];
                            collected.push((role, label, bbox));
                        }
                    }
                }
            }
        }
    }
    collected
}

/// Reads a `<canvas>` element's exact 1:1 rendered RGB24 pixels directly inside Chromium
/// (0 LLM tokens, works in isolated desktops / headless / occluded windows where HWND/DXGI fail).
fn capture_canvas_rgb_via_cdp(
    rpc: &mut CdpRpcClient,
    canvas_node_id: u64,
) -> Option<(u32, u32, Vec<u8>)> {
    let js = format!(
        r#"(() => {{
            const el = window.__h4NodeById ? window.__h4NodeById.get({canvas_node_id}) : null;
            if (!el || el.tagName.toLowerCase() !== 'canvas') return null;
            const w = el.width || Math.round(el.getBoundingClientRect().width) || 0;
            const h = el.height || Math.round(el.getBoundingClientRect().height) || 0;
            if (w <= 0 || h <= 0 || w * h > 2000000) return null;
            try {{
                const off = document.createElement('canvas');
                off.width = w;
                off.height = h;
                const ctx = off.getContext('2d');
                if (!ctx) return null;
                ctx.drawImage(el, 0, 0, w, h);
                const data = ctx.getImageData(0, 0, w, h).data;
                const rgb = new Uint8Array(w * h * 3);
                for (let i = 0, j = 0; i < data.length; i += 4) {{
                    rgb[j++] = data[i];
                    rgb[j++] = data[i + 1];
                    rgb[j++] = data[i + 2];
                }}
                let bin = '';
                const chunk = 0x8000;
                for (let i = 0; i < rgb.length; i += chunk) {{
                    bin += String.fromCharCode.apply(null, rgb.subarray(i, i + chunk));
                }}
                return {{ w, h, b64: btoa(bin) }};
            }} catch (_) {{
                return null;
            }}
        }})()"#
    );
    let val = cdp_eval_json(rpc, &js).ok()?;
    let w = val.get_u64("w")? as u32;
    let h = val.get_u64("h")? as u32;
    let b64 = val.get_str("b64")?;
    let rgb = crate::browser_ops::decode_base64(b64).ok()?;
    if rgb.len() == (w as usize) * (h as usize) * 3 {
        Some((w, h, rgb))
    } else {
        None
    }
}

pub(crate) fn tool_observe(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    ensure_attached(state)?;
    let t_start = Instant::now();
    state.observe_calls += 1;
    state.frame_counter += 1;
    let frame_id = state.frame_counter;

    let mode = args.get_str("mode").unwrap_or("delta").to_string();
    let format = args.get_str("format").unwrap_or("json").to_string();
    let include_canvas = args.get_bool("include_canvas").unwrap_or(true);
    let viewport_only = args.get_bool("viewport_only").unwrap_or(true);
    let max_elements = args.get_u64("max_elements").unwrap_or(150).clamp(10, 500) as usize;

    let mut rpc = state
        .cdp_rpc
        .take()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;

    let observe_res = (|| -> Result<JsonValue, String> {
        update_page_geometry(state, &mut rpc)?;

        // Phase 4A Wild-Web DOM Observer:
        // - Standard + ARIA interactive roles + contenteditable + cursor:pointer heuristics
        // - Pierces open Shadow DOM and Same-Origin <iframe> elements
        // - Viewport clipping + element budget cap + page url/title/scroll_pct metadata
        let dom_js = format!(
            r#"(() => {{
            const __ctx = (window.__h4NodeIds = window.__h4NodeIds || {{ map: new WeakMap(), next: 10000 }});
            const __byId = (window.__h4NodeById = window.__h4NodeById || new Map());
            const sel = 'button, a[href], input, select, textarea, summary, label[for], [contenteditable="true"], [role="button"], [role="link"], [role="tab"], [role="menuitem"], [role="checkbox"], [role="switch"], [role="radio"], [role="option"], [role="combobox"], [role="textbox"], [tabindex]:not([tabindex="-1"]), canvas';
            const viewportOnly = {viewport_only};
            const maxEls = {max_elements};
            const vw = window.innerWidth || 1280;
            const vh = window.innerHeight || 720;
            const seen = new Set();
            const out = [];

            const pushEl = (el, ox, oy) => {{
                if (out.length >= maxEls || seen.has(el)) return;
                seen.add(el);
                const r = el.getBoundingClientRect();
                if (r.width <= 0 || r.height <= 0) return;
                const x = r.left + ox;
                const y = r.top + oy;
                if (viewportOnly && (y + r.height < 0 || y > vh || x + r.width < 0 || x > vw)) return;
                const st = window.getComputedStyle(el);
                if (st.visibility === 'hidden' || st.display === 'none' || st.opacity === '0') return;
                let hid = __ctx.map.get(el);
                if (!hid) {{ hid = __ctx.next++; __ctx.map.set(el, hid); }}
                __byId.set(hid, el);
                const tag = el.tagName.toLowerCase();
                const role = el.getAttribute('role') || (
                    tag === 'a' ? 'link' :
                    tag === 'canvas' ? 'canvas' :
                    tag === 'select' ? 'select' :
                    tag === 'textarea' ? 'textbox' :
                    tag === 'input' ? (el.type || 'input') :
                    el.isContentEditable ? 'textbox' :
                    'button'
                );
                const svgTitle = el.querySelector && el.querySelector('svg title') ? el.querySelector('svg title').textContent : '';
                const label = (
                    el.getAttribute('aria-label') ||
                    el.innerText ||
                    el.value ||
                    el.getAttribute('placeholder') ||
                    el.getAttribute('title') ||
                    svgTitle ||
                    el.id ||
                    ''
                ).replace(/\s+/g, ' ').trim().slice(0, 120);
                out.push({{
                    node_id: hid,
                    tag,
                    role,
                    label,
                    x,
                    y,
                    w: r.width,
                    h: r.height,
                    is_canvas: tag === 'canvas'
                }});
            }};

            const walk = (root, ox, oy) => {{
                if (!root || typeof root.querySelectorAll !== 'function' || out.length >= maxEls) return;
                for (const el of root.querySelectorAll(sel)) {{
                    pushEl(el, ox, oy);
                    if (out.length >= maxEls) return;
                }}
                for (const el of root.querySelectorAll('*')) {{
                    if (out.length >= maxEls) return;
                    if (el.shadowRoot) {{
                        walk(el.shadowRoot, ox, oy);
                    }}
                    if (el.tagName === 'IFRAME') {{
                        try {{
                            if (el.contentDocument) {{
                                const ir = el.getBoundingClientRect();
                                walk(el.contentDocument, ox + ir.left, oy + ir.top);
                            }}
                        }} catch (_) {{}}
                    }} else if (!seen.has(el) && el.children.length <= 2) {{
                        const r = el.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0) continue;
                        if (viewportOnly && (r.bottom + oy < 0 || r.top + oy > vh || r.right + ox < 0 || r.left + ox > vw)) continue;
                        const st = window.getComputedStyle(el);
                        if (st.cursor === 'pointer') {{
                            const txt = (el.innerText || el.getAttribute('aria-label') || '').trim();
                            if (txt.length > 0 && txt.length <= 80) {{
                                pushEl(el, ox, oy);
                            }}
                        }}
                    }}
                }}
            }};
            walk(document, 0, 0);
            const docH = Math.max(1, (document.documentElement.scrollHeight || 0) - vh);
            const scrollPct = Math.round(Math.min(100, Math.max(0, (window.scrollY / docH) * 100)));
            return {{
                url: location.href || '',
                title: (document.title || '').slice(0, 120),
                scroll_pct: scrollPct,
                items: out
            }};
        }})()"#
        );
        let dom_val = cdp_eval_json(&mut rpc, &dom_js)?;
        let page_url = dom_val.get_str("url").unwrap_or("").to_string();
        let page_title = dom_val.get_str("title").unwrap_or("").to_string();
        let scroll_pct = dom_val.get_u64("scroll_pct").unwrap_or(0);
        let dom_items = dom_val
            .get("items")
            .and_then(JsonValue::as_array)
            .map(|a| a.to_vec())
            .unwrap_or_default();

        // Auto-reset delta cache when navigating to a different URL
        let url_changed = !page_url.is_empty() && state.last_url != page_url;
        if url_changed {
            state.last_observed_refs.clear();
            state.last_url = page_url.clone();
        }

        // Fast-path: build mutated_nodes directly from `dom_items` (avoids 400-600ms full-DOM
        // `DOMSnapshot.captureSnapshot` serialization on heavy SPAs like YouTube).
        let t_l1_start = Instant::now();
        let (dirty_rects, rgb, luma, dxgi_w, dxgi_h, push_seq) = capture_latest_frame_fast(
            state.push_daemon.as_ref(),
            state.dxgi.as_mut(),
            &mut rpc,
            &state.ref_rgb,
        )?;
        let l1_ms = t_l1_start.elapsed().as_secs_f64() * 1000.0;
        if push_seq > 0 {
            state.last_push_seq = push_seq;
        }

        if !rgb.is_empty() {
            state.ref_rgb = rgb;
            state.ref_luma = luma;
            state.dxgi_w = dxgi_w;
            state.dxgi_h = dxgi_h;
        }

        let t_l2_start = Instant::now();
        let has_canvas = dom_items.iter().any(|item| {
            item.get_bool("is_canvas") == Some(true)
                && item.get_f64("w").unwrap_or(0.0) >= 48.0
                && item.get_f64("h").unwrap_or(0.0) >= 24.0
        });
        state.poll_onnx_warmup(if has_canvas {
            Some(Duration::from_secs(4))
        } else {
            None
        });
        let coverage = if has_canvas || dom_items.is_empty() {
            AccessibilityCoverage::MissingOrCanvas
        } else {
            AccessibilityCoverage::Full
        };

        let mutated_nodes: Vec<PaintOrderNode> = dom_items
            .iter()
            .enumerate()
            .map(|(i, item)| PaintOrderNode {
                backend_node_id: item.get_u64("node_id").unwrap_or((i + 1) as u64),
                paint_order: i as u32,
                bounds: RectI32 {
                    x: item.get_f64("x").unwrap_or(0.0).round() as i32,
                    y: item.get_f64("y").unwrap_or(0.0).round() as i32,
                    width: item.get_f64("w").unwrap_or(0.0).round().max(0.0) as u32,
                    height: item.get_f64("h").unwrap_or(0.0).round().max(0.0) as u32,
                },
                role: item.get_str("role").unwrap_or("generic").to_string(),
                accessible_name: item.get_str("label").unwrap_or("").to_string(),
                interactive: true,
                pointer_events_none: false,
                in_shadow_dom: false,
            })
            .collect();

        let h_dom = compute_h_dom(&mutated_nodes);
        let h_text = compute_h_text(
            &mutated_nodes,
            state.scroll_x.round() as i32,
            state.scroll_y.round() as i32,
        );
        let h_frame = compute_h_frame(&[state.ws_url.as_str()]);
        let crop_phash = if !state.ref_luma.is_empty() && state.dxgi_w > 0 && state.dxgi_h > 0 {
            compute_crop_phash(&state.ref_luma, state.dxgi_w, state.dxgi_h, None)
        } else {
            0
        };

        let fingerprint = StateFingerprint4 {
            h_dom,
            h_text,
            h_frame,
            crop_phash,
        };
        let t_obs_ns = H4ServerState::now_ns();
        let dirty_event = DirtyRectEvent {
            frame_id,
            monotonic_ns: t_obs_ns,
            viewport_width: state.viewport_css_w.round().max(1.0) as u32,
            viewport_height: state.viewport_css_h.round().max(1.0) as u32,
            dpi_scale_pct: (state.dpr * 100.0).round().max(100.0) as u16,
            dirty_rects: dirty_rects.clone(),
            coverage,
            mutated_nodes,
        };
        let l2_decision = state.gate.evaluate_cache(&dirty_event, fingerprint);
        let l2_cache_hit = l2_decision == CacheDecision::UnchangedUseCachedRefs;
        let l2_l3_ms = t_l2_start.elapsed().as_secs_f64() * 1000.0;

        state.last_fingerprint = fingerprint;
        state.last_t_obs_ns = t_obs_ns;
        state.l1_l3_samples_ms.push(l1_ms + l2_l3_ms);

        // Build observed elements list with stable ref_ids across delta observations
        let prev_refs = state.last_observed_refs.clone();
        let mut next_ref_id = state.next_ref_id;
        let mut used_prev_refs: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut alloc_ref_id = |backend_id: u64, source: &str, label: &str, bbox: [f64; 4]| -> String {
            if let Some(prev) = prev_refs.iter().find(|p| {
                !used_prev_refs.contains(&p.ref_id)
                    && p.backend_node_id == backend_id
                    && p.source == source
                    && (source != "l4_onnx"
                        || (p.label == label
                            && (p.bbox[0] - bbox[0]).abs() < 24.0
                            && (p.bbox[1] - bbox[1]).abs() < 24.0))
            }) {
                used_prev_refs.insert(prev.ref_id.clone());
                return prev.ref_id.clone();
            }
            let id = format!("r{next_ref_id}");
            next_ref_id += 1;
            id
        };
        let mut elements: Vec<ObservedElement> = Vec::new();

        for (idx, item) in dom_items.iter().enumerate() {
            let x = item.get_f64("x").unwrap_or(0.0);
            let y = item.get_f64("y").unwrap_or(0.0);
            let w = item.get_f64("w").unwrap_or(0.0);
            let h = item.get_f64("h").unwrap_or(0.0);
            let role = item.get_str("role").unwrap_or("button").to_string();
            let label = item.get_str("label").unwrap_or("").to_string();
            let is_canvas = item.get_bool("is_canvas") == Some(true);

            let matched_backend_id = item
                .get_u64("node_id")
                .or_else(|| find_closest_backend_node_id(&dirty_event.mutated_nodes, x, y, w, h))
                .unwrap_or((idx + 1) as u64);

            if is_canvas && include_canvas {
                // Phase 4A: Prefer 1:1 local CDP <canvas> pixel read (0 LLM tokens, works in
                // isolated desktops / headless / occluded windows), falling back to window/DXGI crop.
                let mut canvas_l4_added = false;
                let cdp_canvas = capture_canvas_rgb_via_cdp(&mut rpc, matched_backend_id);
                let canvas_input: Option<(RectI32, Vec<u8>, bool, u32, u32)> =
                    if let Some((cw, ch, rgb)) = cdp_canvas {
                        Some((
                            RectI32 {
                                x: 0,
                                y: 0,
                                width: cw,
                                height: ch,
                            },
                            rgb,
                            true,
                            cw,
                            ch,
                        ))
                    } else if state.window_scoped && !state.ref_rgb.is_empty() {
                        state.css_rect_to_phys_clamped(x, y, w, h).and_then(|pr| {
                            let crop =
                                extract_rgb_roi(&state.ref_rgb, state.dxgi_w, state.dxgi_h, pr);
                            if crop.is_empty() {
                                None
                            } else {
                                Some((pr, crop, false, pr.width, pr.height))
                            }
                        })
                    } else {
                        None
                    };

                if let Some((rect, crop_rgb, is_cdp_local, cw, ch)) = canvas_input {
                    let canvas_dirty_ratio = ((rect.area() as f32)
                        / ((state.dxgi_w.max(cw).max(1) as f32)
                            * (state.dxgi_h.max(ch).max(1) as f32)))
                    .min(0.49);
                    let t_l4 = Instant::now();
                    let patch_opt = state.l4_engine.as_mut().and_then(|engine| {
                        engine
                            .parse_non_accessible_dirty_rect(
                                frame_id,
                                rect,
                                &crop_rgb,
                                None,
                                canvas_dirty_ratio,
                            )
                            .ok()
                    });
                    if let Some(patch) = patch_opt {
                        let l4_ms = t_l4.elapsed().as_secs_f64() * 1000.0;
                        state.l4_samples_ms.push(l4_ms);
                        for det in patch.detections {
                            let css_bbox = if is_cdp_local {
                                let sx = w / (cw.max(1) as f64);
                                let sy = h / (ch.max(1) as f64);
                                [
                                    x + (det.bounds.x as f64) * sx,
                                    y + (det.bounds.y as f64) * sy,
                                    (det.bounds.width as f64) * sx,
                                    (det.bounds.height as f64) * sy,
                                ]
                            } else {
                                state.phys_to_css_rect(det.bounds)
                            };
                            let det_label = if !det.ocr_text.trim().is_empty() {
                                det.ocr_text.trim().to_string()
                            } else {
                                det.class_label.clone()
                            };
                            let rid = alloc_ref_id(
                                matched_backend_id,
                                "l4_onnx",
                                &det_label,
                                css_bbox,
                            );
                            elements.push(ObservedElement {
                                ref_id: rid,
                                backend_node_id: matched_backend_id,
                                role: det.class_label,
                                label: det_label,
                                bbox: css_bbox,
                                source: "l4_onnx".to_string(),
                                confidence: det.confidence,
                            });
                            canvas_l4_added = true;
                        }
                    }
                }
                // Always include a clickable surface entry if L4 returned 0 sub-boxes
                if !canvas_l4_added {
                    let surface_label = if label.is_empty() {
                        "canvas_surface".to_string()
                    } else {
                        label
                    };
                    let bbox = [x, y, w, h];
                    let rid = alloc_ref_id(matched_backend_id, "l4_onnx", &surface_label, bbox);
                    elements.push(ObservedElement {
                        ref_id: rid,
                        backend_node_id: matched_backend_id,
                        role: "canvas".to_string(),
                        label: surface_label,
                        bbox,
                        source: "l4_onnx".to_string(),
                        confidence: 1.0,
                    });
                }
            } else {
                let bbox = [x, y, w, h];
                let rid = alloc_ref_id(matched_backend_id, "cdp", &label, bbox);
                elements.push(ObservedElement {
                    ref_id: rid,
                    backend_node_id: matched_backend_id,
                    role,
                    label,
                    bbox,
                    source: "cdp".to_string(),
                    confidence: 1.0,
                });
            }
        }

        // Phase 4B: Also pierce Cross-Origin <iframe> (OOPIF) elements if any exist on page
        if elements.len() < max_elements {
            let remaining = max_elements - elements.len();
            for (i, (role, label, bbox)) in
                collect_oopif_elements(&mut rpc, remaining.min(40)).into_iter().enumerate()
            {
                let oopif_id = 900_000u64 + (i as u64);
                let rid = alloc_ref_id(oopif_id, "cdp_oopif", &label, bbox);
                elements.push(ObservedElement {
                    ref_id: rid,
                    backend_node_id: oopif_id,
                    role,
                    label,
                    bbox,
                    source: "cdp_oopif".to_string(),
                    confidence: 1.0,
                });
            }
        }

        state.next_ref_id = next_ref_id;
        let total_elements_cached = elements.len();
        let (emitted_elements, removed_ref_ids, delta_applied) =
            if mode == "delta" && !prev_refs.is_empty() {
                let (changed, removed) = compute_observed_delta(&prev_refs, &elements);
                (changed, removed, true)
            } else {
                (elements.clone(), Vec::new(), false)
            };

        state.last_observed_refs = elements;

        let l4_total_ms = state.l4_samples_ms.last().copied().unwrap_or(0.0);
        let decision_str = match l2_decision {
            CacheDecision::UnchangedUseCachedRefs => "UnchangedUseCachedRefs",
            CacheDecision::StructuralDeltaOnly => "StructuralDeltaOnly",
            CacheDecision::NonAccessibleDirtyFallback => "NonAccessibleDirtyFallback",
        };
        let _total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        if format == "compact" {
            let dsl = format_elements_compact_dsl(&emitted_elements, &removed_ref_ids);
            return Ok(obj([
                ("url", JsonValue::String(page_url)),
                ("title", JsonValue::String(page_title)),
                ("scroll_pct", JsonValue::Number(scroll_pct as f64)),
                ("mode", JsonValue::String(mode)),
                ("format", JsonValue::String(format)),
                ("delta_applied", JsonValue::Bool(delta_applied)),
                (
                    "total_elements_cached",
                    JsonValue::Number(total_elements_cached as f64),
                ),
                ("l2_decision", JsonValue::String(decision_str.to_string())),
                ("l2_cache_hit", JsonValue::Bool(l2_cache_hit)),
                ("elements_dsl", JsonValue::String(dsl)),
                (
                    "latency_ms",
                    obj([
                        ("l1", JsonValue::Number(l1_ms)),
                        ("l2_l3", JsonValue::Number(l2_l3_ms)),
                        ("l4", JsonValue::Number(l4_total_ms)),
                    ]),
                ),
                ("t_pv_tokens", JsonValue::Number(0.0)),
            ]));
        }

        let elem_json: Vec<JsonValue> = emitted_elements
            .into_iter()
            .map(|el| {
                obj([
                    ("ref_id", JsonValue::String(el.ref_id)),
                    ("backend_node_id", JsonValue::Number(el.backend_node_id as f64)),
                    ("role", JsonValue::String(el.role)),
                    ("label", JsonValue::String(el.label)),
                    (
                        "bbox",
                        JsonValue::Array(el.bbox.into_iter().map(JsonValue::Number).collect()),
                    ),
                    ("source", JsonValue::String(el.source)),
                    ("confidence", JsonValue::Number(el.confidence as f64)),
                ])
            })
            .collect();
        let removed_json: Vec<JsonValue> = removed_ref_ids
            .into_iter()
            .map(JsonValue::String)
            .collect();

        Ok(obj([
            ("mode", JsonValue::String(mode)),
            ("format", JsonValue::String(format)),
            ("delta_applied", JsonValue::Bool(delta_applied)),
            (
                "total_elements_cached",
                JsonValue::Number(total_elements_cached as f64),
            ),
            ("l2_decision", JsonValue::String(decision_str.to_string())),
            ("l2_cache_hit", JsonValue::Bool(l2_cache_hit)),
            (
                "fingerprint",
                obj([
                    ("h_dom", JsonValue::String(fingerprint.h_dom.to_string())),
                    ("h_text", JsonValue::String(fingerprint.h_text.to_string())),
                    ("h_frame", JsonValue::String(fingerprint.h_frame.to_string())),
                    ("phash", JsonValue::String(fingerprint.crop_phash.to_string())),
                ]),
            ),
            ("elements", JsonValue::Array(elem_json)),
            ("removed_ref_ids", JsonValue::Array(removed_json)),
            (
                "latency_ms",
                obj([
                    ("l1", JsonValue::Number(l1_ms)),
                    ("l2_l3", JsonValue::Number(l2_l3_ms)),
                    ("l4", JsonValue::Number(l4_total_ms)),
                ]),
            ),
            ("t_pv_tokens", JsonValue::Number(0.0)),
        ]))
    })();

    state.cdp_rpc = Some(rpc);
    observe_res
}

fn compute_observed_delta(
    prev: &[ObservedElement],
    curr: &[ObservedElement],
) -> (Vec<ObservedElement>, Vec<String>) {
    let mut prev_map: std::collections::HashMap<&str, &ObservedElement> =
        std::collections::HashMap::with_capacity(prev.len());
    for el in prev {
        prev_map.insert(el.ref_id.as_str(), el);
    }

    let mut curr_ids: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(curr.len());
    let mut changed = Vec::new();

    for el in curr {
        curr_ids.insert(el.ref_id.as_str());
        let is_same = prev_map.get(el.ref_id.as_str()).map_or(false, |old| {
            old.role == el.role
                && old.label == el.label
                && old.source == el.source
                && (old.bbox[0] - el.bbox[0]).abs() < 2.0
                && (old.bbox[1] - el.bbox[1]).abs() < 2.0
                && (old.bbox[2] - el.bbox[2]).abs() < 2.0
                && (old.bbox[3] - el.bbox[3]).abs() < 2.0
        });
        if !is_same {
            changed.push(el.clone());
        }
    }

    let removed: Vec<String> = prev
        .iter()
        .filter(|el| !curr_ids.contains(el.ref_id.as_str()))
        .map(|el| el.ref_id.clone())
        .collect();

    (changed, removed)
}

fn find_closest_backend_node_id(
    paint_nodes: &[PaintOrderNode],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) -> Option<u64> {
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    paint_nodes
        .iter()
        .filter(|n| n.bounds.contains(cx.round() as i32, cy.round() as i32))
        .max_by_key(|n| (n.paint_order, n.interactive as u8))
        .map(|n| n.backend_node_id)
}

fn query_live_z_stack(
    rpc: &mut CdpRpcClient,
    cx: f64,
    cy: f64,
) -> Result<Vec<PaintOrderNode>, String> {
    let js = format!(
        r#"(() => {{
            const __ctx = (window.__h4NodeIds = window.__h4NodeIds || {{ map: new WeakMap(), next: 10000 }});
            const __byId = (window.__h4NodeById = window.__h4NodeById || new Map());
            const seen = new WeakSet();
            const seenRoots = new WeakSet();
            const els = [];
            const collect = (root, ox, oy) => {{
                if (!root || seenRoots.has(root) || typeof root.elementsFromPoint !== 'function') return;
                seenRoots.add(root);
                const lx = ({cx}) - ox;
                const ly = ({cy}) - oy;
                const list = root.elementsFromPoint(lx, ly) || [];
                for (const el of list) {{
                    if (root !== document && root !== el.ownerDocument && el.getRootNode() !== root) continue;
                    if (seen.has(el)) continue;
                    seen.add(el);
                    if (el.shadowRoot) {{
                        collect(el.shadowRoot, ox, oy);
                    }}
                    if (el.tagName === 'IFRAME') {{
                        try {{
                            const cd = el.contentDocument;
                            if (cd) {{
                                const ir = el.getBoundingClientRect();
                                collect(cd, ox + ir.left, oy + ir.top);
                            }}
                        }} catch (_) {{}}
                    }}
                    els.push({{ el, ox, oy }});
                }}
            }};
            collect(document, 0, 0);
            const out = [];
            const n = els.length;
            for (let i = 0; i < n; i++) {{
                const {{ el, ox, oy }} = els[i];
                let hid = __ctx.map.get(el);
                if (!hid) {{ hid = __ctx.next++; __ctx.map.set(el, hid); }}
                __byId.set(hid, el);
                const view = (el.ownerDocument && el.ownerDocument.defaultView) || window;
                const st = view.getComputedStyle(el);
                const r = el.getBoundingClientRect();
                const tag = el.tagName.toLowerCase();
                const role = el.getAttribute('role') || tag;
                const interactive = (
                    tag === 'button' || tag === 'a' || tag === 'input' ||
                    tag === 'select' || tag === 'textarea' || tag === 'canvas' ||
                    el.getAttribute('role') === 'button' || el.hasAttribute('onclick') ||
                    el.tabIndex >= 0
                );
                const label = (
                    el.getAttribute('aria-label') || el.innerText || el.value || el.id || ''
                ).trim().slice(0, 120);
                // Non-interactive child nodes (<span>, <yt-formatted-string>, <svg>) inside an
                // interactive ancestor (<a>, <button>, [role="option"]) in the same hit-stack
                // are part of that target's clickable surface, NOT an occluding overlay.
                let insideInteractiveAncestor = false;
                if (!interactive) {{
                    for (let j = i + 1; j < n; j++) {{
                        const anc = els[j].el;
                        const atag = anc.tagName.toLowerCase();
                        const arole = (anc.getAttribute('role') || '').toLowerCase();
                        const ancInteractive = (
                            atag === 'button' || atag === 'a' || atag === 'input' ||
                            atag === 'select' || atag === 'textarea' || atag === 'label' ||
                            arole === 'button' || arole === 'link' || arole === 'option' ||
                            arole === 'menuitem' || arole === 'tab' ||
                            anc.hasAttribute('onclick') || anc.tabIndex >= 0
                        );
                        if (ancInteractive && anc.contains(el)) {{
                            insideInteractiveAncestor = true;
                            break;
                        }}
                    }}
                }}
                const inShadow = typeof view.ShadowRoot === 'function'
                    ? (el.getRootNode() instanceof view.ShadowRoot)
                    : (el.getRootNode() instanceof ShadowRoot);
                out.push({{
                    node_id: hid,
                    paint_order: (n - i) * 10,
                    x: r.left + ox,
                    y: r.top + oy,
                    w: r.width,
                    h: r.height,
                    role,
                    label,
                    interactive,
                    pointer_events_none: st.pointerEvents === 'none' || insideInteractiveAncestor,
                    in_shadow_dom: inShadow
                }});
            }}
            return out;
        }})()"#
    );
    let val = cdp_eval_json(rpc, &js)?;
    let arr = val.as_array().unwrap_or(&[]);

    // Phase 2 Latency Optimization: `window.__h4NodeIds` already assigns deterministic
    // node_ids to every hit element, eliminating the redundant 20-40ms full-page
    // `DOMSnapshot.captureSnapshot` RPC on every pre-click L3 check.
    let mut stack = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let x = item.get_f64("x").unwrap_or(0.0);
        let y = item.get_f64("y").unwrap_or(0.0);
        let w = item.get_f64("w").unwrap_or(0.0);
        let h = item.get_f64("h").unwrap_or(0.0);
        let backend_node_id = item
            .get_u64("node_id")
            .unwrap_or((idx + 1) as u64);
        stack.push(PaintOrderNode {
            backend_node_id,
            paint_order: item.get_u64("paint_order").unwrap_or(0) as u32,
            bounds: RectI32 {
                x: x.round() as i32,
                y: y.round() as i32,
                width: w.round().max(0.0) as u32,
                height: h.round().max(0.0) as u32,
            },
            role: item.get_str("role").unwrap_or("generic").to_string(),
            accessible_name: item.get_str("label").unwrap_or("").to_string(),
            interactive: item.get_bool("interactive").unwrap_or(false),
            pointer_events_none: item.get_bool("pointer_events_none").unwrap_or(false),
            in_shadow_dom: item.get_bool("in_shadow_dom").unwrap_or(false),
        });
    }
    Ok(stack)
}

/// Resolves final dispatch coordinates after L3 Z-order verification.
/// Preserves explicit `(cx, cy)` when `is_l4_source || preserve_coords` is true
/// so `<canvas>` or explicit-coordinate clicks never snap to an enclosing container's centroid.
fn resolve_dispatch_coordinates(
    cx: f64,
    cy: f64,
    preserve_coords: bool,
    is_l4_source: bool,
    verdict: &PreActionVerdict,
) -> (f64, f64) {
    if is_l4_source || preserve_coords {
        (cx, cy)
    } else if verdict.snapped_node_id.is_some() {
        (verdict.snapped_cx as f64, verdict.snapped_cy as f64)
    } else {
        (cx, cy)
    }
}

const L3_PERIMETER_RING_MARGIN_PX: u32 = 24;
const L3_PERIMETER_DIFF_MAX: f32 = 0.15;

struct L3PreActionResult {
    verdict: PreActionVerdict,
    intent: ActionIntent,
    live_z_stack: Vec<PaintOrderNode>,
    l3_ms: f64,
}

#[derive(Debug, Clone)]
struct RefreshedTargetInfo {
    exists: bool,
    visible: bool,
    bbox: [f64; 4],
    cx: f64,
    cy: f64,
    label: String,
    role: String,
}

fn query_refreshed_target_node(
    rpc: &mut CdpRpcClient,
    target_ref_id: u64,
) -> Option<RefreshedTargetInfo> {
    if target_ref_id == 0 {
        return None;
    }
    let js = format!(
        r#"(() => {{
            const byId = window.__h4NodeById;
            const el = byId ? byId.get({target_ref_id}) : null;
            if (!el || !el.isConnected) return {{ exists: false }};
            let ox = 0, oy = 0;
            let win = el.ownerDocument ? el.ownerDocument.defaultView : window;
            while (win && win !== window) {{
                try {{
                    const fe = win.frameElement;
                    if (!fe) break;
                    const fr = fe.getBoundingClientRect();
                    ox += fr.left;
                    oy += fr.top;
                    win = win.parent;
                }} catch (_) {{ break; }}
            }}
            const view = (el.ownerDocument && el.ownerDocument.defaultView) || window;
            const r = el.getBoundingClientRect();
            const st = view.getComputedStyle(el);
            const visible = r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
            const tag = el.tagName.toLowerCase();
            const role = el.getAttribute('role') || tag;
            const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.id || '').trim().slice(0, 120);
            const x = r.left + ox;
            const y = r.top + oy;
            return {{
                exists: true,
                visible,
                x,
                y,
                w: r.width,
                h: r.height,
                cx: x + r.width * 0.5,
                cy: y + r.height * 0.5,
                label,
                role
            }};
        }})()"#
    );
    let val = cdp_eval_json(rpc, &js).ok()?;
    let exists = val.get_bool("exists").unwrap_or(false);
    if !exists {
        return Some(RefreshedTargetInfo {
            exists: false,
            visible: false,
            bbox: [0.0; 4],
            cx: 0.0,
            cy: 0.0,
            label: String::new(),
            role: String::new(),
        });
    }
    Some(RefreshedTargetInfo {
        exists: true,
        visible: val.get_bool("visible").unwrap_or(false),
        bbox: [
            val.get_f64("x").unwrap_or(0.0),
            val.get_f64("y").unwrap_or(0.0),
            val.get_f64("w").unwrap_or(0.0),
            val.get_f64("h").unwrap_or(0.0),
        ],
        cx: val.get_f64("cx").unwrap_or(0.0),
        cy: val.get_f64("cy").unwrap_or(0.0),
        label: val.get_str("label").unwrap_or("").to_string(),
        role: val.get_str("role").unwrap_or("generic").to_string(),
    })
}

fn run_l3_pre_action_gate(
    state: &mut H4ServerState,
    rpc: &mut CdpRpcClient,
    cx: f64,
    cy: f64,
    target_ref_id: u64,
    expected_label: String,
) -> Result<L3PreActionResult, String> {
    let t_l3_start = Instant::now();
    update_page_geometry(state, rpc)?;

    let (phys_cx, phys_cy) = state.css_to_phys_point(cx, cy);
    let (_dxgi_rects, live_rgb, live_luma_opt, dxgi_w, dxgi_h, push_seq) =
        capture_latest_frame_fast(
            state.push_daemon.as_ref(),
            state.dxgi.as_mut(),
            rpc,
            &state.ref_rgb,
        )?;
    if push_seq > 0 {
        state.last_push_seq = push_seq;
    }

    // Capture pre-action ROI RGB from live_rgb right before dispatch (fallback to state.ref_rgb)
    let pre_src_rgb = if !live_rgb.is_empty() && dxgi_w > 0 && dxgi_h > 0 {
        &live_rgb
    } else {
        &state.ref_rgb
    };
    let pre_w = if !live_rgb.is_empty() && dxgi_w > 0 { dxgi_w } else { state.dxgi_w };
    let pre_h = if !live_rgb.is_empty() && dxgi_h > 0 { dxgi_h } else { state.dxgi_h };
    if !pre_src_rgb.is_empty() && pre_w > 0 && pre_h > 0 {
        let (x0, y0, x1, y1) = clamped_patch_bounds(
            pre_w,
            pre_h,
            phys_cx,
            phys_cy,
            DEFAULT_LOCAL_PATCH_PX,
        );
        let roi_rect = RectI32 {
            x: x0 as i32,
            y: y0 as i32,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        };
        state.last_pre_roi_rgb = extract_rgb_roi(pre_src_rgb, pre_w, pre_h, roi_rect);
        state.last_pre_roi_rect = Some(roi_rect);
    }

    // Phase 4A Isolation Guard:
    // Only apply pixel SSIM / perimeter-ring gating when `window_scoped == true` (verified target HWND).
    // When running in an isolated/headless desktop (`dxgi_display_fallback`), host display pixels do NOT
    // correspond to the browser viewport, so rely on live structural Z-order & label gating instead of
    // aborting on unrelated host IDE screen churn.
    let (patch_ssim, perimeter_diff_ratio) = if state.window_scoped
        && !state.ref_luma.is_empty()
        && !live_luma_opt.is_empty()
        && dxgi_w == state.dxgi_w
        && dxgi_h == state.dxgi_h
    {
        let live_luma = &live_luma_opt;
        let ssim = compute_local_patch_ssim(
            &state.ref_luma,
            live_luma,
            dxgi_w,
            dxgi_h,
            phys_cx,
            phys_cy,
            DEFAULT_LOCAL_PATCH_PX,
        )
        .map_err(|e| format!("L3 SSIM failed: {e}"))?;
        let ring_diff = compute_perimeter_ring_diff_ratio(
            &state.ref_luma,
            live_luma,
            dxgi_w,
            dxgi_h,
            phys_cx,
            phys_cy,
            DEFAULT_LOCAL_PATCH_PX,
            L3_PERIMETER_RING_MARGIN_PX,
            DEFAULT_GLOBAL_DIFF_NOISE_DELTA,
        )
        .map_err(|e| format!("L3 perimeter ring diff failed: {e}"))?;
        let _global_diag = compute_global_diff_ratio(
            &state.ref_luma,
            live_luma,
            DEFAULT_GLOBAL_DIFF_NOISE_DELTA,
        );
        (ssim, ring_diff)
    } else {
        (1.0_f32, 0.0_f32)
    };

    let live_z_stack = query_live_z_stack(rpc, cx, cy)?;
    let intent = ActionIntent {
        target_ref_id,
        expected_label,
        proposed_cx: cx.round() as i32,
        proposed_cy: cy.round() as i32,
        t_obs_ns: state.last_t_obs_ns,
        reference_fingerprint: state.last_fingerprint,
    };
    state.last_action_intent = Some(intent.clone());

    let l3_ns = t_l3_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let verdict = state
        .gate
        .verify_pre_action_target_centric(
            &intent,
            &live_z_stack,
            patch_ssim,
            perimeter_diff_ratio,
            L3_PERIMETER_DIFF_MAX,
            l3_ns,
        )
        .map_err(|e| format!("L3 gate error: {e}"))?;

    let l3_ms = t_l3_start.elapsed().as_secs_f64() * 1000.0;
    state.l1_l3_samples_ms.push(l3_ms);

    Ok(L3PreActionResult {
        verdict,
        intent,
        live_z_stack,
        l3_ms,
    })
}

fn build_l3_abort_json(
    cx: f64,
    cy: f64,
    verdict: &PreActionVerdict,
    l3_ms: f64,
    live_z_stack: &[PaintOrderNode],
    refreshed_target: Option<&RefreshedTargetInfo>,
) -> JsonValue {
    let reason_str = verdict
        .abort_reason
        .as_ref()
        .map(format_abort_reason)
        .unwrap_or_else(|| "unknown".to_string());

    let occluding_el = live_z_stack
        .iter()
        .find(|n| !n.pointer_events_none)
        .map(|n| {
            obj([
                ("node_id", JsonValue::Number(n.backend_node_id as f64)),
                ("role", JsonValue::String(n.role.clone())),
                ("label", JsonValue::String(n.accessible_name.clone())),
                (
                    "bbox",
                    JsonValue::Array(vec![
                        JsonValue::Number(n.bounds.x as f64),
                        JsonValue::Number(n.bounds.y as f64),
                        JsonValue::Number(n.bounds.width as f64),
                        JsonValue::Number(n.bounds.height as f64),
                    ]),
                ),
                ("interactive", JsonValue::Bool(n.interactive)),
            ])
        })
        .unwrap_or(JsonValue::Null);

    let refreshed_json = refreshed_target
        .map(|rt| {
            obj([
                ("exists", JsonValue::Bool(rt.exists)),
                ("visible", JsonValue::Bool(rt.visible)),
                (
                    "bbox",
                    JsonValue::Array(rt.bbox.into_iter().map(JsonValue::Number).collect()),
                ),
                ("cx", JsonValue::Number(rt.cx)),
                ("cy", JsonValue::Number(rt.cy)),
                ("role", JsonValue::String(rt.role.clone())),
                ("label", JsonValue::String(rt.label.clone())),
            ])
        })
        .unwrap_or(JsonValue::Null);

    let recovery_hint = match &verdict.abort_reason {
        Some(AbortReason::ZOrderOccluded { .. }) => match refreshed_target {
            Some(rt) if !rt.exists || !rt.visible => "target_removed_or_hidden",
            Some(_) => "occluded_by_overlay_dismiss_or_reobserve",
            None => "occluded_by_overlay",
        },
        Some(AbortReason::LabelMismatch { .. }) => "label_changed_reobserve",
        Some(AbortReason::LocalPatchSsimTooLow { .. })
        | Some(AbortReason::GlobalDiffRatioExceeded { .. }) => "visual_changed_reobserve",
        None => "reobserve",
    };

    obj([
        ("allow_dispatch", JsonValue::Bool(false)),
        ("dispatched", JsonValue::Bool(false)),
        ("aborted", JsonValue::Bool(true)),
        ("auto_retargeted", JsonValue::Bool(false)),
        ("x", JsonValue::Number(cx)),
        ("y", JsonValue::Number(cy)),
        (
            "snapped_node_id",
            verdict
                .snapped_node_id
                .map(|id| JsonValue::Number(id as f64))
                .unwrap_or(JsonValue::Null),
        ),
        ("patch_ssim", JsonValue::Number(verdict.patch_ssim as f64)),
        (
            "global_diff_ratio",
            JsonValue::Number(verdict.global_diff_ratio as f64),
        ),
        ("abort_reason", JsonValue::String(reason_str)),
        ("occluding_element", occluding_el),
        ("refreshed_target", refreshed_json),
        ("recovery_hint", JsonValue::String(recovery_hint.to_string())),
        ("l3_latency_ms", JsonValue::Number(l3_ms)),
        ("transition", JsonValue::Null),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ])
}

fn run_l4_post_action_transition(
    state: &mut H4ServerState,
    rpc: &mut CdpRpcClient,
    intent: &ActionIntent,
    verify_transition: bool,
) -> Result<JsonValue, String> {
    if !verify_transition {
        return Ok(JsonValue::Null);
    }
    // Phase 2 Event-Driven Post-Action Wait:
    // Wake immediately as soon as the async push daemon detects a visual change (typically 8-16ms)
    // instead of blindly sleeping 60ms on every click.
    let (post_rgb, post_w, post_h) = if let Some(ref daemon) = state.push_daemon {
        let pre_seq = state.last_push_seq.max(daemon.current_seq().saturating_sub(1));
        if let Some(snap) = daemon.wait_for_visual_change(pre_seq, Duration::from_millis(80)) {
            state.last_push_seq = snap.seq;
            (snap.rgb, snap.width, snap.height)
        } else {
            (Vec::new(), 0, 0)
        }
    } else {
        std::thread::sleep(Duration::from_millis(40));
        let (_, rgb, w, h) = capture_dxgi_frame_with_fallback(
            state.dxgi.as_mut(),
            rpc,
            &state.ref_rgb,
        )?;
        (rgb, w, h)
    };
    let (Some(roi_rect), Some(engine)) = (state.last_pre_roi_rect, state.l4_engine.as_mut()) else {
        return Ok(JsonValue::Null);
    };
    if state.last_pre_roi_rgb.is_empty() || post_rgb.is_empty() {
        return Ok(JsonValue::Null);
    }
    let post_roi = extract_rgb_roi(&post_rgb, post_w, post_h, roi_rect);
    state.last_post_roi_rgb = post_roi.clone();
    if post_roi.len() != state.last_pre_roi_rgb.len() || post_roi.is_empty() {
        return Ok(JsonValue::Null);
    }
    if let Ok(tv) = engine.verify_post_action_transition(&state.last_pre_roi_rgb, &post_roi, intent)
    {
        let l4_ms = (tv.verifier_ns as f64) / 1_000_000.0;
        state.l4_samples_ms.push(l4_ms);
        Ok(obj([
            ("transition_valid", JsonValue::Bool(tv.transition_valid)),
            ("is_noop", JsonValue::Bool(tv.is_noop)),
            ("post_ssim", JsonValue::Number(tv.post_ssim as f64)),
            (
                "semantic_cosine_distance",
                JsonValue::Number(tv.semantic_cosine_distance as f64),
            ),
            ("integrity_score", JsonValue::Number(tv.integrity_score as f64)),
            ("latency_ms", JsonValue::Number(l4_ms)),
        ]))
    } else {
        Ok(JsonValue::Null)
    }
}

pub(crate) fn tool_atomic_click(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    ensure_attached(state)?;
    state.click_attempts += 1;

    let ref_id_str = args.get_str("ref_id");
    let ref_id_num = args.get_u64("ref_id");
    let matched_el = state.find_ref(ref_id_str, ref_id_num).cloned();

    let (cx, cy, target_ref_id, is_l4_source) = if let Some(ref el) = matched_el {
        let ecx = args
            .get_f64("x")
            .unwrap_or_else(|| el.bbox[0] + el.bbox[2] * 0.5);
        let ecy = args
            .get_f64("y")
            .unwrap_or_else(|| el.bbox[1] + el.bbox[3] * 0.5);
        (
            ecx,
            ecy,
            if el.source == "cdp_oopif" {
                0
            } else {
                el.backend_node_id
            },
            el.source == "l4_onnx" || el.source == "cdp_oopif",
        )
    } else if let (Some(x), Some(y)) = (args.get_f64("x"), args.get_f64("y")) {
        (x, y, ref_id_num.unwrap_or(0), false)
    } else {
        return Err("h4_atomic_click requires valid ref_id or (x, y) coordinates".to_string());
    };

    let preserve_coords = (matched_el.is_none()
        && args.get_f64("x").is_some()
        && args.get_f64("y").is_some())
        || args.get_bool("preserve_coordinates") == Some(true);

    let expected_label = args.get_str("expected_label").unwrap_or("").to_string();
    let verify_transition = args.get_bool("verify_transition").unwrap_or(true);

    let mut rpc = state
        .cdp_rpc
        .take()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;

    let click_res = (|| -> Result<JsonValue, String> {
        // Phase 4A: Auto-scroll off-screen DOM targets into view before L3 hit-testing
        let (mut cx, mut cy) = (cx, cy);
        if target_ref_id != 0
            && !is_l4_source
            && !preserve_coords
            && (cy < 0.0 || cy > state.viewport_css_h || cx < 0.0 || cx > state.viewport_css_w)
        {
            let scroll_js = format!(
                r#"(() => {{
                    const el = window.__h4NodeById ? window.__h4NodeById.get({target_ref_id}) : null;
                    if (!el) return null;
                    el.scrollIntoView({{ block: 'center', inline: 'center', behavior: 'instant' }});
                    const r = el.getBoundingClientRect();
                    return {{ cx: r.left + r.width * 0.5, cy: r.top + r.height * 0.5 }};
                }})()"#
            );
            if let Ok(v) = cdp_eval_json(&mut rpc, &scroll_js) {
                if let (Some(ncx), Some(ncy)) = (v.get_f64("cx"), v.get_f64("cy")) {
                    cx = ncx;
                    cy = ncy;
                }
            }
        }

        // Move pointer to target coordinates first so hover/mouseenter layout shifts
        // settle BEFORE L3 Z-order & Auto-Retarget verification.
        if !is_l4_source && !preserve_coords {
            let _ = rpc.call(
                "Input.dispatchMouseEvent",
                obj([
                    ("type", JsonValue::String("mouseMoved".to_string())),
                    ("x", JsonValue::Number(cx)),
                    ("y", JsonValue::Number(cy)),
                ]),
            );
        }

        let l3 = run_l3_pre_action_gate(state, &mut rpc, cx, cy, target_ref_id, expected_label.clone())?;
        let mut auto_retargeted = false;
        let (final_cx, final_cy, final_snapped_id) = if !l3.verdict.allow_dispatch {
            let refreshed = query_refreshed_target_node(&mut rpc, target_ref_id);
            let shifted_retarget = if !is_l4_source && !preserve_coords && target_ref_id != 0 {
                if let Some(ref rt) = refreshed {
                    let moved_px = ((rt.cx - cx).powi(2) + (rt.cy - cy).powi(2)).sqrt();
                    if rt.exists && rt.visible && moved_px > 1.5 {
                        if let Ok(new_stack) = query_live_z_stack(&mut rpc, rt.cx, rt.cy) {
                            let new_intent = ActionIntent {
                                target_ref_id,
                                expected_label: expected_label.clone(),
                                proposed_cx: rt.cx.round() as i32,
                                proposed_cy: rt.cy.round() as i32,
                                t_obs_ns: l3.intent.t_obs_ns,
                                reference_fingerprint: l3.intent.reference_fingerprint,
                            };
                            match evaluate_z_order(&new_intent, &new_stack) {
                                ZOrderOutcome::Snapped {
                                    snapped_cx,
                                    snapped_cy,
                                    snapped_node_id,
                                } if snapped_node_id == target_ref_id => {
                                    Some((snapped_cx as f64, snapped_cy as f64, Some(snapped_node_id)))
                                }
                                _ => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((rcx, rcy, rid)) = shifted_retarget {
                auto_retargeted = true;
                (rcx, rcy, rid)
            } else {
                state.l3_aborts_prevented += 1;
                return Ok(build_l3_abort_json(
                    cx,
                    cy,
                    &l3.verdict,
                    l3.l3_ms,
                    &l3.live_z_stack,
                    refreshed.as_ref(),
                ));
            }
        } else {
            let (dcx, dcy) =
                resolve_dispatch_coordinates(cx, cy, preserve_coords, is_l4_source, &l3.verdict);
            (dcx, dcy, l3.verdict.snapped_node_id)
        };

        // If auto-retargeted, move pointer to the new coordinates before clicking
        if auto_retargeted {
            let _ = rpc.call(
                "Input.dispatchMouseEvent",
                obj([
                    ("type", JsonValue::String("mouseMoved".to_string())),
                    ("x", JsonValue::Number(final_cx)),
                    ("y", JsonValue::Number(final_cy)),
                ]),
            );
        }

        // Dispatch mousePressed -> mouseReleased via CDP, breaking cleanly if a sync JS dialog opens
        let mut dialog_opened: Option<(String, String)> = None;
        for event_type in ["mousePressed", "mouseReleased"] {
            let res = rpc.call(
                "Input.dispatchMouseEvent",
                obj([
                    ("type", JsonValue::String(event_type.to_string())),
                    ("x", JsonValue::Number(final_cx)),
                    ("y", JsonValue::Number(final_cy)),
                    ("button", JsonValue::String("left".to_string())),
                    ("clickCount", JsonValue::Number(1.0)),
                ]),
            )?;
            if res.get_bool("__h4_dialog_opened") == Some(true) {
                dialog_opened = Some((
                    res.get_str("dialog_type").unwrap_or("alert").to_string(),
                    res.get_str("dialog_message").unwrap_or("").to_string(),
                ));
                break;
            }
        }
        state.clicks_dispatched += 1;

        let transition_json = if dialog_opened.is_some() {
            JsonValue::Null
        } else {
            run_l4_post_action_transition(state, &mut rpc, &l3.intent, verify_transition)?
        };

        Ok(obj([
            ("allow_dispatch", JsonValue::Bool(true)),
            ("dispatched", JsonValue::Bool(true)),
            ("aborted", JsonValue::Bool(false)),
            ("auto_retargeted", JsonValue::Bool(auto_retargeted)),
            ("dialog_opened", JsonValue::Bool(dialog_opened.is_some())),
            (
                "dialog_type",
                dialog_opened
                    .as_ref()
                    .map(|(t, _)| JsonValue::String(t.clone()))
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "dialog_message",
                dialog_opened
                    .as_ref()
                    .map(|(_, m)| JsonValue::String(m.clone()))
                    .unwrap_or(JsonValue::Null),
            ),
            ("x", JsonValue::Number(final_cx)),
            ("y", JsonValue::Number(final_cy)),
            (
                "snapped_node_id",
                final_snapped_id
                    .map(|id| JsonValue::Number(id as f64))
                    .unwrap_or(JsonValue::Null),
            ),
            ("patch_ssim", JsonValue::Number(l3.verdict.patch_ssim as f64)),
            (
                "global_diff_ratio",
                JsonValue::Number(l3.verdict.global_diff_ratio as f64),
            ),
            ("abort_reason", JsonValue::Null),
            ("l3_latency_ms", JsonValue::Number(l3.l3_ms)),
            ("transition", transition_json),
            ("t_pv_tokens", JsonValue::Number(0.0)),
        ]))
    })();

    state.cdp_rpc = Some(rpc);
    click_res
}

pub(crate) fn tool_select_option(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let ref_id_str = args
        .get_str("ref_id")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let ref_id_num = args.get_u64("ref_id");
    let selector = args
        .get_str("selector")
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if ref_id_str.is_none() && ref_id_num.is_none() && selector.is_none() {
        return Err("h4_select_option requires ref_id or selector".to_string());
    }

    let opt_value = args.get_str("value");
    let opt_label = args.get_str("label");
    if opt_value.is_none() && opt_label.is_none() {
        return Err("h4_select_option requires value or label".to_string());
    }

    ensure_attached(state)?;
    state.click_attempts += 1;

    let matched_el = state.find_ref(ref_id_str, ref_id_num).cloned();
    let lookup_hid = matched_el
        .as_ref()
        .map(|el| el.backend_node_id)
        .or(ref_id_num)
        .or_else(|| ref_id_str.and_then(|s| s.parse::<u64>().ok()));
    let verify_transition = args.get_bool("verify_transition").unwrap_or(true);

    let hid_js = lookup_hid
        .map(|id| id.to_string())
        .unwrap_or_else(|| "null".to_string());
    let sel_js = selector
        .map(|s| JsonValue::String(s.to_string()).to_json_string())
        .unwrap_or_else(|| "null".to_string());
    let val_js = opt_value
        .map(|s| JsonValue::String(s.to_string()).to_json_string())
        .unwrap_or_else(|| "null".to_string());
    let lbl_js = opt_label
        .map(|s| JsonValue::String(s.to_string()).to_json_string())
        .unwrap_or_else(|| "null".to_string());

    let mut rpc = state
        .cdp_rpc
        .take()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;

    let select_res = (|| -> Result<JsonValue, String> {
        let locate_js = format!(
            r#"(() => {{
                const __ctx = (window.__h4NodeIds = window.__h4NodeIds || {{ map: new WeakMap(), next: 10000 }});
                const __byId = (window.__h4NodeById = window.__h4NodeById || new Map());
                const queryShadow = (root, sel) => {{
                    if (!root || typeof root.querySelector !== 'function') return null;
                    const direct = root.querySelector(sel);
                    if (direct) return direct;
                    for (const el of root.querySelectorAll('*')) {{
                        if (el.shadowRoot) {{
                            const found = queryShadow(el.shadowRoot, sel);
                            if (found) return found;
                        }}
                    }}
                    return null;
                }};
                const hid = {hid_js};
                const selector = {sel_js};
                let el = hid !== null ? (__byId.get(hid) || null) : null;
                if (!el && selector !== null) {{
                    el = queryShadow(document, selector);
                }}
                if (!el) return {{ ok: false, error: 'select element not found' }};
                if (el.tagName.toLowerCase() !== 'select') {{
                    return {{ ok: false, error: 'target element is not a <select>: ' + el.tagName.toLowerCase() }};
                }}
                let resolvedHid = __ctx.map.get(el);
                if (!resolvedHid) {{ resolvedHid = __ctx.next++; __ctx.map.set(el, resolvedHid); }}
                __byId.set(resolvedHid, el);
                const opts = Array.from(el.options || []);
                const targetVal = {val_js};
                const targetLbl = {lbl_js};
                let matched = null;
                if (targetVal !== null) {{
                    const t = targetVal.trim();
                    const tl = t.toLowerCase();
                    matched = opts.find(o => o.value === targetVal)
                        || opts.find(o => o.value.trim() === t)
                        || opts.find(o => o.value.trim().toLowerCase() === tl);
                }} else if (targetLbl !== null) {{
                    const t = targetLbl.trim();
                    const tl = t.toLowerCase();
                    const textOf = o => (o.textContent || o.label || '');
                    matched = opts.find(o => textOf(o) === targetLbl)
                        || opts.find(o => textOf(o).trim() === t)
                        || opts.find(o => textOf(o).trim().toLowerCase() === tl);
                }}
                if (!matched) return {{ ok: false, error: 'matching <option> not found in <select>' }};
                const r = el.getBoundingClientRect();
                const elLabel = (el.getAttribute('aria-label') || el.id || '').trim().slice(0, 120);
                return {{
                    ok: true,
                    node_id: resolvedHid,
                    x: r.left,
                    y: r.top,
                    w: r.width,
                    h: r.height,
                    label: elLabel,
                    option_index: matched.index,
                    option_value: matched.value,
                    option_label: (matched.textContent || matched.label || '').trim()
                }};
            }})()"#
        );

        let located = cdp_eval_json(&mut rpc, &locate_js)?;
        if located.get_bool("ok") != Some(true) {
            let err = located
                .get_str("error")
                .unwrap_or("failed to locate <select> or <option>");
            return Err(format!("h4_select_option: {err}"));
        }

        let resolved_node_id = located
            .get_u64("node_id")
            .or(lookup_hid)
            .unwrap_or(0);
        let x = located.get_f64("x").unwrap_or(0.0);
        let y = located.get_f64("y").unwrap_or(0.0);
        let w = located.get_f64("w").unwrap_or(0.0);
        let h = located.get_f64("h").unwrap_or(0.0);
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let opt_index = located.get_u64("option_index").unwrap_or(0);
        let selected_value = located.get_str("option_value").unwrap_or("").to_string();
        let selected_label = located.get_str("option_label").unwrap_or("").to_string();

        let l3 = run_l3_pre_action_gate(
            state,
            &mut rpc,
            cx,
            cy,
            resolved_node_id,
            String::new(),
        )?;
        if !l3.verdict.allow_dispatch {
            state.l3_aborts_prevented += 1;
            let refreshed = query_refreshed_target_node(&mut rpc, resolved_node_id);
            return Ok(build_l3_abort_json(
                cx,
                cy,
                &l3.verdict,
                l3.l3_ms,
                &l3.live_z_stack,
                refreshed.as_ref(),
            ));
        }

        let dispatch_js = format!(
            r#"(() => {{
                const __byId = window.__h4NodeById;
                const el = __byId ? __byId.get({resolved_node_id}) : null;
                if (!el || !el.options || !el.options[{opt_index}]) return false;
                const opt = el.options[{opt_index}];
                el.value = opt.value;
                opt.selected = true;
                el.dispatchEvent(new Event('input', {{ bubbles: true }}));
                el.dispatchEvent(new Event('change', {{ bubbles: true }}));
                return true;
            }})()"#
        );
        let applied = cdp_eval_json(&mut rpc, &dispatch_js)?;
        if applied.as_bool() != Some(true) {
            return Err("h4_select_option: failed to apply selection to <select>".to_string());
        }
        state.clicks_dispatched += 1;

        let transition_json =
            run_l4_post_action_transition(state, &mut rpc, &l3.intent, verify_transition)?;

        Ok(obj([
            ("allow_dispatch", JsonValue::Bool(true)),
            ("dispatched", JsonValue::Bool(true)),
            ("aborted", JsonValue::Bool(false)),
            ("x", JsonValue::Number(cx)),
            ("y", JsonValue::Number(cy)),
            ("node_id", JsonValue::Number(resolved_node_id as f64)),
            ("selected_value", JsonValue::String(selected_value)),
            ("selected_label", JsonValue::String(selected_label)),
            ("patch_ssim", JsonValue::Number(l3.verdict.patch_ssim as f64)),
            (
                "global_diff_ratio",
                JsonValue::Number(l3.verdict.global_diff_ratio as f64),
            ),
            ("abort_reason", JsonValue::Null),
            ("l3_latency_ms", JsonValue::Number(l3.l3_ms)),
            ("transition", transition_json),
            ("t_pv_tokens", JsonValue::Number(0.0)),
        ]))
    })();

    state.cdp_rpc = Some(rpc);
    select_res
}

fn format_abort_reason(reason: &AbortReason) -> String {
    match reason {
        AbortReason::LocalPatchSsimTooLow {
            observed,
            threshold,
        } => format!("LocalPatchSsimTooLow(observed={observed:.4}, threshold={threshold:.4})"),
        AbortReason::GlobalDiffRatioExceeded {
            observed,
            threshold,
        } => format!("GlobalDiffRatioExceeded(observed={observed:.4}, threshold={threshold:.4})"),
        AbortReason::ZOrderOccluded {
            top_node_id,
            expected_ref_id,
        } => format!("ZOrderOccluded(top={top_node_id}, expected={expected_ref_id})"),
        AbortReason::LabelMismatch { observed, expected } => {
            format!("LabelMismatch(observed='{observed}', expected='{expected}')")
        }
    }
}

fn tool_verify_transition(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let t_start = Instant::now();
    let _before_fp = args.get("before_fingerprint");

    // Determine ROI in physical coordinates if provided as CSS [x,y,w,h]
    let roi_phys = if let Some(arr) = args.get("roi").and_then(JsonValue::as_array) {
        if arr.len() == 4 {
            let x = arr[0].as_f64().unwrap_or(0.0);
            let y = arr[1].as_f64().unwrap_or(0.0);
            let w = arr[2].as_f64().unwrap_or(0.0);
            let h = arr[3].as_f64().unwrap_or(0.0);
            state.css_rect_to_phys_clamped(x, y, w, h)
        } else {
            state.last_pre_roi_rect
        }
    } else {
        state.last_pre_roi_rect
    };

    let pre_roi = if !state.last_pre_roi_rgb.is_empty() {
        state.last_pre_roi_rgb.clone()
    } else if let Some(r) = roi_phys {
        extract_rgb_roi(&state.ref_rgb, state.dxgi_w, state.dxgi_h, r)
    } else {
        Vec::new()
    };

    let mut post_roi = state.last_post_roi_rgb.clone();
    if post_roi.is_empty() {
        if let Some(r) = roi_phys {
            if let Some(mut rpc) = state.cdp_rpc.take() {
                let res = capture_dxgi_frame_with_fallback(
                    state.dxgi.as_mut(),
                    &mut rpc,
                    &state.ref_rgb,
                );
                state.cdp_rpc = Some(rpc);
                if let Ok((_, rgb, w, h)) = res {
                    if !rgb.is_empty() {
                        post_roi = extract_rgb_roi(&rgb, w, h, r);
                    }
                }
            } else if let Some(tap) = state.dxgi.as_mut() {
                let mut rects = Vec::new();
                let mut rgb = Vec::new();
                if let Ok(Some(_)) = tap.capture_full_frame_rgb(&mut rects, &mut rgb) {
                    post_roi =
                        extract_rgb_roi(&rgb, tap.viewport_width(), tap.viewport_height(), r);
                }
            }
        }
    }

    let intent = state.last_action_intent.clone().unwrap_or(ActionIntent {
        target_ref_id: 0,
        expected_label: String::new(),
        proposed_cx: 0,
        proposed_cy: 0,
        t_obs_ns: state.last_t_obs_ns,
        reference_fingerprint: state.last_fingerprint,
    });

    if let Some(engine) = state.l4_engine.as_mut() {
        if !pre_roi.is_empty() && post_roi.len() == pre_roi.len() {
            let tv = engine
                .verify_post_action_transition(&pre_roi, &post_roi, &intent)
                .map_err(|e| format!("L4 transition verification failed: {e}"))?;
            state
                .l4_samples_ms
                .push((tv.verifier_ns as f64) / 1_000_000.0);
            let latency_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            return Ok(obj([
                ("transition_valid", JsonValue::Bool(tv.transition_valid)),
                ("is_noop", JsonValue::Bool(tv.is_noop)),
                ("post_ssim", JsonValue::Number(tv.post_ssim as f64)),
                (
                    "semantic_cosine_distance",
                    JsonValue::Number(tv.semantic_cosine_distance as f64),
                ),
                (
                    "integrity_score",
                    JsonValue::Number(tv.integrity_score as f64),
                ),
                ("l2_changed", JsonValue::Bool(!tv.is_noop)),
                ("latency_ms", JsonValue::Number(latency_ms)),
                ("t_pv_tokens", JsonValue::Number(0.0)),
            ]));
        }
    }

    let l2_changed = !pre_roi.is_empty() && pre_roi != post_roi;
    let latency_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    Ok(obj([
        ("transition_valid", JsonValue::Bool(l2_changed)),
        ("is_noop", JsonValue::Bool(!l2_changed)),
        (
            "post_ssim",
            JsonValue::Number(if l2_changed { 0.5 } else { 1.0 }),
        ),
        ("semantic_cosine_distance", JsonValue::Number(0.0)),
        (
            "integrity_score",
            JsonValue::Number(if l2_changed { 0.8 } else { 0.0 }),
        ),
        ("l2_changed", JsonValue::Bool(l2_changed)),
        ("latency_ms", JsonValue::Number(latency_ms)),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

fn tool_escalate_screenshot(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<Vec<JsonValue>, String> {
    ensure_attached(state)?;
    let reason = args
        .get_str("reason")
        .unwrap_or("explicit_escalation")
        .to_string();

    let mut params = vec![("format", JsonValue::String("png".to_string()))];
    if let Some(arr) = args.get("roi").and_then(JsonValue::as_array) {
        if arr.len() == 4 {
            let x = arr[0].as_f64().unwrap_or(0.0);
            let y = arr[1].as_f64().unwrap_or(0.0);
            let w = arr[2].as_f64().unwrap_or(100.0).max(1.0);
            let h = arr[3].as_f64().unwrap_or(100.0).max(1.0);
            params.push((
                "clip",
                obj([
                    ("x", JsonValue::Number(x)),
                    ("y", JsonValue::Number(y)),
                    ("width", JsonValue::Number(w)),
                    ("height", JsonValue::Number(h)),
                    ("scale", JsonValue::Number(1.0)),
                ]),
            ));
        }
    }

    let rpc = state
        .cdp_rpc
        .as_mut()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;
    let res = rpc.call("Page.captureScreenshot", obj(params))?;
    let data = res
        .get_str("data")
        .ok_or_else(|| "Page.captureScreenshot did not return base64 data".to_string())?
        .to_string();

    state.escalations_count += 1;

    let meta = obj([
        ("escalated", JsonValue::Bool(true)),
        ("reason", JsonValue::String(reason)),
        (
            "escalations_count",
            JsonValue::Number(state.escalations_count as f64),
        ),
    ]);

    Ok(vec![
        obj([
            ("type", JsonValue::String("image".to_string())),
            ("data", JsonValue::String(data)),
            ("mimeType", JsonValue::String("image/png".to_string())),
        ]),
        obj([
            ("type", JsonValue::String("text".to_string())),
            ("text", JsonValue::String(meta.to_json_string())),
        ]),
    ])
}

pub fn tool_stats(state: &H4ServerState) -> JsonValue {
    let l1_l3_q = compute_quantiles(&state.l1_l3_samples_ms);
    let l4_q = compute_quantiles(&state.l4_samples_ms);

    obj([
        (
            "perception_tokens_used",
            JsonValue::Number(state.perception_tokens_used as f64),
        ),
        (
            "escalations_count",
            JsonValue::Number(state.escalations_count as f64),
        ),
        ("observe_calls", JsonValue::Number(state.observe_calls as f64)),
        (
            "click_attempts",
            JsonValue::Number(state.click_attempts as f64),
        ),
        (
            "clicks_dispatched",
            JsonValue::Number(state.clicks_dispatched as f64),
        ),
        (
            "l2_cache_hits",
            JsonValue::Number(state.gate.cache_hits() as f64),
        ),
        (
            "l2_cache_misses",
            JsonValue::Number(state.gate.cache_misses() as f64),
        ),
        ("l2_hit_rate", JsonValue::Number(state.gate.cache_hit_rate())),
        (
            "l3_aborts_prevented",
            JsonValue::Number(state.l3_aborts_prevented as f64),
        ),
        (
            "l1_l3_latency_ms",
            obj([
                ("count", JsonValue::Number(l1_l3_q.count as f64)),
                ("p50", JsonValue::Number(l1_l3_q.p50)),
                ("p95", JsonValue::Number(l1_l3_q.p95)),
                ("p99", JsonValue::Number(l1_l3_q.p99)),
            ]),
        ),
        (
            "l4_latency_ms",
            obj([
                ("count", JsonValue::Number(l4_q.count as f64)),
                ("p50", JsonValue::Number(l4_q.p50)),
                ("p95", JsonValue::Number(l4_q.p95)),
                ("p99", JsonValue::Number(l4_q.p99)),
            ]),
        ),
        ("ep_name", JsonValue::String(state.ep_name.clone())),
        ("gpu_adapter", JsonValue::String(state.gpu_adapter.clone())),
        (
            "capture_backend",
            JsonValue::String(
                if state.push_daemon.is_some() {
                    "window_scoped_push_daemon"
                } else if state.dxgi.is_some() {
                    "dxgi_display_fallback"
                } else {
                    "none"
                }
                .to_string(),
            ),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use l2_l3_gate::L2L3Gate;

    #[test]
    fn l3_gate_aborts_on_toctou_ssim_and_z_order_occlusion() {
        let gate = L2L3Gate::new();
        let ref_luma = vec![120u8; 200 * 200];
        let mut live_luma = ref_luma.clone();
        // Corrupt patch around (100, 100) to simulate TOCTOU visual shift
        for y in 40..160 {
            for x in 40..160 {
                live_luma[y * 200 + x] = if (x + y) % 2 == 0 { 0 } else { 255 };
            }
        }
        let ssim = compute_local_patch_ssim(&ref_luma, &live_luma, 200, 200, 100, 100, 160).unwrap();
        let diff = compute_global_diff_ratio(&ref_luma, &live_luma, 20).unwrap();

        let intent = ActionIntent {
            target_ref_id: 10,
            expected_label: "Submit".to_string(),
            proposed_cx: 100,
            proposed_cy: 100,
            t_obs_ns: 1,
            reference_fingerprint: StateFingerprint4::default(),
        };
        let target = PaintOrderNode {
            backend_node_id: 10,
            paint_order: 10,
            bounds: RectI32 {
                x: 80,
                y: 80,
                width: 40,
                height: 40,
            },
            role: "button".to_string(),
            accessible_name: "Submit".to_string(),
            interactive: true,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let verdict = gate
            .verify_pre_action(&intent, &[target.clone()], ssim, diff, 1_000)
            .unwrap();
        assert!(!verdict.allow_dispatch);

        // Now test Z-order occlusion with clean SSIM=1.0, diff=0.0
        let occluder = PaintOrderNode {
            backend_node_id: 99,
            paint_order: 20,
            bounds: RectI32 {
                x: 0,
                y: 0,
                width: 200,
                height: 200,
            },
            role: "div".to_string(),
            accessible_name: "Modal".to_string(),
            interactive: false,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let occ_verdict = gate
            .verify_pre_action(&intent, &[target, occluder], 1.0, 0.0, 1_000)
            .unwrap();
        assert!(!occ_verdict.allow_dispatch);
        assert!(matches!(
            occ_verdict.abort_reason,
            Some(AbortReason::ZOrderOccluded { top_node_id: 99, .. })
        ));
    }

    #[test]
    fn explicit_coords_preserve_position_while_dom_ref_snaps() {
        let verdict = PreActionVerdict {
            allow_dispatch: true,
            snapped_node_id: Some(42),
            snapped_cx: 400,
            snapped_cy: 300,
            patch_ssim: 0.99,
            global_diff_ratio: 0.0,
            abort_reason: None,
            gate_latency_ns: 500,
        };

        // Explicit (x, y) without ref_id -> preserve_coords = true -> keeps (125.0, 220.0)
        assert_eq!(
            resolve_dispatch_coordinates(125.0, 220.0, true, false, &verdict),
            (125.0, 220.0)
        );
        // L4 ONNX source -> keeps (125.0, 220.0)
        assert_eq!(
            resolve_dispatch_coordinates(125.0, 220.0, false, true, &verdict),
            (125.0, 220.0)
        );
        // DOM ref_id without preserve_coordinates -> snaps to verdict (400.0, 300.0)
        assert_eq!(
            resolve_dispatch_coordinates(125.0, 220.0, false, false, &verdict),
            (400.0, 300.0)
        );
    }

    #[test]
    fn shadow_dom_z_stack_passes_over_pointer_events_none_decoy_and_aborts_on_overlay() {
        let gate = L2L3Gate::new();
        let intent = ActionIntent {
            target_ref_id: 0,
            expected_label: String::new(),
            proposed_cx: 160,
            proposed_cy: 120,
            t_obs_ns: 1,
            reference_fingerprint: StateFingerprint4::default(),
        };

        // Simulates query_live_z_stack output: pointer-events:none decoy (30),
        // Shadow-DOM CTA (20, in_shadow_dom=true), Shadow host (10).
        let decoy = PaintOrderNode {
            backend_node_id: 101,
            paint_order: 30,
            bounds: RectI32 { x: 0, y: 0, width: 320, height: 240 },
            role: "div".to_string(),
            accessible_name: String::new(),
            interactive: false,
            pointer_events_none: true,
            in_shadow_dom: true,
        };
        let shadow_cta = PaintOrderNode {
            backend_node_id: 102,
            paint_order: 20,
            bounds: RectI32 { x: 120, y: 100, width: 80, height: 40 },
            role: "button".to_string(),
            accessible_name: "Shadow CTA".to_string(),
            interactive: true,
            pointer_events_none: false,
            in_shadow_dom: true,
        };
        let host = PaintOrderNode {
            backend_node_id: 100,
            paint_order: 10,
            bounds: RectI32 { x: 100, y: 80, width: 120, height: 80 },
            role: "div".to_string(),
            accessible_name: String::new(),
            interactive: false,
            pointer_events_none: false,
            in_shadow_dom: false,
        };

        let pass_verdict = gate
            .verify_pre_action(
                &intent,
                &[decoy.clone(), shadow_cta.clone(), host.clone()],
                1.0,
                0.0,
                1_000,
            )
            .unwrap();
        assert!(pass_verdict.allow_dispatch);
        assert_eq!(pass_verdict.snapped_node_id, Some(102));

        // Now place a real outer overlay above the shadow host (paint_order 40)
        let real_overlay = PaintOrderNode {
            backend_node_id: 200,
            paint_order: 40,
            bounds: RectI32 { x: 0, y: 0, width: 320, height: 240 },
            role: "div".to_string(),
            accessible_name: "Blocking Modal".to_string(),
            interactive: false,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let abort_verdict = gate
            .verify_pre_action(
                &intent,
                &[real_overlay, decoy, shadow_cta, host],
                1.0,
                0.0,
                1_000,
            )
            .unwrap();
        assert!(!abort_verdict.allow_dispatch);
        assert!(matches!(
            abort_verdict.abort_reason,
            Some(AbortReason::ZOrderOccluded { top_node_id: 200, .. })
        ));
    }

    #[test]
    fn select_option_validates_required_arguments() {
        let mut state = H4ServerState::new();

        let err_target = tool_select_option(&mut state, &obj([("value", JsonValue::String("us".to_string()))]))
            .unwrap_err();
        assert!(err_target.contains("ref_id or selector"));

        let err_opt = tool_select_option(&mut state, &obj([("selector", JsonValue::String("select#country".to_string()))]))
            .unwrap_err();
        assert!(err_opt.contains("value or label"));
    }

    #[test]
    fn l2_observed_delta_emits_only_added_mutated_and_removed() {
        let prev = vec![
            ObservedElement {
                ref_id: "r1".to_string(),
                backend_node_id: 10001,
                role: "button".to_string(),
                label: "Save".to_string(),
                bbox: [10.0, 20.0, 80.0, 32.0],
                source: "cdp".to_string(),
                confidence: 1.0,
            },
            ObservedElement {
                ref_id: "r2".to_string(),
                backend_node_id: 10002,
                role: "button".to_string(),
                label: "Cancel".to_string(),
                bbox: [100.0, 20.0, 80.0, 32.0],
                source: "cdp".to_string(),
                confidence: 1.0,
            },
        ];
        let curr = vec![
            // Unchanged (within 2px jitter tolerance)
            ObservedElement {
                ref_id: "r1".to_string(),
                backend_node_id: 10001,
                role: "button".to_string(),
                label: "Save".to_string(),
                bbox: [10.5, 20.0, 80.0, 32.0],
                source: "cdp".to_string(),
                confidence: 1.0,
            },
            // Added new element; r2 removed
            ObservedElement {
                ref_id: "r3".to_string(),
                backend_node_id: 10003,
                role: "text_button".to_string(),
                label: "Confirm".to_string(),
                bbox: [200.0, 20.0, 90.0, 32.0],
                source: "l4_onnx".to_string(),
                confidence: 0.91,
            },
        ];

        let (changed, removed) = compute_observed_delta(&prev, &curr);
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].ref_id, "r3");
        assert_eq!(removed, vec!["r2".to_string()]);
    }

    #[test]
    fn self_healing_abort_json_includes_occluder_and_refreshed_target() {
        let verdict = PreActionVerdict {
            allow_dispatch: false,
            snapped_node_id: None,
            snapped_cx: 150,
            snapped_cy: 120,
            patch_ssim: 0.99,
            global_diff_ratio: 0.01,
            abort_reason: Some(AbortReason::ZOrderOccluded {
                top_node_id: 999,
                expected_ref_id: 42,
            }),
            gate_latency_ns: 500,
        };
        let z_stack = vec![PaintOrderNode {
            backend_node_id: 999,
            paint_order: 50,
            bounds: RectI32 {
                x: 0,
                y: 0,
                width: 400,
                height: 400,
            },
            role: "dialog".to_string(),
            accessible_name: "Cookie Banner".to_string(),
            interactive: false,
            pointer_events_none: false,
            in_shadow_dom: false,
        }];
        let refreshed = RefreshedTargetInfo {
            exists: true,
            visible: true,
            bbox: [110.0, 100.0, 80.0, 40.0],
            cx: 150.0,
            cy: 120.0,
            label: "Submit".to_string(),
            role: "button".to_string(),
        };

        let out = build_l3_abort_json(150.0, 120.0, &verdict, 1.2, &z_stack, Some(&refreshed));
        assert_eq!(out.get_bool("aborted"), Some(true));
        assert_eq!(
            out.get_str("recovery_hint"),
            Some("occluded_by_overlay_dismiss_or_reobserve")
        );
        assert_eq!(
            out.get("occluding_element").and_then(|v| v.get_str("label")),
            Some("Cookie Banner")
        );
        assert_eq!(
            out.get("refreshed_target").and_then(|v| v.get_str("label")),
            Some("Submit")
        );
    }

    #[test]
    fn compact_dsl_compresses_observed_elements_and_removals() {
        let elements = vec![
            ObservedElement {
                ref_id: "r1".to_string(),
                backend_node_id: 10001,
                role: "button".to_string(),
                label: "Submit Order".to_string(),
                bbox: [410.2, 320.4, 88.0, 36.0],
                source: "cdp".to_string(),
                confidence: 1.0,
            },
            ObservedElement {
                ref_id: "r3".to_string(),
                backend_node_id: 10003,
                role: "text_button".to_string(),
                label: "Canvas OK".to_string(),
                bbox: [200.0, 150.0, 72.0, 28.0],
                source: "l4_onnx".to_string(),
                confidence: 0.92,
            },
        ];
        let removed = vec!["r2".to_string(), "r4".to_string()];
        let dsl = format_elements_compact_dsl(&elements, &removed);
        assert!(dsl.contains("r1 btn \"Submit Order\" [410,320,88,36]"));
        assert!(dsl.contains("r3 tbtn \"Canvas OK\" [200,150,72,28] *l4"));
        assert!(dsl.contains("-r2 -r4"));
    }
}
