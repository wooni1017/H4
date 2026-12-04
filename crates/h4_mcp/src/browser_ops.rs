//! Phase 4A: Universal Real-World Browser Operations (`crates/h4_mcp/src/browser_ops.rs`).
//!
//! Adds essential browser-wide primitives required for general web agents:
//! - `h4_navigate`: URL navigation, back/forward/reload, and automatic L2 delta reset
//! - `h4_tabs`: list, switch, open, and close Chrome tabs via CDP HTTP + WS rebind
//! - `h4_hover`: hover dispatch to trigger dropdowns/tooltips
//! - `h4_wait_for`: SPA async wait for text or CSS selector appearance
//! - `h4_read_text`: structured non-interactive page text extraction (articles, prices, errors)
//! - `h4_handle_dialog`: JS alert/confirm/prompt dismissal via CDP `Page.handleJavaScriptDialog`

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use crate::cdp_client::CdpRpcClient;
use crate::json::{obj, parse_json, JsonValue};
use crate::state::H4ServerState;
use crate::tools::{cdp_eval_json, ensure_attached};

/// Lightweight HTTP/1.1 helper against local CDP endpoint (`http://host:port/path`).
/// Properly honors `Content-Length` and `Transfer-Encoding: chunked` so Chrome's HTTP
/// keep-alive connections return immediately (<1ms) instead of waiting for read timeout.
fn cdp_http_request(cdp_base: &str, method: &str, path: &str) -> Result<String, String> {
    let trimmed = cdp_base
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let host_port = trimmed.split('/').next().unwrap_or("127.0.0.1:9222");
    let normalized = if host_port.starts_with("localhost:") {
        host_port.replacen("localhost:", "127.0.0.1:", 1)
    } else {
        host_port.to_string()
    };
    let mut stream = TcpStream::connect(&normalized)
        .map_err(|e| format!("CDP HTTP connect to {normalized} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_nodelay(true);

    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("CDP HTTP write failed: {e}"))?;

    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let hdr_end = loop {
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("CDP HTTP header read failed: {e}"))?;
        if n == 0 {
            return Err("CDP HTTP connection closed before headers".to_string());
        }
        raw.extend_from_slice(&buf[..n]);
    };

    let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]).to_ascii_lowercase();
    let content_len: Option<usize> = hdr_str
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse::<usize>().ok());
    let is_chunked = hdr_str.contains("transfer-encoding: chunked");

    const MAX_CDP_HTTP_BODY: usize = 16 * 1024 * 1024;
    if let Some(cl) = content_len {
        if cl > MAX_CDP_HTTP_BODY {
            return Err(format!("CDP HTTP response too large: {cl} bytes"));
        }
        let target_len = hdr_end
            .checked_add(cl)
            .ok_or_else(|| "CDP HTTP content-length overflow".to_string())?;
        while raw.len() < target_len {
            let n = stream
                .read(&mut buf)
                .map_err(|e| format!("CDP HTTP body read failed: {e}"))?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
        }
        let end = target_len.min(raw.len());
        return Ok(String::from_utf8_lossy(&raw[hdr_end..end]).into_owned());
    }

    if is_chunked {
        let max_raw = hdr_end.saturating_add(MAX_CDP_HTTP_BODY).saturating_add(65536);
        while !raw[hdr_end..].windows(5).any(|w| w == b"0\r\n\r\n") && raw.len() < max_raw {
            let n = stream
                .read(&mut buf)
                .map_err(|e| format!("CDP HTTP chunked read failed: {e}"))?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
        }
        let body = &raw[hdr_end..];
        let mut decoded = Vec::new();
        let mut idx = 0usize;
        while idx < body.len() {
            let Some(rel_end) = body[idx..].windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let size_hex = String::from_utf8_lossy(&body[idx..idx + rel_end]);
            let sz = usize::from_str_radix(size_hex.split(';').next().unwrap_or("").trim(), 16)
                .unwrap_or(0);
            idx = match idx.checked_add(rel_end).and_then(|v| v.checked_add(2)) {
                Some(v) => v,
                None => break,
            };
            let Some(chunk_end) = idx.checked_add(sz) else {
                break;
            };
            if sz == 0 || chunk_end > body.len() || decoded.len().saturating_add(sz) > MAX_CDP_HTTP_BODY {
                break;
            }
            decoded.extend_from_slice(&body[idx..chunk_end]);
            idx = chunk_end.saturating_add(2);
        }
        return Ok(String::from_utf8_lossy(&decoded).into_owned());
    }

    let _ = stream.read_to_end(&mut raw);
    Ok(String::from_utf8_lossy(&raw[hdr_end..]).into_owned())
}

/// Pure-Rust standard Base64 decoder (zero external crate dependencies) used for
/// local 0-token `<canvas>` RGBA pixel transfer from Chromium CDP to L4 ONNX.
pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() / 4).saturating_mul(3));
    let mut buf = 0u32;
    let mut bits = 0u32;
    let mut pad_count = 0u8;

    for b in input.bytes() {
        if matches!(b, b'\r' | b'\n' | b' ' | b'\t') {
            continue;
        }
        if b == b'=' {
            pad_count = pad_count.saturating_add(1);
            if pad_count > 2 {
                return Err("invalid base64: excessive padding".to_string());
            }
            continue;
        }
        if pad_count > 0 {
            return Err("invalid base64: data after '=' padding".to_string());
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 byte: {b}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    if bits == 6 {
        return Err("invalid base64: truncated trailing quantum".to_string());
    }
    Ok(out)
}

/// `h4_navigate`: Navigate to a URL or execute `back` / `forward` / `reload`.
/// Automatically resets L2 observed refs so the next `h4_observe(mode="delta")` starts clean.
pub(crate) fn tool_navigate(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let url = args.get_str("url").map(str::trim).filter(|s| !s.is_empty());
    let action = args
        .get_str("action")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("goto");

    match action {
        "goto" => {
            if url.is_none() {
                return Err(
                    "h4_navigate requires 'url' (or action='back'|'forward'|'reload')".to_string(),
                );
            }
        }
        "back" | "forward" | "reload" => {}
        other => {
            return Err(format!(
                "h4_navigate: unsupported action '{other}' (expected 'goto'|'back'|'forward'|'reload')"
            ));
        }
    }

    ensure_attached(state)?;
    let t0 = Instant::now();
    let timeout_ms = args.get_u64("timeout_ms").unwrap_or(5000).min(15_000);

    {
        let rpc = state
            .cdp_rpc
            .as_mut()
            .ok_or_else(|| "CDP RPC client not connected".to_string())?;
        match action {
            "back" => {
                let _ = cdp_eval_json(rpc, "history.back(); true")?;
            }
            "forward" => {
                let _ = cdp_eval_json(rpc, "history.forward(); true")?;
            }
            "reload" => {
                rpc.call("Page.reload", obj([]))?;
            }
            "goto" => {
                let target_url = url.ok_or_else(|| {
                    "h4_navigate requires 'url' for action='goto'".to_string()
                })?;
                rpc.call(
                    "Page.navigate",
                    obj([("url", JsonValue::String(target_url.to_string()))]),
                )?;
            }
            _ => unreachable!("action validated above"),
        }

        // Wait briefly for document.readyState === 'complete' or 'interactive'
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        while Instant::now() < deadline {
            if let Ok(rs) = cdp_eval_json(rpc, "document.readyState") {
                if rs.as_str() == Some("complete") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    // Reset L2 delta state on navigation
    state.last_observed_refs.clear();
    state.last_url.clear();

    let (final_url, final_title) = if let Some(rpc) = state.cdp_rpc.as_mut() {
        let info = cdp_eval_json(rpc, "({ url: location.href, title: document.title || '' })")
            .unwrap_or(JsonValue::Null);
        (
            info.get_str("url").unwrap_or("").to_string(),
            info.get_str("title").unwrap_or("").to_string(),
        )
    } else {
        (String::new(), String::new())
    };
    state.last_url = final_url.clone();

    Ok(obj([
        ("ok", JsonValue::Bool(true)),
        ("action", JsonValue::String(action.to_string())),
        ("url", JsonValue::String(final_url)),
        ("title", JsonValue::String(final_title)),
        (
            "latency_ms",
            JsonValue::Number(t0.elapsed().as_secs_f64() * 1000.0),
        ),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_tabs`: List, switch, open (`new`), or close browser tabs via CDP HTTP + WS rebind.
pub(crate) fn tool_tabs(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let action = args.get_str("action").unwrap_or("list").trim();
    let cdp_base = if state.cdp_url.is_empty() {
        std::env::var("H4_CDP_URL").unwrap_or_else(|_| "http://127.0.0.1:9222".to_string())
    } else {
        state.cdp_url.clone()
    };

    match action {
        "list" => {
            let body = cdp_http_request(&cdp_base, "GET", "/json/list")?;
            let parsed = parse_json(&body).map_err(|e| format!("failed to parse /json/list: {e}"))?;
            let pages: Vec<JsonValue> = parsed
                .as_array()
                .unwrap_or(&[])
                .iter()
                .filter(|t| t.get_str("type") == Some("page"))
                .map(|t| {
                    let ws = t.get_str("webSocketDebuggerUrl").unwrap_or("");
                    obj([
                        ("id", JsonValue::String(t.get_str("id").unwrap_or("").to_string())),
                        ("title", JsonValue::String(t.get_str("title").unwrap_or("").to_string())),
                        ("url", JsonValue::String(t.get_str("url").unwrap_or("").to_string())),
                        ("active", JsonValue::Bool(!ws.is_empty() && ws == state.ws_url)),
                    ])
                })
                .collect();
            Ok(obj([
                ("action", JsonValue::String("list".to_string())),
                ("tabs", JsonValue::Array(pages)),
                ("t_pv_tokens", JsonValue::Number(0.0)),
            ]))
        }
        "switch" => {
            let target_id = args
                .get_str("target_id")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "h4_tabs(action='switch') requires 'target_id'".to_string())?;
            let _ = cdp_http_request(&cdp_base, "GET", &format!("/json/activate/{target_id}"))?;
            let body = cdp_http_request(&cdp_base, "GET", "/json/list")?;
            let parsed = parse_json(&body).map_err(|e| format!("failed to parse /json/list: {e}"))?;
            let ws_url = parsed
                .as_array()
                .unwrap_or(&[])
                .iter()
                .find(|t| t.get_str("id") == Some(target_id))
                .and_then(|t| t.get_str("webSocketDebuggerUrl"))
                .ok_or_else(|| format!("tab '{target_id}' not found or missing ws url"))?
                .to_string();
            let mut rpc = CdpRpcClient::connect_ws_url(&ws_url, Duration::from_secs(5))?;
            rpc.enable_page_domain();
            state.cdp_rpc = Some(rpc);
            state.ws_url = ws_url.clone();
            state.attached = true;
            state.last_observed_refs.clear();
            state.last_url.clear();
            Ok(obj([
                ("action", JsonValue::String("switch".to_string())),
                ("target_id", JsonValue::String(target_id.to_string())),
                ("ws_url", JsonValue::String(ws_url)),
                ("t_pv_tokens", JsonValue::Number(0.0)),
            ]))
        }
        "new" => {
            let url = args.get_str("url").unwrap_or("about:blank");
            let path = if url == "about:blank" {
                "/json/new".to_string()
            } else {
                format!("/json/new?{url}")
            };
            let body = cdp_http_request(&cdp_base, "PUT", &path)
                .or_else(|_| cdp_http_request(&cdp_base, "GET", &path))?;
            let parsed = parse_json(&body).map_err(|e| format!("failed to parse /json/new: {e}"))?;
            let id = parsed.get_str("id").unwrap_or("").to_string();
            let ws_url = parsed
                .get_str("webSocketDebuggerUrl")
                .unwrap_or("")
                .to_string();
            if !ws_url.is_empty() {
                let mut rpc = CdpRpcClient::connect_ws_url(&ws_url, Duration::from_secs(5))?;
                rpc.enable_page_domain();
                state.cdp_rpc = Some(rpc);
                state.ws_url = ws_url.clone();
                state.attached = true;
                state.last_observed_refs.clear();
                state.last_url.clear();
            }
            Ok(obj([
                ("action", JsonValue::String("new".to_string())),
                ("target_id", JsonValue::String(id)),
                ("ws_url", JsonValue::String(ws_url)),
                ("t_pv_tokens", JsonValue::Number(0.0)),
            ]))
        }
        "close" => {
            let target_id = args
                .get_str("target_id")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "h4_tabs(action='close') requires 'target_id'".to_string())?;
            let _ = cdp_http_request(&cdp_base, "GET", &format!("/json/close/{target_id}"))?;
            Ok(obj([
                ("action", JsonValue::String("close".to_string())),
                ("target_id", JsonValue::String(target_id.to_string())),
                ("closed", JsonValue::Bool(true)),
                ("t_pv_tokens", JsonValue::Number(0.0)),
            ]))
        }
        other => Err(format!("h4_tabs unsupported action: '{other}'")),
    }
}

/// `h4_hover`: Dispatches a CDP `mouseMoved` event over a target `ref_id` or `(x, y)`
/// to open hover menus/tooltips.
pub(crate) fn tool_hover(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let ref_id_str = args.get_str("ref_id");
    let ref_id_num = args.get_u64("ref_id");
    let matched_el = state.find_ref(ref_id_str, ref_id_num).cloned();
    let (cx, cy) = if let Some(el) = matched_el {
        (
            args.get_f64("x").unwrap_or(el.bbox[0] + el.bbox[2] * 0.5),
            args.get_f64("y").unwrap_or(el.bbox[1] + el.bbox[3] * 0.5),
        )
    } else if let (Some(x), Some(y)) = (args.get_f64("x"), args.get_f64("y")) {
        (x, y)
    } else {
        return Err("h4_hover requires valid ref_id or (x, y) coordinates".to_string());
    };

    ensure_attached(state)?;
    let t0 = Instant::now();
    let rpc = state
        .cdp_rpc
        .as_mut()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;
    rpc.call(
        "Input.dispatchMouseEvent",
        obj([
            ("type", JsonValue::String("mouseMoved".to_string())),
            ("x", JsonValue::Number(cx)),
            ("y", JsonValue::Number(cy)),
        ]),
    )?;
    Ok(obj([
        ("dispatched", JsonValue::Bool(true)),
        ("x", JsonValue::Number(cx)),
        ("y", JsonValue::Number(cy)),
        (
            "latency_ms",
            JsonValue::Number(t0.elapsed().as_secs_f64() * 1000.0),
        ),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_wait_for`: Polls DOM until `text` appears in `document.body.innerText` or `selector`
/// matches a visible element, up to `timeout_ms` (default 3000ms).
pub(crate) fn tool_wait_for(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let text = args.get_str("text").map(str::trim).filter(|s| !s.is_empty());
    let selector = args
        .get_str("selector")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if text.is_none() && selector.is_none() {
        return Err("h4_wait_for requires 'text' or 'selector'".to_string());
    }
    let timeout_ms = args.get_u64("timeout_ms").unwrap_or(3000).min(30_000);
    ensure_attached(state)?;

    let text_js = text
        .map(|s| JsonValue::String(s.to_string()).to_json_string())
        .unwrap_or_else(|| "null".to_string());
    let sel_js = selector
        .map(|s| JsonValue::String(s.to_string()).to_json_string())
        .unwrap_or_else(|| "null".to_string());
    let check_js = format!(
        r#"(() => {{
            const t = {text_js};
            const s = {sel_js};
            const textOk = t === null || ((document.body && document.body.innerText) || '').includes(t);
            let selOk = s === null;
            if (s !== null) {{
                const el = document.querySelector(s);
                if (el) {{
                    const r = el.getBoundingClientRect();
                    selOk = r.width > 0 && r.height > 0;
                }}
            }}
            return textOk && selOk;
        }})()"#
    );

    let t0 = Instant::now();
    let deadline = t0 + Duration::from_millis(timeout_ms);
    let mut matched = false;
    while Instant::now() <= deadline {
        if let Some(rpc) = state.cdp_rpc.as_mut() {
            if let Ok(val) = cdp_eval_json(rpc, &check_js) {
                if val.as_bool() == Some(true) {
                    matched = true;
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    Ok(obj([
        ("matched", JsonValue::Bool(matched)),
        (
            "waited_ms",
            JsonValue::Number(t0.elapsed().as_secs_f64() * 1000.0),
        ),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_read_text`: Extracts normalized readable text (headings, alerts, tables, body)
/// from the page or a specific CSS selector, bounded by `max_chars` (default 3000).
pub(crate) fn tool_read_text(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let selector = args
        .get_str("selector")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let max_chars = args.get_u64("max_chars").unwrap_or(3000).clamp(100, 20_000);
    ensure_attached(state)?;
    let t0 = Instant::now();

    let sel_js = selector
        .map(|s| JsonValue::String(s.to_string()).to_json_string())
        .unwrap_or_else(|| "null".to_string());
    let js = format!(
        r#"(() => {{
            const sel = {sel_js};
            const root = sel ? document.querySelector(sel) : (document.querySelector('main') || document.body);
            if (!root) return {{ found: false, text: '', url: location.href, title: document.title || '' }};
            const raw = (root.innerText || '').replace(/\r\n/g, '\n').replace(/[ \t]+/g, ' ').replace(/\n{{3,}}/g, '\n\n').trim();
            const truncated = raw.length > {max_chars};
            return {{
                found: true,
                text: raw.slice(0, {max_chars}),
                total_chars: raw.length,
                truncated,
                url: location.href,
                title: document.title || ''
            }};
        }})()"#
    );
    let rpc = state
        .cdp_rpc
        .as_mut()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;
    let val = cdp_eval_json(rpc, &js)?;

    Ok(obj([
        ("found", JsonValue::Bool(val.get_bool("found").unwrap_or(false))),
        ("url", JsonValue::String(val.get_str("url").unwrap_or("").to_string())),
        ("title", JsonValue::String(val.get_str("title").unwrap_or("").to_string())),
        ("text", JsonValue::String(val.get_str("text").unwrap_or("").to_string())),
        ("total_chars", JsonValue::Number(val.get_f64("total_chars").unwrap_or(0.0))),
        ("truncated", JsonValue::Bool(val.get_bool("truncated").unwrap_or(false))),
        (
            "latency_ms",
            JsonValue::Number(t0.elapsed().as_secs_f64() * 1000.0),
        ),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_handle_dialog`: Accepts or dismisses an open JS `alert`/`confirm`/`prompt` dialog.
pub(crate) fn tool_handle_dialog(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let accept = args.get_bool("accept").unwrap_or(true);
    let prompt_text = args.get_str("prompt_text");
    ensure_attached(state)?;

    let mut params = vec![("accept", JsonValue::Bool(accept))];
    if let Some(pt) = prompt_text {
        params.push(("promptText", JsonValue::String(pt.to_string())));
    }
    let rpc = state
        .cdp_rpc
        .as_mut()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;
    rpc.call("Page.handleJavaScriptDialog", obj(params))?;

    Ok(obj([
        ("handled", JsonValue::Bool(true)),
        ("accept", JsonValue::Bool(accept)),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_upload_file`: Sets local file path(s) on an `<input type="file">` element directly
/// via CDP `DOM.setFileInputFiles` without opening a blocking OS file chooser dialog.
pub(crate) fn tool_upload_file(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let selector = args
        .get_str("selector")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("input[type=\"file\"]");
    let files_arr = args
        .get("files")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "h4_upload_file requires a non-empty 'files' array of local paths".to_string())?;
    if files_arr.is_empty() {
        return Err("h4_upload_file 'files' array must not be empty".to_string());
    }

    let mut validated_files = Vec::with_capacity(files_arr.len());
    for item in files_arr {
        let p = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "h4_upload_file 'files' entries must be non-empty strings".to_string())?;
        if !std::path::Path::new(p).is_file() {
            return Err(format!("h4_upload_file: file not found on disk: '{p}'"));
        }
        validated_files.push(JsonValue::String(p.to_string()));
    }

    ensure_attached(state)?;
    let t0 = Instant::now();
    let rpc = state
        .cdp_rpc
        .as_mut()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;

    let doc = rpc.call("DOM.getDocument", obj([("depth", JsonValue::Number(1.0))]))?;
    let root_id = doc
        .get("root")
        .and_then(|r| r.get_u64("nodeId"))
        .ok_or_else(|| "h4_upload_file: DOM.getDocument missing root nodeId".to_string())?;

    let q = rpc.call(
        "DOM.querySelector",
        obj([
            ("nodeId", JsonValue::Number(root_id as f64)),
            ("selector", JsonValue::String(selector.to_string())),
        ]),
    )?;
    let node_id = q
        .get_u64("nodeId")
        .filter(|&id| id > 0)
        .ok_or_else(|| format!("h4_upload_file: no element matched selector '{selector}'"))?;

    let count = validated_files.len();
    rpc.call(
        "DOM.setFileInputFiles",
        obj([
            ("nodeId", JsonValue::Number(node_id as f64)),
            ("files", JsonValue::Array(validated_files)),
        ]),
    )?;

    Ok(obj([
        ("uploaded", JsonValue::Bool(true)),
        ("selector", JsonValue::String(selector.to_string())),
        ("file_count", JsonValue::Number(count as f64)),
        (
            "latency_ms",
            JsonValue::Number(t0.elapsed().as_secs_f64() * 1000.0),
        ),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decoder_roundtrips_binary_pixels() {
        // "Hi!" -> "SGkh"
        assert_eq!(decode_base64("SGkh").unwrap(), b"Hi!");
        // [255, 0, 128, 255] -> "/wCA/w=="
        assert_eq!(decode_base64("/wCA/w==").unwrap(), vec![255, 0, 128, 255]);
        assert!(decode_base64("invalid$$$").is_err());
        assert!(decode_base64("SG=k").is_err());
        assert!(decode_base64("SGkh===").is_err());
        assert!(decode_base64("A").is_err());
    }

    #[test]
    fn universal_browser_ops_validate_required_arguments() {
        let mut state = H4ServerState::new();
        assert!(tool_navigate(&mut state, &obj([])).is_err());
        assert!(tool_navigate(
            &mut state,
            &obj([("action", JsonValue::String("teleport".to_string()))])
        )
        .is_err());
        assert!(tool_tabs(&mut state, &obj([("action", JsonValue::String("switch".to_string()))])).is_err());
        assert!(tool_hover(&mut state, &obj([])).is_err());
        assert!(tool_wait_for(&mut state, &obj([])).is_err());
        assert!(tool_upload_file(&mut state, &obj([])).is_err());
        assert!(tool_upload_file(
            &mut state,
            &obj([(
                "files",
                JsonValue::Array(vec![JsonValue::String("Z:/nonexistent_h4_file_12345.bin".to_string())])
            )])
        )
        .is_err());
    }
}
