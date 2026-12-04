use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use contracts::{ActionIntent, RectI32, StateFingerprint4};
use l1_tap::{AsyncPushCaptureDaemon, DxgiOutputDuplicationTap, TcpWebSocketCdpTransport};
use l2_l3_gate::L2L3Gate;
use l4_vision::{L4VisionEngine, OnnxRuntimeSession};

use crate::cdp_client::CdpRpcClient;

/// Single observed UI element returned by `h4_observe`.
#[derive(Debug, Clone)]
pub struct ObservedElement {
    pub ref_id: String,
    pub backend_node_id: u64,
    pub role: String,
    pub label: String,
    pub bbox: [f64; 4],
    pub source: String,
    pub confidence: f32,
}

/// Summary quantiles for `h4_stats`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QuantileSummary {
    pub count: usize,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
}

pub fn compute_quantiles(samples: &[f64]) -> QuantileSummary {
    if samples.is_empty() {
        return QuantileSummary::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let at = |p: f64| -> f64 {
        let rank = ((p * (n as f64)).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);
        sorted[rank]
    };
    QuantileSummary {
        count: n,
        p50: at(0.50),
        p95: at(0.95),
        p99: at(0.99),
    }
}

/// Resolves the ONNX models directory using the priority chain:
/// 1. Explicit `models_dir` argument
/// 2. `H4_MODELS_DIR` environment variable
/// 3. `./models` (if `onnxruntime.dll` is present)
/// 4. Ancestor directories of the current executable containing `models/onnxruntime.dll`
/// 5. Fallback `./models`
pub fn resolve_models_dir(explicit: Option<&str>) -> PathBuf {
    if let Some(arg) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(arg);
    }
    if let Ok(env_dir) = std::env::var("H4_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let local_models = PathBuf::from("./models");
    if local_models.join("onnxruntime.dll").is_file() {
        return local_models;
    }
    if let Ok(exe_path) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe_path.parent();
        while let Some(dir) = cur {
            let candidate = dir.join("models");
            if candidate.join("onnxruntime.dll").is_file() {
                return candidate;
            }
            cur = dir.parent();
        }
    }
    local_models
}

/// Persistent in-process H4 engine state kept warm across MCP tool calls.
pub struct H4ServerState {
    pub attached: bool,
    pub cdp_url: String,
    pub ws_url: String,
    pub models_dir: PathBuf,
    pub ep_name: String,
    pub gpu_adapter: String,

    pub dxgi: Option<DxgiOutputDuplicationTap>,
    pub push_daemon: Option<AsyncPushCaptureDaemon>,
    pub window_scoped: bool,
    pub last_push_seq: u64,
    pub cdp_tap: Option<TcpWebSocketCdpTransport>,
    pub cdp_rpc: Option<CdpRpcClient>,
    pub gate: L2L3Gate,
    pub l4_engine: Option<L4VisionEngine<OnnxRuntimeSession>>,
    pub onnx_warmup_rx:
        Option<Receiver<Result<(L4VisionEngine<OnnxRuntimeSession>, String, String), String>>>,

    pub frame_counter: u64,
    pub ref_luma: Vec<u8>,
    pub ref_rgb: Vec<u8>,
    pub dxgi_w: u32,
    pub dxgi_h: u32,

    pub viewport_css_w: f64,
    pub viewport_css_h: f64,
    pub window_screen_x: f64,
    pub window_screen_y: f64,
    pub chrome_offset_x: f64,
    pub chrome_offset_y: f64,
    pub dpr: f64,
    pub scroll_x: f64,
    pub scroll_y: f64,

    pub last_fingerprint: StateFingerprint4,
    pub last_t_obs_ns: u64,
    pub last_url: String,
    pub last_observed_refs: Vec<ObservedElement>,
    pub next_ref_id: usize,

    pub last_pre_roi_rgb: Vec<u8>,
    pub last_pre_roi_rect: Option<RectI32>,
    pub last_post_roi_rgb: Vec<u8>,
    pub last_action_intent: Option<ActionIntent>,

    pub perception_tokens_used: u64,
    pub escalations_count: u64,
    pub observe_calls: u64,
    pub click_attempts: u64,
    pub clicks_dispatched: u64,
    pub l3_aborts_prevented: u64,
    pub l1_l3_samples_ms: Vec<f64>,
    pub l4_samples_ms: Vec<f64>,
}

impl Default for H4ServerState {
    fn default() -> Self {
        Self::new()
    }
}

impl H4ServerState {
    pub fn new() -> Self {
        Self {
            attached: false,
            cdp_url: String::new(),
            ws_url: String::new(),
            models_dir: resolve_models_dir(None),
            ep_name: "none".to_string(),
            gpu_adapter: "none".to_string(),
            dxgi: None,
            push_daemon: None,
            window_scoped: false,
            last_push_seq: 0,
            cdp_tap: None,
            cdp_rpc: None,
            gate: L2L3Gate::new(),
            l4_engine: None,
            onnx_warmup_rx: None,
            frame_counter: 0,
            ref_luma: Vec::new(),
            ref_rgb: Vec::new(),
            dxgi_w: 0,
            dxgi_h: 0,
            viewport_css_w: 1280.0,
            viewport_css_h: 720.0,
            window_screen_x: 0.0,
            window_screen_y: 0.0,
            chrome_offset_x: 0.0,
            chrome_offset_y: 0.0,
            dpr: 1.0,
            scroll_x: 0.0,
            scroll_y: 0.0,
            last_fingerprint: StateFingerprint4::default(),
            last_t_obs_ns: 0,
            last_url: String::new(),
            last_observed_refs: Vec::new(),
            next_ref_id: 1,
            last_pre_roi_rgb: Vec::new(),
            last_pre_roi_rect: None,
            last_post_roi_rgb: Vec::new(),
            last_action_intent: None,
            perception_tokens_used: 0,
            escalations_count: 0,
            observe_calls: 0,
            click_attempts: 0,
            clicks_dispatched: 0,
            l3_aborts_prevented: 0,
            l1_l3_samples_ms: Vec::new(),
            l4_samples_ms: Vec::new(),
        }
    }

    pub fn now_ns() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
            .unwrap_or(0)
    }

    /// Polls (or optionally waits up to `wait_timeout` for) the background L4 ONNX warmup thread.
    pub fn poll_onnx_warmup(&mut self, wait_timeout: Option<Duration>) {
        if self.l4_engine.is_some() {
            self.onnx_warmup_rx = None;
            return;
        }
        let Some(rx) = self.onnx_warmup_rx.take() else {
            return;
        };
        let outcome = match wait_timeout {
            None => match rx.try_recv() {
                Ok(res) => Some(res),
                Err(TryRecvError::Empty) => {
                    self.onnx_warmup_rx = Some(rx);
                    return;
                }
                Err(TryRecvError::Disconnected) => {
                    Some(Err("ONNX warmup worker disconnected".to_string()))
                }
            },
            Some(dur) => match rx.recv_timeout(dur) {
                Ok(res) => Some(res),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    self.onnx_warmup_rx = Some(rx);
                    return;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    Some(Err("ONNX warmup worker disconnected".to_string()))
                }
            },
        };
        if let Some(res) = outcome {
            match res {
                Ok((engine, ep, gpu)) => {
                    self.ep_name = ep;
                    self.gpu_adapter = gpu;
                    eprintln!(
                        "[h4-mcp] L4 ONNX async warmup ready: ep={} adapter={}",
                        self.ep_name, self.gpu_adapter
                    );
                    self.l4_engine = Some(engine);
                }
                Err(e) => {
                    eprintln!("[h4-mcp] warning: L4 ONNX warmup failed: {e}");
                    self.ep_name = "unavailable".to_string();
                }
            }
        }
    }

    pub fn css_to_phys_point(&self, css_x: f64, css_y: f64) -> (i32, i32) {
        if self.window_scoped {
            let px = ((self.chrome_offset_x + css_x) * self.dpr).round() as i32;
            let py = ((self.chrome_offset_y + css_y) * self.dpr).round() as i32;
            return (px, py);
        }
        let px = ((self.window_screen_x + self.chrome_offset_x + css_x) * self.dpr).round() as i32;
        let py = ((self.window_screen_y + self.chrome_offset_y + css_y) * self.dpr).round() as i32;
        (px, py)
    }

    pub fn phys_to_css_rect(&self, r: RectI32) -> [f64; 4] {
        let dpr = if self.dpr > 0.0 { self.dpr } else { 1.0 };
        let (ox, oy) = if self.window_scoped {
            (self.chrome_offset_x, self.chrome_offset_y)
        } else {
            (
                self.window_screen_x + self.chrome_offset_x,
                self.window_screen_y + self.chrome_offset_y,
            )
        };
        let x = (r.x as f64 / dpr) - ox;
        let y = (r.y as f64 / dpr) - oy;
        let w = (r.width as f64) / dpr;
        let h = (r.height as f64) / dpr;
        [x, y, w, h]
    }

    pub fn css_rect_to_phys_clamped(&self, x: f64, y: f64, w: f64, h: f64) -> Option<RectI32> {
        if self.dxgi_w == 0 || self.dxgi_h == 0 || w <= 0.0 || h <= 0.0 {
            return None;
        }
        let (x0, y0) = self.css_to_phys_point(x, y);
        let (x1, y1) = self.css_to_phys_point(x + w, y + h);
        let cx0 = x0.clamp(0, self.dxgi_w as i32);
        let cy0 = y0.clamp(0, self.dxgi_h as i32);
        let cx1 = x1.clamp(0, self.dxgi_w as i32);
        let cy1 = y1.clamp(0, self.dxgi_h as i32);
        if cx1 <= cx0 || cy1 <= cy0 {
            return None;
        }
        Some(RectI32 {
            x: cx0,
            y: cy0,
            width: (cx1 - cx0) as u32,
            height: (cy1 - cy0) as u32,
        })
    }

    pub fn find_ref(&self, ref_id_str: Option<&str>, ref_id_num: Option<u64>) -> Option<&ObservedElement> {
        if let Some(s) = ref_id_str {
            if let Some(el) = self.last_observed_refs.iter().find(|e| e.ref_id == s) {
                return Some(el);
            }
            if let Ok(num) = s.parse::<u64>() {
                if let Some(el) = self.last_observed_refs.iter().find(|e| e.backend_node_id == num) {
                    return Some(el);
                }
            }
        }
        if let Some(num) = ref_id_num {
            if let Some(el) = self.last_observed_refs.iter().find(|e| e.backend_node_id == num) {
                return Some(el);
            }
        }
        None
    }
}

/// Converts packed RGB24 (`3 * width * height`) to 8-bit BT.601 luma.
pub fn rgb24_to_luma(rgb: &[u8]) -> Vec<u8> {
    let mut luma = Vec::with_capacity(rgb.len() / 3);
    for px in rgb.chunks_exact(3) {
        let y = ((77u32 * px[0] as u32 + 150u32 * px[1] as u32 + 29u32 * px[2] as u32) >> 8) as u8;
        luma.push(y);
    }
    luma
}

/// Extracts an RGB24 sub-crop `roi` from a full `frame_w x frame_h` RGB24 buffer.
pub fn extract_rgb_roi(rgb: &[u8], frame_w: u32, frame_h: u32, roi: RectI32) -> Vec<u8> {
    if frame_w == 0 || frame_h == 0 || roi.width == 0 || roi.height == 0 {
        return Vec::new();
    }
    let expected = (frame_w as usize) * (frame_h as usize) * 3;
    if rgb.len() < expected {
        return Vec::new();
    }
    let x0 = roi.x.max(0).min(frame_w as i32) as usize;
    let y0 = roi.y.max(0).min(frame_h as i32) as usize;
    let x1 = ((roi.x as i64) + (roi.width as i64))
        .max(0)
        .min(frame_w as i64) as usize;
    let y1 = ((roi.y as i64) + (roi.height as i64))
        .max(0)
        .min(frame_h as i64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return Vec::new();
    }
    let row_bytes = (x1 - x0) * 3;
    let stride = (frame_w as usize) * 3;
    let mut out = Vec::with_capacity(row_bytes * (y1 - y0));
    for y in y0..y1 {
        let off = y * stride + x0 * 3;
        out.extend_from_slice(&rgb[off..off + row_bytes]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_compute_accurately() {
        let samples: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let q = compute_quantiles(&samples);
        assert_eq!(q.count, 100);
        assert_eq!(q.p50, 50.0);
        assert_eq!(q.p95, 95.0);
        assert_eq!(q.p99, 99.0);

        let empty = compute_quantiles(&[]);
        assert_eq!(empty.count, 0);
        assert_eq!(empty.p50, 0.0);
    }

    #[test]
    fn rgb_to_luma_and_roi_extract() {
        let rgb = vec![
            255, 0, 0, 0, 255, 0,
            0, 0, 255, 255, 255, 255,
        ];
        let luma = rgb24_to_luma(&rgb);
        assert_eq!(luma.len(), 4);
        assert_eq!(luma[3], 255);

        let roi = extract_rgb_roi(&rgb, 2, 2, RectI32 { x: 1, y: 1, width: 1, height: 1 });
        assert_eq!(roi, vec![255, 255, 255]);
    }
}
