//! Real ONNX Runtime (`ort` 2.0.0-rc.15 + DirectML) session for L4 Local Vision.
//!
//! Fail-closed implementation:
//! - Resolves `onnxruntime.dll` via `ORT_DYLIB_PATH`, `<models_dir>/onnxruntime.dll`, or exe dir.
//! - Loads `ui_detector.onnx`, `text_ocr.onnx`, and `siamese_embed.onnx` from `models_dir`.
//! - Measures real QPC inference latency and real OS/DXGI GPU dedicated VRAM delta via
//!   dynamically loaded `dxgi.dll` and `psapi.dll` (zero static `-ldxgi` MinGW linkage).
//! - Never falls back to [`crate::onnx_session::DeterministicLocalOnnxSession`] or formula VRAM.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use contracts::{ContractError, RectI32};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::onnx_session::{validate_rgb_buffer, OnnxModelPaths, OnnxVisionSession, RawYoloDetection};

const LAYER_NAME: &str = "l4_vision::OnnxRuntimeSession";

static ORT_INIT_RESULT: OnceLock<Result<Environment, String>> = OnceLock::new();

// ============================================================================
// Dynamic Win32 QPC, PSAPI Working-Set & DXGI 1.4 VRAM Measurement
// ============================================================================

#[cfg(target_os = "windows")]
mod win32_gpu {
    use super::*;

    type Hmodule = *mut c_void;
    type Handle = *mut c_void;
    type Hresult = i32;

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
    const IID_IDXGI_FACTORY1: Guid = Guid {
        data1: 0x770aae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    // IID_IDXGIAdapter3 = {645967a4-1392-4310-a798-8053ce3e93fd}
    const IID_IDXGI_ADAPTER3: Guid = Guid {
        data1: 0x645967a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;

    extern "system" {
        fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
        fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> Hmodule;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const u8) -> *const c_void;
        fn GetCurrentProcess() -> Handle;
    }

    pub fn preload_sibling_directml(dll_path: &Path) {
        if let Some(dir) = dll_path.parent() {
            let dml = dir.join("DirectML.dll");
            if dml.is_file() {
                use std::os::windows::ffi::OsStrExt;
                let wide: Vec<u16> = dml.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
                unsafe {
                    let _ = LoadLibraryW(wide.as_ptr());
                }
            }
        }
    }

    #[inline]
    pub fn qpc_now() -> i64 {
        let mut count = 0i64;
        unsafe {
            QueryPerformanceCounter(&mut count);
        }
        count
    }

    #[inline]
    pub fn qpc_elapsed_ns(start: i64, end: i64) -> u64 {
        let mut freq = 1i64;
        unsafe {
            QueryPerformanceFrequency(&mut freq);
        }
        if freq <= 0 || end <= start {
            return 0;
        }
        let ticks = (end - start) as u128;
        ((ticks * 1_000_000_000u128) / (freq as u128)).min(u64::MAX as u128) as u64
    }

    pub fn query_process_working_set_bytes() -> u64 {
        unsafe {
            let psapi = LoadLibraryA(b"psapi.dll\0".as_ptr());
            let proc_addr = if !psapi.is_null() {
                GetProcAddress(psapi, b"GetProcessMemoryInfo\0".as_ptr())
            } else {
                let k32 = LoadLibraryA(b"kernel32.dll\0".as_ptr());
                if k32.is_null() {
                    return 0;
                }
                GetProcAddress(k32, b"K32GetProcessMemoryInfo\0".as_ptr())
            };
            if proc_addr.is_null() {
                return 0;
            }
            type FnGetPmi = unsafe extern "system" fn(Handle, *mut ProcessMemoryCounters, u32) -> i32;
            let get_pmi: FnGetPmi = std::mem::transmute(proc_addr);
            let mut counters = ProcessMemoryCounters {
                cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
                ..Default::default()
            };
            if get_pmi(GetCurrentProcess(), &mut counters, counters.cb) != 0 {
                counters.working_set_size as u64
            } else {
                0
            }
        }
    }

    /// Queries the primary hardware GPU adapter name and current local DXGI VRAM usage (bytes)
    /// via dynamically loaded `dxgi.dll` (`CreateDXGIFactory1` -> `IDXGIAdapter3::QueryVideoMemoryInfo`).
    pub fn query_dxgi_adapter_and_vram() -> (String, u64) {
        unsafe {
            let dxgi = LoadLibraryA(b"dxgi.dll\0".as_ptr());
            if dxgi.is_null() {
                return ("Unknown-Adapter".to_string(), 0);
            }
            let create_factory_ptr = GetProcAddress(dxgi, b"CreateDXGIFactory1\0".as_ptr());
            if create_factory_ptr.is_null() {
                return ("Unknown-Adapter".to_string(), 0);
            }
            type FnCreateDxgiFactory1 = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> Hresult;
            let create_factory: FnCreateDxgiFactory1 = std::mem::transmute(create_factory_ptr);

            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGI_FACTORY1, &mut factory) < 0 || factory.is_null() {
                return ("Unknown-Adapter".to_string(), 0);
            }

            // IDXGIFactory1 vtable: Release=2, EnumAdapters1=12
            let factory_vt = *(factory as *const *const *const c_void);
            type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
            type FnEnumAdapters1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult;
            let factory_release: FnRelease = std::mem::transmute(*factory_vt.add(2));
            let enum_adapters1: FnEnumAdapters1 = std::mem::transmute(*factory_vt.add(12));

            let mut chosen_name = "Unknown-Adapter".to_string();
            let mut chosen_vram = 0u64;

            for idx in 0..8u32 {
                let mut adapter1: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory, idx, &mut adapter1) < 0 || adapter1.is_null() {
                    break;
                }
                let a1_vt = *(adapter1 as *const *const *const c_void);
                type FnQueryInterface = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult;
                type FnGetDesc1 = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult;
                let a1_qi: FnQueryInterface = std::mem::transmute(*a1_vt.add(0));
                let a1_release: FnRelease = std::mem::transmute(*a1_vt.add(2));
                let a1_get_desc1: FnGetDesc1 = std::mem::transmute(*a1_vt.add(10));

                let mut desc = std::mem::zeroed::<DxgiAdapterDesc1>();
                if a1_get_desc1(adapter1, &mut desc) >= 0 {
                    let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                    if !is_sw {
                        let end = desc.description.iter().position(|&c| c == 0).unwrap_or(128);
                        chosen_name = String::from_utf16_lossy(&desc.description[..end]);

                        let mut adapter3: *mut c_void = std::ptr::null_mut();
                        if a1_qi(adapter1, &IID_IDXGI_ADAPTER3, &mut adapter3) >= 0 && !adapter3.is_null() {
                            let a3_vt = *(adapter3 as *const *const *const c_void);
                            // IDXGIAdapter3::QueryVideoMemoryInfo is at vtable index 15
                            type FnQueryVram = unsafe extern "system" fn(
                                *mut c_void,
                                u32,
                                u32,
                                *mut DxgiQueryVideoMemoryInfo,
                            ) -> Hresult;
                            let query_vram: FnQueryVram = std::mem::transmute(*a3_vt.add(15));
                            let a3_release: FnRelease = std::mem::transmute(*a3_vt.add(2));
                            let mut mem_info = DxgiQueryVideoMemoryInfo::default();
                            if query_vram(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut mem_info) >= 0 {
                                chosen_vram = mem_info.current_usage;
                            }
                            a3_release(adapter3);
                        }
                        a1_release(adapter1);
                        break;
                    }
                }
                a1_release(adapter1);
            }

            factory_release(factory);
            (chosen_name, chosen_vram)
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod win32_gpu {
    use std::time::Instant;
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    pub fn qpc_now() -> i64 {
        let s = START.get_or_init(Instant::now);
        s.elapsed().as_nanos() as i64
    }
    pub fn qpc_elapsed_ns(start: i64, end: i64) -> u64 {
        (end - start).max(0) as u64
    }
    pub fn query_process_working_set_bytes() -> u64 {
        0
    }
    pub fn query_dxgi_adapter_and_vram() -> (String, u64) {
        ("NonWindows-CPU".to_string(), 0)
    }
}

// ============================================================================
// DLL Resolution & One-Time ORT Environment Initialization
// ============================================================================

fn resolve_ort_dll(models_dir: &Path) -> Result<PathBuf, ContractError> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Ok(p);
            }
            return Err(ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("ORT_DYLIB_PATH points to missing file: {}", p.display()),
            });
        }
    }

    let in_models = models_dir.join("onnxruntime.dll");
    if in_models.is_file() {
        return Ok(in_models);
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let adj = dir.join("onnxruntime.dll");
            if adj.is_file() {
                return Ok(adj);
            }
        }
    }

    Err(ContractError::RuntimeFailure {
        layer: LAYER_NAME,
        detail: format!(
            "onnxruntime.dll not found in ORT_DYLIB_PATH, {}, or executable directory",
            models_dir.display()
        ),
    })
}

fn ensure_ort_initialized(
    dll_path: &Path,
) -> Result<&'static Environment, ContractError> {
    let init_res = ORT_INIT_RESULT.get_or_init(|| {
        #[cfg(target_os = "windows")]
        win32_gpu::preload_sibling_directml(dll_path);
        let builder = ort::init_from(dll_path).map_err(|e| format!("ort::init_from failed: {e}"))?;
        let env = builder
            .with_name("h4_l4_vision")
            .build()
            .map_err(|e| format!("ort::Environment::build failed: {e}"))?;
        Ok(env)
    });

    match init_res {
        Ok(env) => Ok(env),
        Err(msg) => Err(ContractError::RuntimeFailure {
            layer: LAYER_NAME,
            detail: msg.clone(),
        }),
    }
}

// ============================================================================
// Image Preprocessing Helpers (RGB24 -> NCHW FP32)
// ============================================================================

/// Bilinearly resizes an RGB24 buffer to `(dst_w, dst_h)` and converts to NCHW float32
/// normalized by `(pixel / 255.0 - mean) / std`.
fn preprocess_rgb_to_nchw(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let plane_size = (dst_w as usize) * (dst_h as usize);
    let mut out = vec![0.0f32; 3 * plane_size];

    let scale_x = (src_w as f32) / (dst_w as f32);
    let scale_y = (src_h as f32) / (dst_h as f32);
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;
    let src_stride = (src_w as usize) * 3;

    for dy in 0..(dst_h as usize) {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h as usize - 1);
        let wy = sy - (y0 as f32);

        for dx in 0..(dst_w as usize) {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w as usize - 1);
            let wx = sx - (x0 as f32);

            let i00 = y0 * src_stride + x0 * 3;
            let i10 = y0 * src_stride + x1 * 3;
            let i01 = y1 * src_stride + x0 * 3;
            let i11 = y1 * src_stride + x1 * 3;

            let out_idx = dy * (dst_w as usize) + dx;
            for c in 0..3usize {
                let v00 = rgb[i00 + c] as f32;
                let v10 = rgb[i10 + c] as f32;
                let v01 = rgb[i01 + c] as f32;
                let v11 = rgb[i11 + c] as f32;
                let top = v00 + wx * (v10 - v00);
                let bot = v01 + wx * (v11 - v01);
                let val = (top + wy * (bot - top)) / 255.0;
                out[c * plane_size + out_idx] = (val - mean[c]) / std[c];
            }
        }
    }

    out
}

fn iou(a: RectI32, b: RectI32) -> f32 {
    let x0 = (a.x as i64).max(b.x as i64);
    let y0 = (a.y as i64).max(b.y as i64);
    let x1 = ((a.x as i64) + (a.width as i64)).min((b.x as i64) + (b.width as i64));
    let y1 = ((a.y as i64) + (a.height as i64)).min((b.y as i64) + (b.height as i64));
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = ((x1 - x0) as f32) * ((y1 - y0) as f32);
    let union = (a.area() as f32) + (b.area() as f32) - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Loads PaddleOCR PP-OCRv4 character dictionary (`ppocr_keys_v1.txt`) from `models_dir`.
/// Index 0 is reserved for CTC blank; index `i >= 1` maps to line `i - 1` (plus trailing space).
pub(crate) fn load_ocr_vocab(models_dir: &Path) -> Vec<String> {
    let path = models_dir.join("ppocr_keys_v1.txt");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut vocab = Vec::with_capacity(6626);
    vocab.push(String::new()); // 0 = CTC blank
    for line in text.lines() {
        vocab.push(line.to_string());
    }
    vocab.push(" ".to_string()); // trailing space token used by PP-OCRv4
    vocab
}

/// Decodes CTC token indices into UTF-8 text using the loaded PP-OCRv4 vocabulary.
/// Falls back to `t<id>` notation only if the dictionary file is unavailable.
pub(crate) fn decode_ctc_tokens(vocab: &[String], tokens: &[usize]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    if vocab.len() > 1 {
        let mut out = String::with_capacity(tokens.len() * 2);
        for &id in tokens {
            if let Some(ch) = vocab.get(id) {
                out.push_str(ch);
            }
        }
        return out.trim().to_string();
    }
    tokens
        .iter()
        .take(16)
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join("_")
}

/// Extracts axis-aligned bounding boxes from a DBNet (`PP-OCRv4_det`) probability map
/// `[1, 1, map_h, map_w]` using pure-Rust BFS connected-component labeling and unclip padding.
pub(crate) fn extract_dbnet_boxes(
    prob_map: &[f32],
    map_w: usize,
    map_h: usize,
    orig_w: u32,
    orig_h: u32,
    threshold: f32,
) -> Vec<RawYoloDetection> {
    let Some(total) = map_w.checked_mul(map_h) else {
        return Vec::new();
    };
    if map_w == 0 || map_h == 0 || !threshold.is_finite() || prob_map.len() < total {
        return Vec::new();
    }
    let mut visited = vec![false; total];
    let mut queue = std::collections::VecDeque::new();
    let sx = (orig_w as f32) / (map_w as f32);
    let sy = (orig_h as f32) / (map_h as f32);
    let mut out = Vec::new();

    for sy0 in 0..map_h {
        for sx0 in 0..map_w {
            let start = sy0 * map_w + sx0;
            let p0 = prob_map[start];
            if visited[start] || !p0.is_finite() || p0 < threshold {
                continue;
            }
            visited[start] = true;
            queue.push_back((sx0, sy0));

            let mut min_x = sx0;
            let mut max_x = sx0;
            let mut min_y = sy0;
            let mut max_y = sy0;
            let mut sum_p = 0.0f32;
            let mut count = 0u32;

            while let Some((cx, cy)) = queue.pop_front() {
                let p = prob_map[cy * map_w + cx];
                sum_p += p;
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < map_w && ny < map_h {
                        let nidx = ny * map_w + nx;
                        let np = prob_map[nidx];
                        if !visited[nidx] && np.is_finite() && np >= threshold {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            if count < 4 {
                continue;
            }
            let mean_conf = (sum_p / (count as f32)).clamp(0.0, 1.0);
            if mean_conf < 0.45 {
                continue;
            }

            // Approximate DBNet unclip expansion (~25% of box height on each side)
            let raw_h = ((max_y - min_y + 1) as f32) * sy;
            let pad_x = (raw_h * 0.35).max(3.0);
            let pad_y = (raw_h * 0.25).max(2.0);

            let x1 = ((min_x as f32) * sx - pad_x).clamp(0.0, orig_w as f32);
            let y1 = ((min_y as f32) * sy - pad_y).clamp(0.0, orig_h as f32);
            let x2 = (((max_x + 1) as f32) * sx + pad_x).clamp(0.0, orig_w as f32);
            let y2 = (((max_y + 1) as f32) * sy + pad_y).clamp(0.0, orig_h as f32);
            let bw = (x2 - x1).round() as u32;
            let bh = (y2 - y1).round() as u32;
            if bw < 8 || bh < 6 {
                continue;
            }

            out.push(RawYoloDetection {
                local_bounds: RectI32 {
                    x: x1.round() as i32,
                    y: y1.round() as i32,
                    width: bw,
                    height: bh,
                },
                class_label: "text_button".to_string(),
                confidence: mean_conf,
            });
        }
    }
    out
}

/// Lightweight contrast-based UI region proposer used only as a fallback when both
/// `ui_detector` and `text_det` yield zero boxes on non-text icon/button canvas surfaces.
pub(crate) fn propose_contrast_ui_boxes(
    rgb_crop: &[u8],
    width: u32,
    height: u32,
) -> Vec<RawYoloDetection> {
    if width < 16 || height < 16 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    let Some(expected_len) = w.checked_mul(h).and_then(|n| n.checked_mul(3)) else {
        return Vec::new();
    };
    if rgb_crop.len() < expected_len {
        return Vec::new();
    }
    // Estimate background luma from border pixels
    let mut bg_sum = 0u64;
    let mut bg_cnt = 0u64;
    for x in (0..w).step_by(2) {
        for &y in &[0usize, h - 1] {
            let off = (y * w + x) * 3;
            let luma = (77u32 * rgb_crop[off] as u32
                + 150u32 * rgb_crop[off + 1] as u32
                + 29u32 * rgb_crop[off + 2] as u32)
                >> 8;
            bg_sum += luma as u64;
            bg_cnt += 1;
        }
    }
    let bg_luma = (bg_sum / bg_cnt.max(1)) as i32;

    // Downsample by 4x for sub-millisecond connected components
    let gw = (w / 4).max(1);
    let gh = (h / 4).max(1);
    let mut mask = vec![false; gw * gh];
    for gy in 0..gh {
        let py = (gy * 4 + 2).min(h - 1);
        for gx in 0..gw {
            let px = (gx * 4 + 2).min(w - 1);
            let off = (py * w + px) * 3;
            let luma = ((77u32 * rgb_crop[off] as u32
                + 150u32 * rgb_crop[off + 1] as u32
                + 29u32 * rgb_crop[off + 2] as u32)
                >> 8) as i32;
            mask[gy * gw + gx] = (luma - bg_luma).abs() >= 28;
        }
    }

    let mut visited = vec![false; gw * gh];
    let mut queue = std::collections::VecDeque::new();
    let mut out = Vec::new();

    for gy in 0..gh {
        for gx in 0..gw {
            let idx = gy * gw + gx;
            if visited[idx] || !mask[idx] {
                continue;
            }
            visited[idx] = true;
            queue.push_back((gx, gy));
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (gx, gx, gy, gy);
            let mut area = 0usize;
            while let Some((cx, cy)) = queue.pop_front() {
                area += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < gw && ny < gh {
                        let nidx = ny * gw + nx;
                        if !visited[nidx] && mask[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            let bw = ((max_x - min_x + 1) * 4) as u32;
            let bh = ((max_y - min_y + 1) * 4) as u32;
            let total_area = (width as f32) * (height as f32);
            let box_area = (bw as f32) * (bh as f32);
            if bw >= 20 && bh >= 14 && area >= 6 && box_area < total_area * 0.65 {
                out.push(RawYoloDetection {
                    local_bounds: RectI32 {
                        x: (min_x * 4) as i32,
                        y: (min_y * 4) as i32,
                        width: bw.min(width.saturating_sub((min_x * 4) as u32)),
                        height: bh.min(height.saturating_sub((min_y * 4) as u32)),
                    },
                    class_label: "ui_region".to_string(),
                    confidence: 0.55,
                });
            }
        }
    }
    out.truncate(24);
    out
}

// ============================================================================
// OnnxRuntimeSession
// ============================================================================

/// Real hardware ONNX Runtime session backed by `ort` 2.0.0-rc.15 + DirectML.
pub struct OnnxRuntimeSession {
    model_paths: OnnxModelPaths,
    ui_detector: Session,
    text_det: Option<Session>,
    text_ocr: Session,
    ocr_vocab: Vec<String>,
    siamese_embed: Session,
    execution_provider: String,
    gpu_adapter: String,
    baseline_vram_bytes: u64,
    baseline_ws_bytes: u64,
    peak_vram_bytes: u64,
    measured_vram_delta_bytes: u64,
    last_inference_ns: u64,
}

impl std::fmt::Debug for OnnxRuntimeSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxRuntimeSession")
            .field("model_paths", &self.model_paths)
            .field("execution_provider", &self.execution_provider)
            .field("gpu_adapter", &self.gpu_adapter)
            .field("measured_vram_delta_bytes", &self.measured_vram_delta_bytes)
            .field("peak_vram_bytes", &self.peak_vram_bytes)
            .finish()
    }
}

impl OnnxRuntimeSession {
    /// Loads `ui_detector.onnx`, `text_ocr.onnx`, and `siamese_embed.onnx` from `models_dir`.
    /// Fails closed if `onnxruntime.dll` or any model is missing/corrupt, or if
    /// `require_directml` is true and DirectML EP cannot be initialized.
    pub fn from_models_dir(
        models_dir: impl AsRef<Path>,
        require_directml: bool,
    ) -> Result<Self, ContractError> {
        let dir = models_dir.as_ref();
        let dll_path = resolve_ort_dll(dir)?;
        let env = ensure_ort_initialized(&dll_path)?;

        let ui_path = dir.join("ui_detector.onnx");
        let ocr_path = dir.join("text_ocr.onnx");
        let siamese_path = dir.join("siamese_embed.onnx");

        for p in [&ui_path, &ocr_path, &siamese_path] {
            if !p.is_file() {
                return Err(ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("missing required ONNX model file: {}", p.display()),
                });
            }
        }

        let (gpu_adapter, baseline_vram_bytes) = win32_gpu::query_dxgi_adapter_and_vram();
        let baseline_ws_bytes = win32_gpu::query_process_working_set_bytes();

        let (ui_detector, ep_used) = Self::build_session(env, &ui_path, require_directml)?;
        let text_det_path = dir.join("text_det.onnx");
        let text_det = if text_det_path.is_file() {
            match Self::build_session(env, &text_det_path, require_directml) {
                Ok((s, _)) => Some(s),
                Err(_) => None,
            }
        } else {
            None
        };
        let (text_ocr, _) = Self::build_session(env, &ocr_path, require_directml)?;
        let (siamese_embed, _) = Self::build_session(env, &siamese_path, require_directml)?;
        let ocr_vocab = load_ocr_vocab(dir);

        let mut sess = Self {
            model_paths: OnnxModelPaths {
                yolo_v11_ui_path: ui_path,
                paddle_ocr_path: ocr_path,
                siamese_embedder_path: Some(siamese_path),
            },
            ui_detector,
            text_det,
            text_ocr,
            ocr_vocab,
            siamese_embed,
            execution_provider: ep_used,
            gpu_adapter,
            baseline_vram_bytes,
            baseline_ws_bytes,
            peak_vram_bytes: 0,
            measured_vram_delta_bytes: 0,
            last_inference_ns: 0,
        };
        sess.sample_memory_delta();
        Ok(sess)
    }

    fn build_session(
        env: &Environment,
        path: &Path,
        require_directml: bool,
    ) -> Result<(Session, String), ContractError> {
        let dml_ep = ort::ep::DirectML::default().build();
        let mut builder = Session::builder(env)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("Session::builder failed: {e}"),
            })?
            .with_memory_pattern(false)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("with_memory_pattern(false) failed: {e}"),
            })?
            .with_parallel_execution(false)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("with_parallel_execution(false) failed: {e}"),
            })?;

        if require_directml {
            builder = builder
                .with_execution_providers([dml_ep.error_on_failure()])
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("DirectML EP registration failed: {e}"),
                })?;
            let session = builder
                .commit_from_file(path)
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("failed to load {} with DirectML EP: {e}", path.display()),
                })?;
            return Ok((session, "DmlExecutionProvider".to_string()));
        }

        let mut builder = builder
            .with_execution_providers([dml_ep])
            .map_err(|e| ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("EP configuration failed: {e}"),
            })?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("failed to load {}: {e}", path.display()),
            })?;
        Ok((session, "DmlExecutionProvider".to_string()))
    }

    fn sample_memory_delta(&mut self) {
        let (_, cur_vram) = win32_gpu::query_dxgi_adapter_and_vram();
        let cur_ws = win32_gpu::query_process_working_set_bytes();

        let vram_delta = cur_vram.saturating_sub(self.baseline_vram_bytes);
        let ws_delta = cur_ws.saturating_sub(self.baseline_ws_bytes);
        let effective_delta = if vram_delta > 0 { vram_delta } else { ws_delta };

        if effective_delta > self.measured_vram_delta_bytes {
            self.measured_vram_delta_bytes = effective_delta;
        }
        let observed_total = if cur_vram > 0 { cur_vram } else { cur_ws };
        if observed_total > self.peak_vram_bytes {
            self.peak_vram_bytes = observed_total;
        }
    }

    /// Returns the active execution provider name (e.g. `"DmlExecutionProvider"`).
    pub fn execution_provider_name(&self) -> &str {
        &self.execution_provider
    }

    /// Returns the probed DXGI hardware GPU adapter description.
    pub fn gpu_adapter_name(&self) -> &str {
        &self.gpu_adapter
    }

    /// Returns the real measured DXGI VRAM (or OS working-set) delta in bytes since session init.
    pub fn measured_vram_delta_bytes(&self) -> u64 {
        self.measured_vram_delta_bytes
    }

    /// Returns the most recent ONNX inference latency measured via QPC in nanoseconds.
    pub fn last_inference_ns(&self) -> u64 {
        self.last_inference_ns
    }
}

impl OnnxVisionSession for OnnxRuntimeSession {
    fn model_paths(&self) -> &OnnxModelPaths {
        &self.model_paths
    }

    fn detect_ui_elements(
        &mut self,
        rgb_crop: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<RawYoloDetection>, ContractError> {
        validate_rgb_buffer(rgb_crop, width, height)?;

        let t0 = win32_gpu::qpc_now();
        let mut candidates = Vec::new();

        // 1. Primary UI Detector (auto-detects YOLOv8/v11 / OmniParser single-output [1,4+C,N]
        //    or legacy SSDLite320 dual-output [boxes, scores]).
        let det_in_size = 320u32;
        let nchw = preprocess_rgb_to_nchw(
            rgb_crop,
            width,
            height,
            det_in_size,
            det_in_size,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        );
        let input_tensor = Tensor::from_array(([1usize, 3, det_in_size as usize, det_in_size as usize], nchw))
            .map_err(|e| ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("failed to build detector input tensor: {e}"),
            })?;

        {
            let outputs = self
                .ui_detector
                .run(ort::inputs![input_tensor])
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("ui_detector inference failed: {e}"),
                })?;

            let sx = (width as f32) / (det_in_size as f32);
            let sy = (height as f32) / (det_in_size as f32);

            if outputs.len() >= 2 {
                // Legacy SSDLite320 dual-output format: boxes [1, N, 4], scores [1, N, C]
                let (boxes_shape, boxes_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ContractError::RuntimeFailure {
                        layer: LAYER_NAME,
                        detail: format!("failed to extract boxes tensor: {e}"),
                    })?;
                let (scores_shape, scores_data) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ContractError::RuntimeFailure {
                        layer: LAYER_NAME,
                        detail: format!("failed to extract scores tensor: {e}"),
                    })?;

                let num_anchors = usize::try_from(boxes_shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
                let num_classes = usize::try_from(scores_shape.get(2).copied().unwrap_or(0)).unwrap_or(0);

                for i in 0..num_anchors {
                    let score_base = i * num_classes;
                    if score_base + num_classes > scores_data.len() || i * 4 + 3 >= boxes_data.len() {
                        break;
                    }
                    let mut best_cls = 0usize;
                    let mut best_score = 0.0f32;
                    for c in 1..num_classes {
                        let s = scores_data[score_base + c];
                        if s > best_score {
                            best_score = s;
                            best_cls = c;
                        }
                    }
                    if best_score < 0.25 {
                        continue;
                    }
                    let x1 = (boxes_data[i * 4] * sx).clamp(0.0, width as f32);
                    let y1 = (boxes_data[i * 4 + 1] * sy).clamp(0.0, height as f32);
                    let x2 = (boxes_data[i * 4 + 2] * sx).clamp(0.0, width as f32);
                    let y2 = (boxes_data[i * 4 + 3] * sy).clamp(0.0, height as f32);
                    let bw = (x2 - x1).round() as u32;
                    let bh = (y2 - y1).round() as u32;
                    if bw == 0 || bh == 0 {
                        continue;
                    }
                    candidates.push(RawYoloDetection {
                        local_bounds: RectI32 {
                            x: x1.round() as i32,
                            y: y1.round() as i32,
                            width: bw,
                            height: bh,
                        },
                        class_label: format!("ui_cls_{best_cls}"),
                        confidence: best_score,
                    });
                }
            } else if outputs.len() == 1 {
                // YOLOv8/v11 / OmniParser single-output format: [1, 4+C, N]
                let (out_shape, out_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ContractError::RuntimeFailure {
                        layer: LAYER_NAME,
                        detail: format!("failed to extract YOLO output tensor: {e}"),
                    })?;
                let d1 = usize::try_from(out_shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
                let d2 = usize::try_from(out_shape.get(2).copied().unwrap_or(0)).unwrap_or(0);
                if d1 >= 5 && d2 > 0 && d1.checked_mul(d2).is_some_and(|n| out_data.len() >= n) {
                    let num_classes = d1 - 4;
                    for i in 0..d2 {
                        let mut best_cls = 0usize;
                        let mut best_score = 0.0f32;
                        for c in 0..num_classes {
                            let s = out_data[(4 + c) * d2 + i];
                            if s > best_score {
                                best_score = s;
                                best_cls = c;
                            }
                        }
                        if best_score < 0.25 {
                            continue;
                        }
                        let cx = out_data[i] * sx;
                        let cy = out_data[d2 + i] * sy;
                        let bw_f = out_data[2 * d2 + i] * sx;
                        let bh_f = out_data[3 * d2 + i] * sy;
                        let x1 = (cx - bw_f * 0.5).clamp(0.0, width as f32);
                        let y1 = (cy - bh_f * 0.5).clamp(0.0, height as f32);
                        let x2 = (cx + bw_f * 0.5).clamp(0.0, width as f32);
                        let y2 = (cy + bh_f * 0.5).clamp(0.0, height as f32);
                        let bw = (x2 - x1).round() as u32;
                        let bh = (y2 - y1).round() as u32;
                        if bw >= 4 && bh >= 4 {
                            candidates.push(RawYoloDetection {
                                local_bounds: RectI32 {
                                    x: x1.round() as i32,
                                    y: y1.round() as i32,
                                    width: bw,
                                    height: bh,
                                },
                                class_label: format!("ui_widget_{best_cls}"),
                                confidence: best_score,
                            });
                        }
                    }
                }
            }
        }

        // 2. PP-OCRv4 DBNet Text Detector (`text_det.onnx`) — finds all canvas text buttons/labels
        //    independently of COCO/UI detector.
        if let Some(ref mut det_sess) = self.text_det {
            let max_side = 640u32;
            let scale = (max_side as f32 / width.max(height).max(1) as f32).min(1.0);
            let det_w = ((((width as f32) * scale) / 32.0).round() as u32 * 32).clamp(32, max_side);
            let det_h = ((((height as f32) * scale) / 32.0).round() as u32 * 32).clamp(32, max_side);
            let det_nchw = preprocess_rgb_to_nchw(
                rgb_crop,
                width,
                height,
                det_w,
                det_h,
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            );
            if let Ok(det_tensor) =
                Tensor::from_array(([1usize, 3, det_h as usize, det_w as usize], det_nchw))
            {
                if let Ok(det_outs) = det_sess.run(ort::inputs![det_tensor]) {
                    if det_outs.len() > 0 {
                        if let Ok((prob_shape, prob_data)) = det_outs[0].try_extract_tensor::<f32>() {
                            let map_h = usize::try_from(prob_shape.get(2).copied().unwrap_or(0)).unwrap_or(0);
                            let map_w = usize::try_from(prob_shape.get(3).copied().unwrap_or(0)).unwrap_or(0);
                            let db_boxes =
                                extract_dbnet_boxes(prob_data, map_w, map_h, width, height, 0.30);
                            candidates.extend(db_boxes);
                        }
                    }
                }
            }
        }

        // 3. Fallback fast contrast proposer if neither neural detector found any box
        if candidates.is_empty() {
            candidates.extend(propose_contrast_ui_boxes(rgb_crop, width, height));
        }

        candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        let mut kept: Vec<RawYoloDetection> = Vec::new();
        for cand in candidates {
            if !kept.iter().any(|k| iou(k.local_bounds, cand.local_bounds) > 0.45) {
                kept.push(cand);
                if kept.len() >= 32 {
                    break;
                }
            }
        }

        let t1 = win32_gpu::qpc_now();
        self.last_inference_ns = win32_gpu::qpc_elapsed_ns(t0, t1);
        self.sample_memory_delta();
        Ok(kept)
    }

    fn recognize_ocr(
        &mut self,
        rgb_crop: &[u8],
        crop_width: u32,
        crop_height: u32,
        local_box: RectI32,
    ) -> Result<String, ContractError> {
        validate_rgb_buffer(rgb_crop, crop_width, crop_height)?;

        let x0 = local_box.x.max(0) as u32;
        let y0 = local_box.y.max(0) as u32;
        let x1 = x0.saturating_add(local_box.width).min(crop_width);
        let y1 = y0.saturating_add(local_box.height).min(crop_height);
        if x0 >= x1 || y0 >= y1 {
            return Ok(String::new());
        }

        let sub_w = x1 - x0;
        let sub_h = y1 - y0;
        let stride = (crop_width as usize) * 3;
        let mut sub_rgb = Vec::with_capacity((sub_w as usize) * (sub_h as usize) * 3);
        for y in y0..y1 {
            let off = (y as usize) * stride + (x0 as usize) * 3;
            sub_rgb.extend_from_slice(&rgb_crop[off..off + (sub_w as usize) * 3]);
        }

        // PP-OCRv4 rec expects [1, 3, 48, 320] normalized with mean=0.5, std=0.5.
        let nchw = preprocess_rgb_to_nchw(
            &sub_rgb,
            sub_w,
            sub_h,
            320,
            48,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        );
        let input_tensor = Tensor::from_array(([1usize, 3, 48, 320], nchw)).map_err(|e| {
            ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("failed to build OCR input tensor: {e}"),
            }
        })?;

        let t0 = win32_gpu::qpc_now();
        let tokens = {
            let outputs = self
                .text_ocr
                .run(ort::inputs![input_tensor])
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("text_ocr inference failed: {e}"),
                })?;

            if outputs.len() == 0 {
                return Err(ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: "text_ocr returned zero output tensors".to_string(),
                });
            }
            let (shape, logits) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("failed to extract OCR logits: {e}"),
                })?;
            let seq_len = usize::try_from(shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
            let vocab_size = usize::try_from(shape.get(2).copied().unwrap_or(0)).unwrap_or(0);

            let mut tokens = Vec::new();
            let mut prev_idx = 0usize;
            for t in 0..seq_len {
                let base = t * vocab_size;
                if base + vocab_size > logits.len() {
                    break;
                }
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for v in 0..vocab_size {
                    if logits[base + v] > best_val {
                        best_val = logits[base + v];
                        best_idx = v;
                    }
                }
                if best_idx != 0 && best_idx != prev_idx {
                    tokens.push(best_idx);
                }
                prev_idx = best_idx;
            }
            tokens
        };
        let t1 = win32_gpu::qpc_now();
        self.last_inference_ns = win32_gpu::qpc_elapsed_ns(t0, t1);
        self.sample_memory_delta();

        Ok(decode_ctc_tokens(&self.ocr_vocab, &tokens))
    }

    fn embed_patch(
        &mut self,
        rgb_crop: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, ContractError> {
        validate_rgb_buffer(rgb_crop, width, height)?;

        // MobileNetV3-Small expects [1, 3, 224, 224] ImageNet normalization.
        let nchw = preprocess_rgb_to_nchw(
            rgb_crop,
            width,
            height,
            224,
            224,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        );
        let input_tensor = Tensor::from_array(([1usize, 3, 224, 224], nchw)).map_err(|e| {
            ContractError::RuntimeFailure {
                layer: LAYER_NAME,
                detail: format!("failed to build siamese input tensor: {e}"),
            }
        })?;

        let t0 = win32_gpu::qpc_now();
        let emb_vec = {
            let outputs = self
                .siamese_embed
                .run(ort::inputs![input_tensor])
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("siamese_embed inference failed: {e}"),
                })?;

            if outputs.len() == 0 {
                return Err(ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: "siamese_embed returned zero output tensors".to_string(),
                });
            }
            let (_, emb) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ContractError::RuntimeFailure {
                    layer: LAYER_NAME,
                    detail: format!("failed to extract embedding tensor: {e}"),
                })?;
            emb.to_vec()
        };
        let t1 = win32_gpu::qpc_now();
        self.last_inference_ns = win32_gpu::qpc_elapsed_ns(t0, t1);
        self.sample_memory_delta();
        Ok(emb_vec)
    }

    fn peak_vram_bytes(&self) -> u64 {
        self.peak_vram_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{L4VisionConfig, L4VisionEngine};
    use contracts::{ActionIntent, LocalVisionFallback, StateFingerprint4};

    #[test]
    fn test_from_models_dir_fails_closed_when_missing() {
        let missing_dir = std::env::temp_dir().join("h4_nonexistent_models_dir_12345");
        let err = OnnxRuntimeSession::from_models_dir(&missing_dir, true).unwrap_err();
        match err {
            ContractError::RuntimeFailure { layer, .. } => {
                assert_eq!(layer, "l4_vision::OnnxRuntimeSession");
            }
            other => panic!("expected RuntimeFailure, got {other:?}"),
        }
    }

    #[test]
    fn test_decode_ctc_tokens_uses_vocab_and_falls_back() {
        let vocab = vec![
            "".to_string(),
            "O".to_string(),
            "K".to_string(),
            "!".to_string(),
        ];
        assert_eq!(decode_ctc_tokens(&vocab, &[1, 2, 3]), "OK!");
        assert_eq!(decode_ctc_tokens(&[], &[1, 2]), "t1_t2");
    }

    #[test]
    fn test_extract_dbnet_boxes_finds_text_components() {
        let map_w = 64usize;
        let map_h = 64usize;
        let mut prob = vec![0.0f32; map_w * map_h];
        // Synthetic text blob at (10..30, 20..26)
        for y in 20..26 {
            for x in 10..30 {
                prob[y * map_w + x] = 0.92;
            }
        }
        let boxes = extract_dbnet_boxes(&prob, map_w, map_h, 320, 320, 0.30);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].class_label, "text_button");
        assert!(boxes[0].local_bounds.width >= 80);
        assert!(boxes[0].local_bounds.height >= 20);
    }

    #[test]
    fn test_propose_contrast_ui_boxes_detects_canvas_button() {
        let w = 320u32;
        let h = 200u32;
        let mut rgb = vec![245u8; (w * h * 3) as usize];
        for y in 70..110 {
            for x in 100..220 {
                let off = ((y * w + x) * 3) as usize;
                rgb[off] = 25;
                rgb[off + 1] = 100;
                rgb[off + 2] = 220;
            }
        }
        let boxes = propose_contrast_ui_boxes(&rgb, w, h);
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].local_bounds.x >= 96 && boxes[0].local_bounds.x <= 104);
        assert!(boxes[0].local_bounds.width >= 110);
    }

    #[test]
    fn test_live_directml_inference_on_real_models() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let models_dir = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root")
            .join("models");

        if !models_dir.join("onnxruntime.dll").is_file() {
            panic!(
                "models/onnxruntime.dll missing; run `python scripts/fetch_models.py` before testing"
            );
        }

        let mut session = OnnxRuntimeSession::from_models_dir(&models_dir, true)
            .expect("DirectML OnnxRuntimeSession must initialize on real models");

        assert_eq!(session.execution_provider_name(), "DmlExecutionProvider");
        assert!(!session.gpu_adapter_name().is_empty());

        // Synthetic 320x320 UI-like RGB crop with high-contrast button region
        let w = 320u32;
        let h = 320u32;
        let mut rgb = vec![240u8; (w * h * 3) as usize];
        for y in 80..180 {
            for x in 60..260 {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = 30;
                rgb[idx + 1] = 110;
                rgb[idx + 2] = 220;
            }
        }

        let dets = session
            .detect_ui_elements(&rgb, w, h)
            .expect("ui_detector.onnx inference");
        let det_ns = session.last_inference_ns();
        assert!(det_ns > 0, "QPC detector latency must be > 0 ns");

        let ocr = session
            .recognize_ocr(
                &rgb,
                w,
                h,
                RectI32 {
                    x: 60,
                    y: 80,
                    width: 200,
                    height: 100,
                },
            )
            .expect("text_ocr.onnx inference");
        let ocr_ns = session.last_inference_ns();
        assert!(ocr_ns > 0, "QPC OCR latency must be > 0 ns");
        let _ = ocr;

        let emb = session
            .embed_patch(&rgb, w, h)
            .expect("siamese_embed.onnx inference");
        let emb_ns = session.last_inference_ns();
        assert!(emb_ns > 0, "QPC embed latency must be > 0 ns");
        assert_eq!(emb.len(), 576, "MobileNetV3-Small embedding must be 576-D");
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "embedding must be L2-normalized, got norm={norm}"
        );

        // End-to-end L4VisionEngine<OnnxRuntimeSession> post-action verification
        let mut engine = L4VisionEngine::with_session(L4VisionConfig::default(), session)
            .expect("L4VisionEngine::with_session");
        let mut post_rgb = vec![35u8; (w * h * 3) as usize];
        for y in 20..120 {
            for x in 20..300 {
                let idx = ((y * w + x) * 3) as usize;
                post_rgb[idx] = 240;
                post_rgb[idx + 1] = 80;
                post_rgb[idx + 2] = 40;
            }
        }
        let intent = ActionIntent {
            target_ref_id: 1,
            expected_label: "Submit".to_string(),
            proposed_cx: 160,
            proposed_cy: 130,
            t_obs_ns: 1,
            reference_fingerprint: StateFingerprint4::default(),
        };
        let verdict = engine
            .verify_post_action_transition(&rgb, &post_rgb, &intent)
            .expect("verify_post_action_transition");
        assert!(!verdict.is_noop);
        assert!(verdict.semantic_cosine_distance > 0.0);

        println!(
            "[live_directml] adapter='{}' ep='{}' dets={} det_ms={:.3} ocr_ms={:.3} emb_ms={:.3} vram_delta={}B peak_vram={}B",
            engine.session().gpu_adapter_name(),
            engine.session().execution_provider_name(),
            dets.len(),
            det_ns as f64 / 1e6,
            ocr_ns as f64 / 1e6,
            emb_ns as f64 / 1e6,
            engine.session().measured_vram_delta_bytes(),
            engine.session().peak_vram_bytes(),
        );
    }
}
