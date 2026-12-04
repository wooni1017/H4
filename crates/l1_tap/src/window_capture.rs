//! Window-Scoped DWM Capture (`PrintWindow` with `PW_RENDERFULLCONTENT | PW_CLIENTONLY`)
//! and Asynchronous Push Capture Daemon (`AsyncPushCaptureDaemon`).
//!
//! Eliminates full-display DXGI background churn, multi-monitor/isolated-desktop blind spots,
//! and synchronous `1x1 nudge` / `sleep(60ms)` stalls with zero external crate dependencies.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use contracts::{ContractError, RectI32};

/// Tile size (pixels) used to compute window-scoped dirty rectangles in a single pass.
pub const DIRTY_TILE_PX: u32 = 64;

/// Immutable snapshot pushed by [`AsyncPushCaptureDaemon`] or produced by [`WindowScopedCaptureTap`].
#[derive(Debug, Clone)]
pub struct CapturedFrameSnapshot {
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub luma: Vec<u8>,
    pub dirty_rects: Vec<RectI32>,
    pub capture_ns: u64,
    pub has_pixel_change: bool,
}

/// Computes 64x64 tile dirty rectangles between `prev_luma` and `curr_luma` in a single scan.
pub fn compute_tile_dirty_rects(
    prev_luma: &[u8],
    curr_luma: &[u8],
    width: u32,
    height: u32,
    noise_delta: u8,
) -> Vec<RectI32> {
    let expected = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || curr_luma.len() < expected {
        return Vec::new();
    }
    if prev_luma.len() != curr_luma.len() {
        return vec![RectI32 {
            x: 0,
            y: 0,
            width,
            height,
        }];
    }

    let w = width as usize;
    let h = height as usize;
    let tile = DIRTY_TILE_PX as usize;
    let mut rects = Vec::new();

    let mut ty = 0usize;
    while ty < h {
        let y_end = (ty + tile).min(h);
        let mut tx = 0usize;
        while tx < w {
            let x_end = (tx + tile).min(w);
            let mut dirty = false;
            'tile_scan: for y in ty..y_end {
                let row = y * w;
                for x in tx..x_end {
                    let idx = row + x;
                    if prev_luma[idx].abs_diff(curr_luma[idx]) > noise_delta {
                        dirty = true;
                        break 'tile_scan;
                    }
                }
            }
            if dirty {
                rects.push(RectI32 {
                    x: tx as i32,
                    y: ty as i32,
                    width: (x_end - tx) as u32,
                    height: (y_end - ty) as u32,
                });
            }
            tx += tile;
        }
        ty += tile;
    }
    rects
}

#[cfg(target_os = "windows")]
mod win32_wcap {
    use super::*;
    use std::ffi::c_void;

    pub type Hwnd = isize;
    type Hdc = isize;
    type Hbitmap = isize;
    type Hgdiobj = isize;
    type Bool = i32;

    const PW_CLIENTONLY: u32 = 0x0000_0001;
    const PW_RENDERFULLCONTENT: u32 = 0x0000_0002;
    const BI_RGB: u32 = 0;
    const DIB_RGB_COLORS: u32 = 0;

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumWindows(
            lp_enum_func: unsafe extern "system" fn(Hwnd, isize) -> Bool,
            l_param: isize,
        ) -> Bool;
        fn IsWindow(hwnd: Hwnd) -> Bool;
        fn IsWindowVisible(hwnd: Hwnd) -> Bool;
        fn GetWindowTextW(hwnd: Hwnd, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetClientRect(hwnd: Hwnd, lp_rect: *mut Rect) -> Bool;
        fn GetDC(hwnd: Hwnd) -> Hdc;
        fn ReleaseDC(hwnd: Hwnd, hdc: Hdc) -> i32;
        fn PrintWindow(hwnd: Hwnd, hdc_blt: Hdc, n_flags: u32) -> Bool;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
        fn DeleteDC(hdc: Hdc) -> Bool;
        fn CreateDIBSection(
            hdc: Hdc,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: isize,
            offset: u32,
        ) -> Hbitmap;
        fn SelectObject(hdc: Hdc, h: Hgdiobj) -> Hgdiobj;
        fn DeleteObject(ho: Hgdiobj) -> Bool;
    }

    struct EnumSearch {
        needle_lower: String,
        matched_hwnd: Hwnd,
    }

    unsafe extern "system" fn enum_windows_cb(hwnd: Hwnd, l_param: isize) -> Bool {
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let search = &mut *(l_param as *mut EnumSearch);
        let mut buf = [0u16; 512];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if len > 0 {
            let title = String::from_utf16_lossy(&buf[..len as usize]).to_ascii_lowercase();
            if title.contains(&search.needle_lower) {
                let mut rc = Rect::default();
                if GetClientRect(hwnd, &mut rc) != 0
                    && rc.right.saturating_sub(rc.left) > 64
                    && rc.bottom.saturating_sub(rc.top) > 64
                {
                    search.matched_hwnd = hwnd;
                    return 0; // stop enumeration
                }
            }
        }
        1
    }

    pub fn find_window_by_title(title_substr: &str) -> Option<Hwnd> {
        let needle = title_substr.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return None;
        }
        let mut state = EnumSearch {
            needle_lower: needle,
            matched_hwnd: 0,
        };
        unsafe {
            EnumWindows(enum_windows_cb, (&mut state as *mut EnumSearch) as isize);
        }
        if state.matched_hwnd != 0 {
            Some(state.matched_hwnd)
        } else {
            None
        }
    }

    pub fn is_valid_window(hwnd: Hwnd) -> bool {
        hwnd != 0 && unsafe { IsWindow(hwnd) != 0 }
    }

    /// Captures the target window's DWM-composited client area into RGB24 + Luma buffers.
    pub fn capture_hwnd_client_rgb_luma(hwnd: Hwnd) -> Result<(u32, u32, Vec<u8>, Vec<u8>), ContractError> {
        if !is_valid_window(hwnd) {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: format!("invalid HWND {hwnd}"),
            });
        }
        let mut rc = Rect::default();
        if unsafe { GetClientRect(hwnd, &mut rc) } == 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "GetClientRect failed".to_string(),
            });
        }
        let w = rc.right.saturating_sub(rc.left).max(0) as u32;
        let h = rc.bottom.saturating_sub(rc.top).max(0) as u32;
        if w == 0 || h == 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: format!("window client area is zero ({w}x{h})"),
            });
        }

        let screen_dc = unsafe { GetDC(0) };
        if screen_dc == 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "GetDC(0) failed".to_string(),
            });
        }
        let mem_dc = unsafe { CreateCompatibleDC(screen_dc) };
        if mem_dc == 0 {
            unsafe { ReleaseDC(0, screen_dc) };
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "CreateCompatibleDC failed".to_string(),
            });
        }

        let bmi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: w as i32,
                bi_height: -(h as i32), // top-down DIB
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: BI_RGB,
                bi_size_image: 0,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };

        let mut bits_ptr: *mut c_void = std::ptr::null_mut();
        let hbm = unsafe { CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits_ptr, 0, 0) };
        if hbm == 0 || bits_ptr.is_null() {
            unsafe {
                DeleteDC(mem_dc);
                ReleaseDC(0, screen_dc);
            }
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "CreateDIBSection failed".to_string(),
            });
        }

        let old_obj = unsafe { SelectObject(mem_dc, hbm) };
        let ok = unsafe {
            let r1 = PrintWindow(hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT);
            if r1 != 0 {
                true
            } else {
                PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT) != 0
            }
        };

        let px_count = (w as usize) * (h as usize);
        let mut rgb = Vec::with_capacity(px_count * 3);
        let mut luma = Vec::with_capacity(px_count);

        if ok {
            let bgra = unsafe { std::slice::from_raw_parts(bits_ptr as *const u8, px_count * 4) };
            for px in bgra.chunks_exact(4) {
                let b = px[0];
                let g = px[1];
                let r = px[2];
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
                let y = ((77u32 * (r as u32) + 150u32 * (g as u32) + 29u32 * (b as u32)) >> 8) as u8;
                luma.push(y);
            }
        }

        unsafe {
            SelectObject(mem_dc, old_obj);
            DeleteObject(hbm);
            DeleteDC(mem_dc);
            ReleaseDC(0, screen_dc);
        }

        if !ok {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "PrintWindow(PW_RENDERFULLCONTENT) returned 0".to_string(),
            });
        }
        Ok((w, h, rgb, luma))
    }
}

/// Window-scoped compositor capture source (Windows HWND `PW_RENDERFULLCONTENT`).
pub struct WindowScopedCaptureTap {
    hwnd: isize,
    title_hint: String,
    prev_luma: Vec<u8>,
    seq: u64,
}

impl WindowScopedCaptureTap {
    /// Attaches to an explicit Win32 `HWND`.
    pub fn from_hwnd(hwnd: isize, title_hint: impl Into<String>) -> Result<Self, ContractError> {
        #[cfg(target_os = "windows")]
        {
            if !win32_wcap::is_valid_window(hwnd) {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::window_capture",
                    detail: format!("HWND {hwnd} is not a valid window"),
                });
            }
            Ok(Self {
                hwnd,
                title_hint: title_hint.into(),
                prev_luma: Vec::new(),
                seq: 0,
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (hwnd, title_hint);
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "WindowScopedCaptureTap is only supported on Windows".to_string(),
            })
        }
    }

    /// Finds the first visible window whose title contains `title_substr` (case-insensitive).
    pub fn try_find_by_title(title_substr: &str) -> Result<Self, ContractError> {
        #[cfg(target_os = "windows")]
        {
            let hwnd = win32_wcap::find_window_by_title(title_substr).ok_or_else(|| {
                ContractError::RuntimeFailure {
                    layer: "l1_tap::window_capture",
                    detail: format!("no visible window matching title '{title_substr}'"),
                }
            })?;
            Self::from_hwnd(hwnd, title_substr)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = title_substr;
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "WindowScopedCaptureTap is only supported on Windows".to_string(),
            })
        }
    }

    pub fn hwnd(&self) -> isize {
        self.hwnd
    }

    pub fn title_hint(&self) -> &str {
        &self.title_hint
    }

    /// Captures one window-scoped frame and computes 64x64 tile dirty rectangles.
    pub fn capture_frame(&mut self) -> Result<CapturedFrameSnapshot, ContractError> {
        #[cfg(target_os = "windows")]
        {
            let t0 = Instant::now();
            let (width, height, rgb, luma) = win32_wcap::capture_hwnd_client_rgb_luma(self.hwnd)?;
            let dirty_rects = compute_tile_dirty_rects(&self.prev_luma, &luma, width, height, 8);
            let has_pixel_change = !dirty_rects.is_empty();
            self.prev_luma = luma.clone();
            self.seq += 1;
            let capture_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            Ok(CapturedFrameSnapshot {
                seq: self.seq,
                width,
                height,
                rgb,
                luma,
                dirty_rects,
                capture_ns,
                has_pixel_change,
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::window_capture",
                detail: "WindowScopedCaptureTap is only supported on Windows".to_string(),
            })
        }
    }
}

struct SharedFrameSlot {
    latest: Option<CapturedFrameSnapshot>,
    seq: u64,
}

/// Asynchronous background Push capture daemon that streams window-scoped frames at ~60Hz
/// into a shared latest-frame slot so `h4_observe` and `L3` read in < 0.3ms with zero stalls.
pub struct AsyncPushCaptureDaemon {
    slot: Arc<(Mutex<SharedFrameSlot>, Condvar)>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    hwnd: isize,
}

impl AsyncPushCaptureDaemon {
    /// Starts a background capture loop for `tap` at the given `cadence` (e.g., 16ms for 60Hz).
    pub fn start(mut tap: WindowScopedCaptureTap, cadence: Duration) -> Self {
        let hwnd = tap.hwnd();
        let slot = Arc::new((
            Mutex::new(SharedFrameSlot {
                latest: None,
                seq: 0,
            }),
            Condvar::new(),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let slot_bg = Arc::clone(&slot);
        let stop_bg = Arc::clone(&stop);

        // Prime one initial frame synchronously so first reader never sees None
        if let Ok(first) = tap.capture_frame() {
            if let Ok(mut guard) = slot.0.lock() {
                guard.seq = first.seq;
                guard.latest = Some(first);
            }
        }

        let handle = thread::Builder::new()
            .name("h4-l1-push-daemon".to_string())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    let tick = Instant::now();
                    if let Ok(snap) = tap.capture_frame() {
                        if let Ok(mut guard) = slot_bg.0.lock() {
                            guard.seq = snap.seq;
                            guard.latest = Some(snap);
                            slot_bg.1.notify_all();
                        }
                    }
                    let elapsed = tick.elapsed();
                    if elapsed < cadence {
                        thread::sleep(cadence - elapsed);
                    }
                }
            })
            .ok();

        Self {
            slot,
            stop,
            handle,
            hwnd,
        }
    }

    /// Creates a synthetic daemon handle driven by explicit `push_snapshot` calls (for unit tests).
    pub fn new_manual() -> Self {
        Self {
            slot: Arc::new((
                Mutex::new(SharedFrameSlot {
                    latest: None,
                    seq: 0,
                }),
                Condvar::new(),
            )),
            stop: Arc::new(AtomicBool::new(false)),
            handle: None,
            hwnd: 0,
        }
    }

    /// Manually pushes a frame snapshot into the shared slot and wakes waiters.
    pub fn push_snapshot(&self, snap: CapturedFrameSnapshot) {
        if let Ok(mut guard) = self.slot.0.lock() {
            guard.seq = snap.seq;
            guard.latest = Some(snap);
            self.slot.1.notify_all();
        }
    }

    pub fn hwnd(&self) -> isize {
        self.hwnd
    }

    /// Returns the most recent pushed frame immediately (< 0.3ms, zero capture wait).
    pub fn latest_snapshot(&self) -> Option<CapturedFrameSnapshot> {
        self.slot.0.lock().ok().and_then(|g| g.latest.clone())
    }

    /// Returns the current monotonic frame sequence number.
    pub fn current_seq(&self) -> u64 {
        self.slot.0.lock().map(|g| g.seq).unwrap_or(0)
    }

    /// Event-driven wait for a frame newer than `since_seq` with pixel changes (or until `timeout`).
    /// Replaces hardcoded `std::thread::sleep(60ms)` post-action waits.
    pub fn wait_for_visual_change(
        &self,
        since_seq: u64,
        timeout: Duration,
    ) -> Option<CapturedFrameSnapshot> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
        let Ok(mut guard) = self.slot.0.lock() else {
            return None;
        };
        loop {
            if let Some(ref snap) = guard.latest {
                if snap.seq > since_seq && snap.has_pixel_change {
                    return Some(snap.clone());
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return guard.latest.clone();
            }
            let rem = deadline - now;
            match self.slot.1.wait_timeout(guard, rem) {
                Ok((g, _)) => guard = g,
                Err(poisoned) => return poisoned.into_inner().0.latest.clone(),
            }
        }
    }
}

impl Drop for AsyncPushCaptureDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.slot.1.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_dirty_rects_detects_only_mutated_64x64_tile() {
        let w = 128u32;
        let h = 128u32;
        let prev = vec![100u8; (w * h) as usize];
        let mut curr = prev.clone();
        // Mutate a pixel inside bottom-right tile (64..128, 64..128)
        curr[(90 * w + 90) as usize] = 200;

        let rects = compute_tile_dirty_rects(&prev, &curr, w, h, 8);
        assert_eq!(rects.len(), 1);
        assert_eq!(
            rects[0],
            RectI32 {
                x: 64,
                y: 64,
                width: 64,
                height: 64
            }
        );
    }

    #[test]
    fn async_push_daemon_wakes_immediately_on_visual_change() {
        let daemon = Arc::new(AsyncPushCaptureDaemon::new_manual());
        daemon.push_snapshot(CapturedFrameSnapshot {
            seq: 1,
            width: 8,
            height: 8,
            rgb: vec![0; 8 * 8 * 3],
            luma: vec![0; 8 * 8],
            dirty_rects: Vec::new(),
            capture_ns: 100,
            has_pixel_change: false,
        });

        let d_bg = Arc::clone(&daemon);
        let t_start = Instant::now();
        let bg = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            d_bg.push_snapshot(CapturedFrameSnapshot {
                seq: 2,
                width: 8,
                height: 8,
                rgb: vec![255; 8 * 8 * 3],
                luma: vec![255; 8 * 8],
                dirty_rects: vec![RectI32 {
                    x: 0,
                    y: 0,
                    width: 8,
                    height: 8,
                }],
                capture_ns: 200,
                has_pixel_change: true,
            });
        });

        let snap = daemon
            .wait_for_visual_change(1, Duration::from_millis(200))
            .expect("should wake on seq=2");
        let elapsed = t_start.elapsed();
        bg.join().unwrap();

        assert_eq!(snap.seq, 2);
        assert!(snap.has_pixel_change);
        assert!(
            elapsed < Duration::from_millis(120),
            "should wake immediately instead of sleeping full timeout, took {elapsed:?}"
        );
    }
}
