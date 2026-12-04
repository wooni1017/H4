//! OS compositor dirty-rectangle tap sources.
//!
//! Provides:
//! - [`OsDamageSource`]: zero-allocation hot-path trait filling a caller-owned `Vec<RectI32>`.
//! - [`DxgiOutputDuplicationTap`]: Windows DXGI 1.2 (`IDXGIOutputDuplication::GetFrameDirtyRects`).
//! - [`MacOsScreenCaptureKitTap`]: macOS `ScreenCaptureKit` (`SCStreamFrameInfo.dirtyRects`) stub.
//! - [`MockDamageFeeder`]: deterministic CI frame feeder.

use std::collections::VecDeque;
use std::ffi::c_void;

use contracts::{AccessibilityCoverage, ContractError, RectI32};

/// Metadata accompanying a single OS compositor damage notification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsDamageFrameMeta {
    pub frame_id: u64,
    pub viewport_width: u32,
    pub viewport_height: u32,
    /// Display DPI scaling in percent (`100`, `150`, `200`, ...).
    pub dpi_scale_pct: u16,
    /// Optional coverage override from OS accessibility / mock feeder.
    pub coverage_hint: Option<AccessibilityCoverage>,
}

/// Zero-allocation OS compositor damage source.
///
/// Implementations MUST clear and reuse `out_rects` without allocating when
/// `out_rects.capacity()` is already sufficient.
pub trait OsDamageSource {
    /// Polls for the next compositor frame's dirty rectangles.
    ///
    /// Returns `Ok(None)` when no new frame has been presented since the last poll.
    fn poll_dirty_rects(
        &mut self,
        out_rects: &mut Vec<RectI32>,
    ) -> Result<Option<OsDamageFrameMeta>, ContractError>;
}

/// Win32 `RECT` ABI layout (`left, top, right, bottom`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Win32Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Win32Rect {
    /// Converts a Win32 `RECT` into a contract [`RectI32`].
    #[inline]
    pub fn to_rect_i32(self) -> RectI32 {
        let width = self.right.saturating_sub(self.left).max(0) as u32;
        let height = self.bottom.saturating_sub(self.top).max(0) as u32;
        RectI32 {
            x: self.left,
            y: self.top,
            width,
            height,
        }
    }
}

/// Windows DXGI 1.2 (`IDXGIOutputDuplication::GetFrameDirtyRects`) compositor tap.
///
/// Pre-allocates its `Win32Rect` scratch buffer at construction time so the hot
/// loop performs zero heap allocations for frames up to `initial_rect_capacity`
/// dirty rectangles.
pub struct DxgiOutputDuplicationTap {
    duplication_ptr: *mut c_void,
    d3d_device: *mut c_void,
    d3d_context: *mut c_void,
    staging_tex: *mut c_void,
    staging_w: u32,
    staging_h: u32,
    viewport_width: u32,
    viewport_height: u32,
    dpi_scale_pct: u16,
    gpu_adapter_name: String,
    frame_counter: u64,
    raw_rect_scratch: Vec<Win32Rect>,
    owns_com_ref: bool,
}

// SAFETY: `IDXGIOutputDuplication` and D3D11 immediate context are accessed
// exclusively under `&mut self` in `DxgiOutputDuplicationTap`.
unsafe impl Send for DxgiOutputDuplicationTap {}

impl DxgiOutputDuplicationTap {
    /// Attempts to initialize a live Windows DXGI 1.2 output duplication session.
    ///
    /// Probes the primary monitor dimensions dynamically via `IDXGIOutput::GetDesc`
    /// and attaches to the interactive desktop before `DuplicateOutput`.
    /// Returns `Err(ContractError::RuntimeFailure)` if DXGI is unavailable.
    pub fn try_new(
        output_index: u32,
        viewport_width: u32,
        viewport_height: u32,
        dpi_scale_pct: u16,
    ) -> Result<Self, ContractError> {
        if dpi_scale_pct == 0 {
            return Err(ContractError::InvalidConfig(
                "dpi_scale_pct must be >= 1".to_string(),
            ));
        }

        #[cfg(target_os = "windows")]
        {
            let handles = dxgi_win32::acquire_duplication_interface(output_index)?;
            let vw = if handles.detected_width > 0 {
                handles.detected_width
            } else {
                viewport_width
            };
            let vh = if handles.detected_height > 0 {
                handles.detected_height
            } else {
                viewport_height
            };
            Ok(Self {
                duplication_ptr: handles.duplication_ptr,
                d3d_device: handles.d3d_device,
                d3d_context: handles.d3d_context,
                staging_tex: std::ptr::null_mut(),
                staging_w: 0,
                staging_h: 0,
                viewport_width: vw,
                viewport_height: vh,
                dpi_scale_pct,
                gpu_adapter_name: handles.gpu_adapter_name,
                frame_counter: 0,
                raw_rect_scratch: vec![Win32Rect::default(); 256],
                owns_com_ref: true,
            })
        }

        #[cfg(not(target_os = "windows"))]
        {
            let _ = (output_index, viewport_width, viewport_height);
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: "DXGI 1.2 IDXGIOutputDuplication is only supported on Windows".to_string(),
            })
        }
    }

    /// Returns the detected or configured viewport width in physical pixels.
    #[inline]
    pub fn viewport_width(&self) -> u32 {
        self.viewport_width
    }

    /// Returns the detected or configured viewport height in physical pixels.
    #[inline]
    pub fn viewport_height(&self) -> u32 {
        self.viewport_height
    }

    /// Returns the DXGI GPU adapter description string.
    #[inline]
    pub fn gpu_adapter_name(&self) -> &str {
        &self.gpu_adapter_name
    }

    /// Wraps an externally-created `IDXGIOutputDuplication*` COM pointer.
    ///
    /// # Safety
    /// `duplication_ptr` must be a valid non-null `IDXGIOutputDuplication` interface
    /// pointer for the lifetime of this struct.
    pub unsafe fn from_raw_duplication(
        duplication_ptr: *mut c_void,
        viewport_width: u32,
        viewport_height: u32,
        dpi_scale_pct: u16,
        owns_com_ref: bool,
    ) -> Result<Self, ContractError> {
        if duplication_ptr.is_null() {
            return Err(ContractError::InvalidConfig(
                "duplication_ptr must be non-null".to_string(),
            ));
        }
        if dpi_scale_pct == 0 {
            return Err(ContractError::InvalidConfig(
                "dpi_scale_pct must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            duplication_ptr,
            d3d_device: std::ptr::null_mut(),
            d3d_context: std::ptr::null_mut(),
            staging_tex: std::ptr::null_mut(),
            staging_w: 0,
            staging_h: 0,
            viewport_width,
            viewport_height,
            dpi_scale_pct,
            gpu_adapter_name: String::new(),
            frame_counter: 0,
            raw_rect_scratch: vec![Win32Rect::default(); 256],
            owns_com_ref,
        })
    }

    /// Polls the next DXGI frame, extracts `GetFrameDirtyRects` into `out_rects`,
    /// and performs a real GPU->CPU `D3D11_USAGE_STAGING` `CopySubresourceRegion`
    /// + `Map` readback of the dirty ROI crop (or `roi_hint`) as RGB bytes into `out_rgb`.
    pub fn poll_dirty_rects_and_crop(
        &mut self,
        out_rects: &mut Vec<RectI32>,
        roi_hint: Option<RectI32>,
        out_rgb: &mut Vec<u8>,
    ) -> Result<Option<(OsDamageFrameMeta, RectI32)>, ContractError> {
        out_rects.clear();
        out_rgb.clear();

        #[cfg(target_os = "windows")]
        {
            if self.duplication_ptr.is_null() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: "IDXGIOutputDuplication pointer is null".to_string(),
                });
            }

            let vw = self.viewport_width;
            let vh = self.viewport_height;
            let res = unsafe {
                dxgi_win32::poll_frame_with_readback(
                    self.duplication_ptr,
                    self.d3d_device,
                    self.d3d_context,
                    &mut self.staging_tex,
                    &mut self.staging_w,
                    &mut self.staging_h,
                    vw,
                    vh,
                    &mut self.raw_rect_scratch,
                    roi_hint,
                    false,
                    out_rgb,
                )?
            };

            let Some((rect_count, crop_rect)) = res else {
                return Ok(None);
            };

            for raw in self.raw_rect_scratch.iter().take(rect_count) {
                let rect = raw.to_rect_i32();
                if rect.width > 0 && rect.height > 0 {
                    out_rects.push(rect);
                }
            }

            self.frame_counter = self.frame_counter.saturating_add(1);
            let meta = OsDamageFrameMeta {
                frame_id: self.frame_counter,
                viewport_width: self.viewport_width,
                viewport_height: self.viewport_height,
                dpi_scale_pct: self.dpi_scale_pct,
                coverage_hint: None,
            };
            Ok(Some((meta, crop_rect)))
        }

        #[cfg(not(target_os = "windows"))]
        {
            let _ = (out_rects, roi_hint, out_rgb);
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: "DXGI 1.2 poll unavailable on non-Windows target".to_string(),
            })
        }
    }

    /// Polls the next DXGI frame and performs a full-screen `D3D11_USAGE_STAGING`
    /// `CopyResource` + `Map` GPU->CPU readback across the entire desktop frame
    /// (used for `T1AblateL1` full-frame capture ablation).
    pub fn capture_full_frame_rgb(
        &mut self,
        out_rects: &mut Vec<RectI32>,
        out_rgb: &mut Vec<u8>,
    ) -> Result<Option<OsDamageFrameMeta>, ContractError> {
        out_rects.clear();
        out_rgb.clear();

        #[cfg(target_os = "windows")]
        {
            if self.duplication_ptr.is_null() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: "IDXGIOutputDuplication pointer is null".to_string(),
                });
            }

            let vw = self.viewport_width;
            let vh = self.viewport_height;
            let res = unsafe {
                dxgi_win32::poll_frame_with_readback(
                    self.duplication_ptr,
                    self.d3d_device,
                    self.d3d_context,
                    &mut self.staging_tex,
                    &mut self.staging_w,
                    &mut self.staging_h,
                    vw,
                    vh,
                    &mut self.raw_rect_scratch,
                    None,
                    true,
                    out_rgb,
                )?
            };

            let Some((rect_count, _)) = res else {
                return Ok(None);
            };

            for raw in self.raw_rect_scratch.iter().take(rect_count) {
                let rect = raw.to_rect_i32();
                if rect.width > 0 && rect.height > 0 {
                    out_rects.push(rect);
                }
            }

            self.frame_counter = self.frame_counter.saturating_add(1);
            Ok(Some(OsDamageFrameMeta {
                frame_id: self.frame_counter,
                viewport_width: self.viewport_width,
                viewport_height: self.viewport_height,
                dpi_scale_pct: self.dpi_scale_pct,
                coverage_hint: None,
            }))
        }

        #[cfg(not(target_os = "windows"))]
        {
            let _ = (out_rects, out_rgb);
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: "DXGI 1.2 full-frame capture unavailable on non-Windows target".to_string(),
            })
        }
    }
}

impl Drop for DxgiOutputDuplicationTap {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        unsafe {
            if !self.staging_tex.is_null() {
                dxgi_win32::com_release(self.staging_tex);
                self.staging_tex = std::ptr::null_mut();
            }
            if self.owns_com_ref && !self.duplication_ptr.is_null() {
                dxgi_win32::com_release(self.duplication_ptr);
                self.duplication_ptr = std::ptr::null_mut();
            }
            if !self.d3d_context.is_null() {
                dxgi_win32::com_release(self.d3d_context);
                self.d3d_context = std::ptr::null_mut();
            }
            if !self.d3d_device.is_null() {
                dxgi_win32::com_release(self.d3d_device);
                self.d3d_device = std::ptr::null_mut();
            }
        }
    }
}

impl OsDamageSource for DxgiOutputDuplicationTap {
    fn poll_dirty_rects(
        &mut self,
        out_rects: &mut Vec<RectI32>,
    ) -> Result<Option<OsDamageFrameMeta>, ContractError> {
        out_rects.clear();

        #[cfg(target_os = "windows")]
        {
            if self.duplication_ptr.is_null() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: "IDXGIOutputDuplication pointer is null".to_string(),
                });
            }

            let count = unsafe {
                dxgi_win32::poll_frame_dirty_rects(
                    self.duplication_ptr,
                    &mut self.raw_rect_scratch,
                )?
            };

            let Some(rect_count) = count else {
                return Ok(None);
            };

            for raw in self.raw_rect_scratch.iter().take(rect_count) {
                let rect = raw.to_rect_i32();
                if rect.width > 0 && rect.height > 0 {
                    out_rects.push(rect);
                }
            }

            self.frame_counter = self.frame_counter.saturating_add(1);
            Ok(Some(OsDamageFrameMeta {
                frame_id: self.frame_counter,
                viewport_width: self.viewport_width,
                viewport_height: self.viewport_height,
                dpi_scale_pct: self.dpi_scale_pct,
                coverage_hint: None,
            }))
        }

        #[cfg(not(target_os = "windows"))]
        {
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: "DXGI 1.2 poll unavailable on non-Windows target".to_string(),
            })
        }
    }
}

#[cfg(target_os = "windows")]
mod dxgi_win32 {
    use super::Win32Rect;
    use contracts::{ContractError, RectI32};
    use std::ffi::c_void;

    const DXGI_ERROR_WAIT_TIMEOUT: i32 = 0x887A_0027u32 as i32;
    const DXGI_ERROR_ACCESS_LOST: i32 = 0x887A_0026u32 as i32;
    const E_ACCESSDENIED: i32 = 0x8007_0005u32 as i32;
    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D11_SDK_VERSION: u32 = 7;
    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;

    pub struct DxgiSessionHandles {
        pub duplication_ptr: *mut c_void,
        pub d3d_device: *mut c_void,
        pub d3d_context: *mut c_void,
        pub detected_width: u32,
        pub detected_height: u32,
        pub gpu_adapter_name: String,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGIDEVICE: Guid = Guid {
        data1: 0x54ec_77fa,
        data2: 0x1377,
        data3: 0x44e6,
        data4: [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
    };

    const IID_IDXGIADAPTER: Guid = Guid {
        data1: 0x2411_e7e1,
        data2: 0x12ac,
        data3: 0x4ccf,
        data4: [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
    };

    const IID_IDXGIOUTPUT1: Guid = Guid {
        data1: 0x00cd_dea8,
        data2: 0x939b,
        data3: 0x4b83,
        data4: [0xa3, 0x40, 0xa6, 0x85, 0x22, 0x66, 0x66, 0xcc],
    };

    const IID_ID3D11TEXTURE2D: Guid = Guid {
        data1: 0x6f15_aaf2,
        data2: 0xd208,
        data3: 0x4e89,
        data4: [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
    };

    #[repr(C)]
    struct DxgiOutduplPointerPosition {
        position: [i32; 2],
        visible: i32,
    }

    #[repr(C)]
    struct DxgiOutduplFrameInfo {
        last_present_time: i64,
        last_mouse_update_time: i64,
        accumulated_frames: u32,
        rects_coalesced: i32,
        protected_content_masked_out: i32,
        pointer_position: DxgiOutduplPointerPosition,
        total_metadata_buffer_size: u32,
        pointer_shape_buffer_size: u32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
    }

    #[repr(C)]
    struct DxgiOutputDesc {
        device_name: [u16; 32],
        desktop_coordinates: Win32Rect,
        attached_to_desktop: i32,
        rotation: u32,
        monitor: *mut c_void,
    }

    #[repr(C)]
    struct DxgiSampleDesc {
        count: u32,
        quality: u32,
    }

    #[repr(C)]
    struct D3d11Texture2DDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_desc: DxgiSampleDesc,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct D3d11MappedSubresource {
        p_data: *const u8,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct D3d11Box {
        left: u32,
        top: u32,
        front: u32,
        right: u32,
        bottom: u32,
        back: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    type D3D11CreateDeviceFn = unsafe extern "system" fn(
        p_adapter: *mut c_void,
        driver_type: u32,
        software: *mut c_void,
        flags: u32,
        p_feature_levels: *const u32,
        feature_levels: u32,
        sdk_version: u32,
        pp_device: *mut *mut c_void,
        p_feature_level: *mut u32,
        pp_immediate_context: *mut *mut c_void,
    ) -> i32;

    type OpenInputDesktopFn = unsafe extern "system" fn(u32, i32, u32) -> *mut c_void;
    type SetThreadDesktopFn = unsafe extern "system" fn(*mut c_void) -> i32;
    type CloseDesktopFn = unsafe extern "system" fn(*mut c_void) -> i32;
    type SetProcessDpiAwarenessContextFn = unsafe extern "system" fn(*mut c_void) -> i32;

    #[inline]
    unsafe fn vtable_slot<T: Copy>(com_ptr: *mut c_void, index: usize) -> T {
        let vtbl = *(com_ptr as *const *const usize);
        std::mem::transmute_copy(&*vtbl.add(index))
    }

    pub unsafe fn com_release(com_ptr: *mut c_void) {
        if com_ptr.is_null() {
            return;
        }
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = vtable_slot(com_ptr, 2);
        release(com_ptr);
    }

    unsafe fn query_interface(
        com_ptr: *mut c_void,
        iid: &Guid,
        out: *mut *mut c_void,
    ) -> i32 {
        let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            vtable_slot(com_ptr, 0);
        qi(com_ptr, iid as *const Guid, out)
    }

    fn utf16_z_to_string(buf: &[u16]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end]).trim().to_string()
    }

    /// Attaches the calling thread to the interactive Windows `Default` desktop
    /// and sets Per-Monitor V2 DPI awareness so `DuplicateOutput` succeeds even
    /// when invoked from an isolated worker desktop (`exebox-*`).
    unsafe fn attach_interactive_desktop_and_dpi() {
        let user32 = LoadLibraryA(b"user32.dll\0".as_ptr());
        if user32.is_null() {
            return;
        }
        let dpi_proc = GetProcAddress(user32, b"SetProcessDpiAwarenessContext\0".as_ptr());
        if !dpi_proc.is_null() {
            let set_dpi: SetProcessDpiAwarenessContextFn = std::mem::transmute(dpi_proc);
            // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
            let _ = set_dpi((-4isize) as *mut c_void);
        }
        let open_proc = GetProcAddress(user32, b"OpenInputDesktop\0".as_ptr());
        let set_proc = GetProcAddress(user32, b"SetThreadDesktop\0".as_ptr());
        let close_proc = GetProcAddress(user32, b"CloseDesktop\0".as_ptr());
        if !open_proc.is_null() && !set_proc.is_null() {
            let open_input_desktop: OpenInputDesktopFn = std::mem::transmute(open_proc);
            let set_thread_desktop: SetThreadDesktopFn = std::mem::transmute(set_proc);
            let hdesk = open_input_desktop(0, 0, 0x01FF);
            if !hdesk.is_null() {
                let _ = set_thread_desktop(hdesk);
                if !close_proc.is_null() {
                    let close_desktop: CloseDesktopFn = std::mem::transmute(close_proc);
                    let _ = close_desktop(hdesk);
                }
            }
        }
    }

    pub fn acquire_duplication_interface(output_index: u32) -> Result<DxgiSessionHandles, ContractError> {
        unsafe {
            attach_interactive_desktop_and_dpi();

            let d3d11 = LoadLibraryA(b"d3d11.dll\0".as_ptr());
            if d3d11.is_null() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: "failed to load d3d11.dll".to_string(),
                });
            }
            let proc_addr = GetProcAddress(d3d11, b"D3D11CreateDevice\0".as_ptr());
            if proc_addr.is_null() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: "D3D11CreateDevice symbol not found".to_string(),
                });
            }
            let create_device: D3D11CreateDeviceFn = std::mem::transmute(proc_addr);

            let mut d3d_device: *mut c_void = std::ptr::null_mut();
            let mut d3d_context: *mut c_void = std::ptr::null_mut();
            let hr = create_device(
                std::ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                0,
                D3D11_SDK_VERSION,
                &mut d3d_device,
                std::ptr::null_mut(),
                &mut d3d_context,
            );
            if hr < 0 || d3d_device.is_null() || d3d_context.is_null() {
                if !d3d_context.is_null() {
                    com_release(d3d_context);
                }
                if !d3d_device.is_null() {
                    com_release(d3d_device);
                }
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: format!("D3D11CreateDevice failed with HRESULT 0x{:08x}", hr as u32),
                });
            }

            let mut dxgi_device: *mut c_void = std::ptr::null_mut();
            let hr = query_interface(d3d_device, &IID_IDXGIDEVICE, &mut dxgi_device);
            if hr < 0 || dxgi_device.is_null() {
                com_release(d3d_context);
                com_release(d3d_device);
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: format!("QueryInterface(IDXGIDevice) failed: 0x{:08x}", hr as u32),
                });
            }

            // IDXGIDevice::GetParent (slot 6) -> IDXGIAdapter
            let mut adapter: *mut c_void = std::ptr::null_mut();
            let get_parent: unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = vtable_slot(dxgi_device, 6);
            let hr = get_parent(dxgi_device, &IID_IDXGIADAPTER, &mut adapter);
            com_release(dxgi_device);
            if hr < 0 || adapter.is_null() {
                com_release(d3d_context);
                com_release(d3d_device);
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: format!("IDXGIDevice::GetParent(IDXGIAdapter) failed: 0x{:08x}", hr as u32),
                });
            }

            // IDXGIAdapter::GetDesc (slot 8)
            let mut adapter_desc: DxgiAdapterDesc = std::mem::zeroed();
            let get_adapter_desc: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc) -> i32 =
                vtable_slot(adapter, 8);
            let gpu_adapter_name = if get_adapter_desc(adapter, &mut adapter_desc) >= 0 {
                utf16_z_to_string(&adapter_desc.description)
            } else {
                String::from("Unknown DXGI Adapter")
            };

            // IDXGIAdapter::EnumOutputs (slot 7) -> IDXGIOutput
            let mut output: *mut c_void = std::ptr::null_mut();
            let enum_outputs: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut *mut c_void,
            ) -> i32 = vtable_slot(adapter, 7);
            let hr = enum_outputs(adapter, output_index, &mut output);
            com_release(adapter);
            if hr < 0 || output.is_null() {
                com_release(d3d_context);
                com_release(d3d_device);
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: format!("IDXGIAdapter::EnumOutputs({output_index}) failed: 0x{:08x}", hr as u32),
                });
            }

            // IDXGIOutput::GetDesc (slot 7) -> dynamic monitor resolution
            let mut out_desc: DxgiOutputDesc = std::mem::zeroed();
            let get_output_desc: unsafe extern "system" fn(*mut c_void, *mut DxgiOutputDesc) -> i32 =
                vtable_slot(output, 7);
            let (detected_width, detected_height) = if get_output_desc(output, &mut out_desc) >= 0 {
                let r = out_desc.desktop_coordinates.to_rect_i32();
                (r.width, r.height)
            } else {
                (0, 0)
            };

            let mut output1: *mut c_void = std::ptr::null_mut();
            let hr = query_interface(output, &IID_IDXGIOUTPUT1, &mut output1);
            com_release(output);
            if hr < 0 || output1.is_null() {
                com_release(d3d_context);
                com_release(d3d_device);
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: format!("QueryInterface(IDXGIOutput1) failed: 0x{:08x}", hr as u32),
                });
            }

            // IDXGIOutput1::DuplicateOutput (slot 22) -> IDXGIOutputDuplication
            let mut duplication: *mut c_void = std::ptr::null_mut();
            let dup_output: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = vtable_slot(output1, 22);
            let hr = dup_output(output1, d3d_device, &mut duplication);
            com_release(output1);
            if hr < 0 || duplication.is_null() {
                com_release(d3d_context);
                com_release(d3d_device);
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: format!("IDXGIOutput1::DuplicateOutput failed: 0x{:08x}", hr as u32),
                });
            }

            Ok(DxgiSessionHandles {
                duplication_ptr: duplication,
                d3d_device,
                d3d_context,
                detected_width,
                detected_height,
                gpu_adapter_name,
            })
        }
    }

    unsafe fn ensure_staging_texture(
        d3d_device: *mut c_void,
        staging_tex: &mut *mut c_void,
        staging_w: &mut u32,
        staging_h: &mut u32,
        w: u32,
        h: u32,
    ) -> Result<(), ContractError> {
        if !(*staging_tex).is_null() && *staging_w == w && *staging_h == h {
            return Ok(());
        }
        if !(*staging_tex).is_null() {
            com_release(*staging_tex);
            *staging_tex = std::ptr::null_mut();
        }
        if d3d_device.is_null() || w == 0 || h == 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: "cannot create staging texture: invalid D3D11 device or zero extent".to_string(),
            });
        }
        let desc = D3d11Texture2DDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            usage: D3D11_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D11_CPU_ACCESS_READ,
            misc_flags: 0,
        };
        // ID3D11Device::CreateTexture2D (slot 5)
        let create_tex2d: unsafe extern "system" fn(
            *mut c_void,
            *const D3d11Texture2DDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> i32 = vtable_slot(d3d_device, 5);
        let mut tex: *mut c_void = std::ptr::null_mut();
        let hr = create_tex2d(d3d_device, &desc, std::ptr::null(), &mut tex);
        if hr < 0 || tex.is_null() {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("ID3D11Device::CreateTexture2D(STAGING) failed: 0x{:08x}", hr as u32),
            });
        }
        *staging_tex = tex;
        *staging_w = w;
        *staging_h = h;
        Ok(())
    }

    #[inline]
    fn clamp_rect(r: RectI32, vw: u32, vh: u32) -> RectI32 {
        let x0 = r.x.max(0).min(vw as i32);
        let y0 = r.y.max(0).min(vh as i32);
        let x1 = (r.x as i64 + r.width as i64).max(0).min(vw as i64) as i32;
        let y1 = (r.y as i64 + r.height as i64).max(0).min(vh as i64) as i32;
        RectI32 {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0) as u32,
            height: (y1 - y0).max(0) as u32,
        }
    }

    pub unsafe fn poll_frame_dirty_rects(
        duplication_ptr: *mut c_void,
        scratch: &mut Vec<Win32Rect>,
    ) -> Result<Option<usize>, ContractError> {
        let mut frame_info: DxgiOutduplFrameInfo = std::mem::zeroed();
        let mut desktop_resource: *mut c_void = std::ptr::null_mut();

        // IDXGIOutputDuplication::AcquireNextFrame (slot 8)
        let acquire_next_frame: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut DxgiOutduplFrameInfo,
            *mut *mut c_void,
        ) -> i32 = vtable_slot(duplication_ptr, 8);

        let hr = acquire_next_frame(duplication_ptr, 0, &mut frame_info, &mut desktop_resource);
        if hr == DXGI_ERROR_WAIT_TIMEOUT {
            return Ok(None);
        }
        if hr == DXGI_ERROR_ACCESS_LOST || hr == E_ACCESSDENIED {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("DXGI AcquireNextFrame access lost/denied: 0x{:08x}", hr as u32),
            });
        }
        if hr < 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("AcquireNextFrame failed: 0x{:08x}", hr as u32),
            });
        }

        if frame_info.last_present_time == 0 {
            if !desktop_resource.is_null() {
                com_release(desktop_resource);
            }
            let release_frame: unsafe extern "system" fn(*mut c_void) -> i32 =
                vtable_slot(duplication_ptr, 14);
            let _ = release_frame(duplication_ptr);
            return Ok(None);
        }

        if !desktop_resource.is_null() {
            com_release(desktop_resource);
        }

        // IDXGIOutputDuplication::GetFrameDirtyRects (slot 9)
        let get_dirty_rects: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut Win32Rect,
            *mut u32,
        ) -> i32 = vtable_slot(duplication_ptr, 9);

        let mut required_bytes: u32 = 0;
        let buf_bytes = (scratch.len() * std::mem::size_of::<Win32Rect>()) as u32;
        let hr_rects = get_dirty_rects(
            duplication_ptr,
            buf_bytes,
            scratch.as_mut_ptr(),
            &mut required_bytes,
        );

        // Always release the DXGI frame before returning.
        let release_frame: unsafe extern "system" fn(*mut c_void) -> i32 =
            vtable_slot(duplication_ptr, 14);
        let _ = release_frame(duplication_ptr);

        if hr_rects < 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("GetFrameDirtyRects failed: 0x{:08x}", hr_rects as u32),
            });
        }

        let count = (required_bytes as usize) / std::mem::size_of::<Win32Rect>();
        Ok(Some(count.min(scratch.len())))
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn poll_frame_with_readback(
        duplication_ptr: *mut c_void,
        d3d_device: *mut c_void,
        d3d_context: *mut c_void,
        staging_tex: &mut *mut c_void,
        staging_w: &mut u32,
        staging_h: &mut u32,
        vw: u32,
        vh: u32,
        scratch: &mut Vec<Win32Rect>,
        roi_hint: Option<RectI32>,
        full_frame: bool,
        out_rgb: &mut Vec<u8>,
    ) -> Result<Option<(usize, RectI32)>, ContractError> {
        let mut frame_info: DxgiOutduplFrameInfo = std::mem::zeroed();
        let mut desktop_resource: *mut c_void = std::ptr::null_mut();

        let acquire_next_frame: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut DxgiOutduplFrameInfo,
            *mut *mut c_void,
        ) -> i32 = vtable_slot(duplication_ptr, 8);

        let hr = acquire_next_frame(duplication_ptr, 0, &mut frame_info, &mut desktop_resource);
        if hr == DXGI_ERROR_WAIT_TIMEOUT {
            return Ok(None);
        }
        if hr == DXGI_ERROR_ACCESS_LOST || hr == E_ACCESSDENIED {
            if !desktop_resource.is_null() {
                com_release(desktop_resource);
            }
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("DXGI AcquireNextFrame access lost/denied: 0x{:08x}", hr as u32),
            });
        }
        if hr < 0 {
            if !desktop_resource.is_null() {
                com_release(desktop_resource);
            }
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("AcquireNextFrame failed: 0x{:08x}", hr as u32),
            });
        }

        if frame_info.last_present_time == 0 {
            if !desktop_resource.is_null() {
                com_release(desktop_resource);
            }
            let release_frame: unsafe extern "system" fn(*mut c_void) -> i32 =
                vtable_slot(duplication_ptr, 14);
            let _ = release_frame(duplication_ptr);
            return Ok(None);
        }

        // IDXGIOutputDuplication::GetFrameDirtyRects (slot 9)
        let get_dirty_rects: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut Win32Rect,
            *mut u32,
        ) -> i32 = vtable_slot(duplication_ptr, 9);

        let mut required_bytes: u32 = 0;
        let buf_bytes = (scratch.len() * std::mem::size_of::<Win32Rect>()) as u32;
        let hr_rects = get_dirty_rects(
            duplication_ptr,
            buf_bytes,
            scratch.as_mut_ptr(),
            &mut required_bytes,
        );

        let count = if hr_rects >= 0 {
            ((required_bytes as usize) / std::mem::size_of::<Win32Rect>()).min(scratch.len())
        } else {
            0
        };

        let crop_rect = if full_frame {
            RectI32 {
                x: 0,
                y: 0,
                width: vw,
                height: vh,
            }
        } else if let Some(hint) = roi_hint {
            clamp_rect(hint, vw, vh)
        } else if let Some(first) = scratch.iter().take(count).map(|r| clamp_rect(r.to_rect_i32(), vw, vh)).find(|r| r.width > 0 && r.height > 0) {
            first
        } else {
            RectI32::default()
        };

        let mut readback_err: Option<ContractError> = None;
        if hr_rects >= 0 && crop_rect.width > 0 && crop_rect.height > 0 && !desktop_resource.is_null() {
            if d3d_device.is_null() || d3d_context.is_null() {
                readback_err = Some(ContractError::RuntimeFailure {
                    layer: "l1_tap::dxgi",
                    detail: "D3D11 device/context unavailable for staging readback".to_string(),
                });
            } else if let Err(e) = ensure_staging_texture(
                d3d_device,
                staging_tex,
                staging_w,
                staging_h,
                vw,
                vh,
            ) {
                readback_err = Some(e);
            } else {
                let mut frame_tex: *mut c_void = std::ptr::null_mut();
                let qi_hr = query_interface(desktop_resource, &IID_ID3D11TEXTURE2D, &mut frame_tex);
                if qi_hr < 0 || frame_tex.is_null() {
                    readback_err = Some(ContractError::RuntimeFailure {
                        layer: "l1_tap::dxgi",
                        detail: format!("QueryInterface(ID3D11Texture2D) failed: 0x{:08x}", qi_hr as u32),
                    });
                } else {
                    if full_frame {
                        // ID3D11DeviceContext::CopyResource (slot 47)
                        let copy_resource: unsafe extern "system" fn(
                            *mut c_void,
                            *mut c_void,
                            *mut c_void,
                        ) = vtable_slot(d3d_context, 47);
                        copy_resource(d3d_context, *staging_tex, frame_tex);
                    } else {
                        // ID3D11DeviceContext::CopySubresourceRegion (slot 46)
                        let copy_subresource_region: unsafe extern "system" fn(
                            *mut c_void,
                            *mut c_void,
                            u32,
                            u32,
                            u32,
                            u32,
                            *mut c_void,
                            u32,
                            *const D3d11Box,
                        ) = vtable_slot(d3d_context, 46);
                        let src_box = D3d11Box {
                            left: crop_rect.x as u32,
                            top: crop_rect.y as u32,
                            front: 0,
                            right: (crop_rect.x as u32).saturating_add(crop_rect.width),
                            bottom: (crop_rect.y as u32).saturating_add(crop_rect.height),
                            back: 1,
                        };
                        copy_subresource_region(
                            d3d_context,
                            *staging_tex,
                            0,
                            0,
                            0,
                            0,
                            frame_tex,
                            0,
                            &src_box,
                        );
                    }

                    // ID3D11DeviceContext::Map (slot 14)
                    let map_fn: unsafe extern "system" fn(
                        *mut c_void,
                        *mut c_void,
                        u32,
                        u32,
                        u32,
                        *mut D3d11MappedSubresource,
                    ) -> i32 = vtable_slot(d3d_context, 14);
                    let mut mapped: D3d11MappedSubresource = std::mem::zeroed();
                    let map_hr = map_fn(d3d_context, *staging_tex, 0, D3D11_MAP_READ, 0, &mut mapped);
                    if map_hr < 0 || mapped.p_data.is_null() {
                        readback_err = Some(ContractError::RuntimeFailure {
                            layer: "l1_tap::dxgi",
                            detail: format!("ID3D11DeviceContext::Map failed: 0x{:08x}", map_hr as u32),
                        });
                    } else {
                        let cw = crop_rect.width as usize;
                        let ch = crop_rect.height as usize;
                        out_rgb.resize(cw * ch * 3, 0);
                        let pitch = mapped.row_pitch as usize;
                        for y in 0..ch {
                            let src_row = std::slice::from_raw_parts(mapped.p_data.add(y * pitch), cw * 4);
                            let dst_row = &mut out_rgb[y * cw * 3..(y + 1) * cw * 3];
                            for (px, dst) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(3)) {
                                // DXGI_FORMAT_B8G8R8A8_UNORM -> RGB
                                dst[0] = px[2];
                                dst[1] = px[1];
                                dst[2] = px[0];
                            }
                        }
                        // ID3D11DeviceContext::Unmap (slot 15)
                        let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                            vtable_slot(d3d_context, 15);
                        unmap_fn(d3d_context, *staging_tex, 0);
                    }
                    com_release(frame_tex);
                }
            }
        }

        if !desktop_resource.is_null() {
            com_release(desktop_resource);
        }

        let release_frame: unsafe extern "system" fn(*mut c_void) -> i32 =
            vtable_slot(duplication_ptr, 14);
        let _ = release_frame(duplication_ptr);

        if hr_rects < 0 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::dxgi",
                detail: format!("GetFrameDirtyRects failed: 0x{:08x}", hr_rects as u32),
            });
        }
        if let Some(err) = readback_err {
            return Err(err);
        }

        Ok(Some((count, crop_rect)))
    }
}

/// A single queued frame for [`MacOsScreenCaptureKitTap`].
#[derive(Debug, Clone)]
pub struct ScreenCaptureKitFrame {
    pub dirty_rects: Vec<RectI32>,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub dpi_scale_pct: u16,
}

/// Platform stub for macOS `ScreenCaptureKit` (`SCStreamFrameInfo.dirtyRects`).
///
/// On macOS, `SCStreamOutput` callbacks push `SCStreamFrameInfo.dirtyRects` into
/// this tap; on non-macOS platforms it serves as a compile-safe platform stub.
pub struct MacOsScreenCaptureKitTap {
    queue: VecDeque<ScreenCaptureKitFrame>,
    frame_counter: u64,
}

impl MacOsScreenCaptureKitTap {
    /// Creates a new ScreenCaptureKit tap with pre-allocated queue capacity.
    pub fn new(queue_capacity: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(queue_capacity.max(8)),
            frame_counter: 0,
        }
    }

    /// Enqueues a frame delivered by `SCStreamFrameInfo.dirtyRects` (macOS FFI bridge).
    pub fn push_sc_frame_dirty_rects(&mut self, frame: ScreenCaptureKitFrame) {
        self.queue.push_back(frame);
    }
}

impl OsDamageSource for MacOsScreenCaptureKitTap {
    fn poll_dirty_rects(
        &mut self,
        out_rects: &mut Vec<RectI32>,
    ) -> Result<Option<OsDamageFrameMeta>, ContractError> {
        out_rects.clear();
        let Some(frame) = self.queue.pop_front() else {
            return Ok(None);
        };
        out_rects.extend(frame.dirty_rects);
        self.frame_counter = self.frame_counter.saturating_add(1);
        Ok(Some(OsDamageFrameMeta {
            frame_id: self.frame_counter,
            viewport_width: frame.viewport_width,
            viewport_height: frame.viewport_height,
            dpi_scale_pct: frame.dpi_scale_pct,
            coverage_hint: None,
        }))
    }
}

/// Deterministic mock frame for CI testing and reproducible benchmarks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockDamageFrame {
    pub frame_id: u64,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub dpi_scale_pct: u16,
    pub dirty_rects: Vec<RectI32>,
    pub coverage_hint: Option<AccessibilityCoverage>,
}

/// Deterministic mock OS compositor damage feeder for CI testing.
pub struct MockDamageFeeder {
    frames: VecDeque<MockDamageFrame>,
}

impl MockDamageFeeder {
    /// Creates an empty deterministic feeder with pre-allocated queue capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            frames: VecDeque::with_capacity(capacity),
        }
    }

    /// Creates a feeder pre-loaded with deterministic frames.
    pub fn from_frames<I: IntoIterator<Item = MockDamageFrame>>(frames: I) -> Self {
        Self {
            frames: frames.into_iter().collect(),
        }
    }

    /// Enqueues a deterministic frame (call outside timed hot-path loops).
    pub fn push_frame(&mut self, frame: MockDamageFrame) {
        self.frames.push_back(frame);
    }

    /// Returns the number of queued frames remaining.
    pub fn remaining(&self) -> usize {
        self.frames.len()
    }
}

impl OsDamageSource for MockDamageFeeder {
    fn poll_dirty_rects(
        &mut self,
        out_rects: &mut Vec<RectI32>,
    ) -> Result<Option<OsDamageFrameMeta>, ContractError> {
        out_rects.clear();
        let Some(frame) = self.frames.pop_front() else {
            return Ok(None);
        };
        for rect in frame.dirty_rects {
            out_rects.push(rect);
        }
        Ok(Some(OsDamageFrameMeta {
            frame_id: frame.frame_id,
            viewport_width: frame.viewport_width,
            viewport_height: frame.viewport_height,
            dpi_scale_pct: frame.dpi_scale_pct,
            coverage_hint: frame.coverage_hint,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win32_rect_conversion_clamps_negative_extents() {
        let r = Win32Rect {
            left: 100,
            top: 200,
            right: 260,
            bottom: 360,
        };
        assert_eq!(
            r.to_rect_i32(),
            RectI32 {
                x: 100,
                y: 200,
                width: 160,
                height: 160
            }
        );

        let inverted = Win32Rect {
            left: 300,
            top: 300,
            right: 100,
            bottom: 100,
        };
        assert_eq!(inverted.to_rect_i32().area(), 0);
    }

    #[test]
    fn mock_feeder_reuses_output_buffer_without_reallocation() {
        let mut feeder = MockDamageFeeder::from_frames([
            MockDamageFrame {
                frame_id: 1,
                viewport_width: 1920,
                viewport_height: 1080,
                dpi_scale_pct: 100,
                dirty_rects: vec![RectI32 {
                    x: 10,
                    y: 20,
                    width: 100,
                    height: 50,
                }],
                coverage_hint: Some(AccessibilityCoverage::Full),
            },
            MockDamageFrame {
                frame_id: 2,
                viewport_width: 1920,
                viewport_height: 1080,
                dpi_scale_pct: 100,
                dirty_rects: vec![RectI32 {
                    x: 400,
                    y: 300,
                    width: 200,
                    height: 100,
                }],
                coverage_hint: None,
            },
        ]);

        let mut buf = Vec::with_capacity(64);
        let initial_ptr = buf.as_ptr();
        let initial_cap = buf.capacity();

        let m1 = feeder.poll_dirty_rects(&mut buf).unwrap().unwrap();
        assert_eq!(m1.frame_id, 1);
        assert_eq!(buf.len(), 1);
        assert_eq!(buf.as_ptr(), initial_ptr);
        assert_eq!(buf.capacity(), initial_cap);

        let m2 = feeder.poll_dirty_rects(&mut buf).unwrap().unwrap();
        assert_eq!(m2.frame_id, 2);
        assert_eq!(buf.len(), 1);
        assert_eq!(buf.as_ptr(), initial_ptr);

        assert!(feeder.poll_dirty_rects(&mut buf).unwrap().is_none());
    }
}
