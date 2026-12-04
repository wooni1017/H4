//! Win32 Native OS Structural Tap & Input Dispatcher (`crates/l1_tap/src/native_os.rs`).
//!
//! Zero-external-dependency Win32 FFI (`user32.dll`) extending H4/H5 beyond Chromium CDP
//! to native Windows desktop applications:
//! - Enumerates visible child controls (`EnumChildWindows`) into `contracts::PaintOrderNode`
//! - Dispatches OS-level atomic mouse clicks, Unicode text input, and scroll wheel events
//!   via `SendInput`.

use contracts::{ContractError, PaintOrderNode, RectI32};

/// Native OS window/control descriptor mapped onto H4's structural contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeControlInfo {
    pub hwnd: isize,
    pub class_name: String,
    pub text: String,
    pub bounds: RectI32,
    pub enabled: bool,
    pub interactive: bool,
}

impl NativeControlInfo {
    /// Converts this native Win32 control into a `contracts::PaintOrderNode` for L2/L3 gating.
    pub fn to_paint_order_node(&self, paint_order: u32) -> PaintOrderNode {
        let cls_lower = self.class_name.to_ascii_lowercase();
        let role = if cls_lower.contains("button") {
            "button"
        } else if cls_lower.contains("edit") || cls_lower.contains("richedit") {
            "textbox"
        } else if cls_lower.contains("combobox") {
            "select"
        } else if cls_lower.contains("listbox") || cls_lower.contains("listview") {
            "list"
        } else if cls_lower.contains("static") {
            "text"
        } else {
            "native_control"
        };

        PaintOrderNode {
            backend_node_id: self.hwnd as u64,
            paint_order,
            bounds: self.bounds,
            role: role.to_string(),
            accessible_name: self.text.clone(),
            interactive: self.interactive && self.enabled,
            pointer_events_none: !self.enabled,
            in_shadow_dom: false,
        }
    }
}

/// Classifies whether a Win32 control class name represents an interactive UI element.
pub fn is_interactive_win32_class(class_name: &str) -> bool {
    let c = class_name.to_ascii_lowercase();
    c.contains("button")
        || c.contains("edit")
        || c.contains("combobox")
        || c.contains("listbox")
        || c.contains("syslistview")
        || c.contains("systreeview")
        || c.contains("systabcontrol")
        || c.contains("syslink")
        || c.contains("toolbar")
        || c.contains("scrollbar")
}

#[cfg(target_os = "windows")]
mod win32_native {
    use super::*;

    type Hwnd = isize;
    type Bool = i32;

    const INPUT_MOUSE: u32 = 0;
    const INPUT_KEYBOARD: u32 = 1;
    const MOUSEEVENTF_MOVE: u32 = 0x0001;
    const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
    const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
    const MOUSEEVENTF_WHEEL: u32 = 0x0800;
    const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;
    const KEYEVENTF_KEYUP: u32 = 0x0002;
    const KEYEVENTF_UNICODE: u32 = 0x0004;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct MouseInput {
        dx: i32,
        dy: i32,
        mouse_data: u32,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct KeybdInput {
        w_vk: u16,
        w_scan: u16,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct HardwareInput {
        u_msg: u32,
        w_param_l: u16,
        w_param_h: u16,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    union InputUnion {
        mi: MouseInput,
        ki: KeybdInput,
        hi: HardwareInput,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct Input {
        r#type: u32,
        u: InputUnion,
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumChildWindows(
            hwnd_parent: Hwnd,
            lp_enum_func: unsafe extern "system" fn(Hwnd, isize) -> Bool,
            l_param: isize,
        ) -> Bool;
        fn IsWindow(hwnd: Hwnd) -> Bool;
        fn IsWindowVisible(hwnd: Hwnd) -> Bool;
        fn IsWindowEnabled(hwnd: Hwnd) -> Bool;
        fn GetWindowTextW(hwnd: Hwnd, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetClassNameW(hwnd: Hwnd, lp_class_name: *mut u16, n_max_count: i32) -> i32;
        fn GetWindowRect(hwnd: Hwnd, lp_rect: *mut Rect) -> Bool;
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn SendInput(c_inputs: u32, p_inputs: *const Input, cb_size: i32) -> u32;
    }

    struct CollectCtx {
        parent_left: i32,
        parent_top: i32,
        out: Vec<NativeControlInfo>,
    }

    unsafe extern "system" fn enum_child_cb(hwnd: Hwnd, l_param: isize) -> Bool {
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let ctx = &mut *(l_param as *mut CollectCtx);
        let mut rc = Rect::default();
        if GetWindowRect(hwnd, &mut rc) == 0 {
            return 1;
        }
        let w = (rc.right - rc.left).max(0) as u32;
        let h = (rc.bottom - rc.top).max(0) as u32;
        if w == 0 || h == 0 {
            return 1;
        }

        let mut cls_buf = [0u16; 128];
        let cls_len = GetClassNameW(hwnd, cls_buf.as_mut_ptr(), cls_buf.len() as i32).max(0) as usize;
        let class_name = String::from_utf16_lossy(&cls_buf[..cls_len]);

        let mut txt_buf = [0u16; 256];
        let txt_len = GetWindowTextW(hwnd, txt_buf.as_mut_ptr(), txt_buf.len() as i32).max(0) as usize;
        let text = String::from_utf16_lossy(&txt_buf[..txt_len]).trim().to_string();

        let enabled = IsWindowEnabled(hwnd) != 0;
        let interactive = is_interactive_win32_class(&class_name);

        ctx.out.push(NativeControlInfo {
            hwnd,
            class_name,
            text,
            bounds: RectI32 {
                x: rc.left.saturating_sub(ctx.parent_left),
                y: rc.top.saturating_sub(ctx.parent_top),
                width: w,
                height: h,
            },
            enabled,
            interactive,
        });
        1
    }

    pub fn enumerate_child_controls(parent_hwnd: Hwnd) -> Result<Vec<NativeControlInfo>, ContractError> {
        if parent_hwnd == 0 || unsafe { IsWindow(parent_hwnd) == 0 } {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::native_os",
                detail: format!("invalid parent HWND {parent_hwnd}"),
            });
        }
        let mut prc = Rect::default();
        unsafe {
            let _ = GetWindowRect(parent_hwnd, &mut prc);
        }
        let mut ctx = CollectCtx {
            parent_left: prc.left,
            parent_top: prc.top,
            out: Vec::new(),
        };
        unsafe {
            EnumChildWindows(parent_hwnd, enum_child_cb, (&mut ctx as *mut CollectCtx) as isize);
        }
        Ok(ctx.out)
    }

    pub fn send_native_click(screen_x: i32, screen_y: i32) -> Result<(), ContractError> {
        let sx = unsafe { GetSystemMetrics(SM_CXSCREEN) }.max(1);
        let sy = unsafe { GetSystemMetrics(SM_CYSCREEN) }.max(1);
        let abs_x = (((screen_x as i64) * 65535) / (sx as i64)).clamp(0, 65535) as i32;
        let abs_y = (((screen_y as i64) * 65535) / (sy as i64)).clamp(0, 65535) as i32;

        let inputs = [
            Input {
                r#type: INPUT_MOUSE,
                u: InputUnion {
                    mi: MouseInput {
                        dx: abs_x,
                        dy: abs_y,
                        mouse_data: 0,
                        dw_flags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            },
            Input {
                r#type: INPUT_MOUSE,
                u: InputUnion {
                    mi: MouseInput {
                        dx: abs_x,
                        dy: abs_y,
                        mouse_data: 0,
                        dw_flags: MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            },
            Input {
                r#type: INPUT_MOUSE,
                u: InputUnion {
                    mi: MouseInput {
                        dx: abs_x,
                        dy: abs_y,
                        mouse_data: 0,
                        dw_flags: MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            },
        ];

        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<Input>() as i32,
            )
        };
        if sent != inputs.len() as u32 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::native_os",
                detail: format!("SendInput(click) sent {sent}/{}", inputs.len()),
            });
        }
        Ok(())
    }

    pub fn send_native_unicode_text(text: &str) -> Result<(), ContractError> {
        if text.is_empty() {
            return Ok(());
        }
        let utf16: Vec<u16> = text.encode_utf16().collect();
        let mut inputs = Vec::with_capacity(utf16.len() * 2);
        for unit in utf16 {
            inputs.push(Input {
                r#type: INPUT_KEYBOARD,
                u: InputUnion {
                    ki: KeybdInput {
                        w_vk: 0,
                        w_scan: unit,
                        dw_flags: KEYEVENTF_UNICODE,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            });
            inputs.push(Input {
                r#type: INPUT_KEYBOARD,
                u: InputUnion {
                    ki: KeybdInput {
                        w_vk: 0,
                        w_scan: unit,
                        dw_flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            });
        }
        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<Input>() as i32,
            )
        };
        if sent != inputs.len() as u32 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::native_os",
                detail: format!("SendInput(text) sent {sent}/{}", inputs.len()),
            });
        }
        Ok(())
    }

    pub fn send_native_scroll(wheel_delta: i32) -> Result<(), ContractError> {
        let input = Input {
            r#type: INPUT_MOUSE,
            u: InputUnion {
                mi: MouseInput {
                    dx: 0,
                    dy: 0,
                    mouse_data: wheel_delta as u32,
                    dw_flags: MOUSEEVENTF_WHEEL,
                    time: 0,
                    dw_extra_info: 0,
                },
            },
        };
        let sent = unsafe { SendInput(1, &input, std::mem::size_of::<Input>() as i32) };
        if sent != 1 {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::native_os",
                detail: "SendInput(scroll) failed".to_string(),
            });
        }
        Ok(())
    }
}

/// Enumerates visible native Win32 child controls of `parent_hwnd` as `PaintOrderNode`s.
pub fn enumerate_native_paint_nodes(parent_hwnd: isize) -> Result<Vec<PaintOrderNode>, ContractError> {
    #[cfg(target_os = "windows")]
    {
        let ctrls = win32_native::enumerate_child_controls(parent_hwnd)?;
        Ok(ctrls
            .into_iter()
            .enumerate()
            .map(|(i, c)| c.to_paint_order_node((i as u32 + 1) * 10))
            .collect())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = parent_hwnd;
        Err(ContractError::RuntimeFailure {
            layer: "l1_tap::native_os",
            detail: "native OS enumeration is only supported on Windows".to_string(),
        })
    }
}

/// Dispatches a native OS mouse click at absolute screen coordinates `(screen_x, screen_y)`.
pub fn dispatch_native_click(screen_x: i32, screen_y: i32) -> Result<(), ContractError> {
    #[cfg(target_os = "windows")]
    {
        win32_native::send_native_click(screen_x, screen_y)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (screen_x, screen_y);
        Err(ContractError::RuntimeFailure {
            layer: "l1_tap::native_os",
            detail: "native OS input is only supported on Windows".to_string(),
        })
    }
}

/// Dispatches Unicode text via native OS `SendInput`.
pub fn dispatch_native_text(text: &str) -> Result<(), ContractError> {
    #[cfg(target_os = "windows")]
    {
        win32_native::send_native_unicode_text(text)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = text;
        Err(ContractError::RuntimeFailure {
            layer: "l1_tap::native_os",
            detail: "native OS input is only supported on Windows".to_string(),
        })
    }
}

/// Dispatches a vertical scroll wheel event via native OS `SendInput`.
pub fn dispatch_native_scroll(wheel_delta: i32) -> Result<(), ContractError> {
    #[cfg(target_os = "windows")]
    {
        win32_native::send_native_scroll(wheel_delta)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = wheel_delta;
        Err(ContractError::RuntimeFailure {
            layer: "l1_tap::native_os",
            detail: "native OS input is only supported on Windows".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_control_maps_to_paint_order_node_with_role_and_interactivity() {
        let btn = NativeControlInfo {
            hwnd: 0x1234,
            class_name: "Button".to_string(),
            text: "Apply".to_string(),
            bounds: RectI32 {
                x: 20,
                y: 40,
                width: 90,
                height: 28,
            },
            enabled: true,
            interactive: is_interactive_win32_class("Button"),
        };
        let node = btn.to_paint_order_node(100);
        assert_eq!(node.backend_node_id, 0x1234);
        assert_eq!(node.role, "button");
        assert_eq!(node.accessible_name, "Apply");
        assert!(node.interactive);
        assert!(!node.pointer_events_none);

        let disabled_edit = NativeControlInfo {
            hwnd: 0x5678,
            class_name: "Edit".to_string(),
            text: "ReadOnly".to_string(),
            bounds: RectI32 {
                x: 20,
                y: 80,
                width: 200,
                height: 24,
            },
            enabled: false,
            interactive: is_interactive_win32_class("Edit"),
        };
        let node2 = disabled_edit.to_paint_order_node(110);
        assert_eq!(node2.role, "textbox");
        assert!(!node2.interactive);
        assert!(node2.pointer_events_none);
    }
}
