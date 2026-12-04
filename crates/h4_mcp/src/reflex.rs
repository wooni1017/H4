//! Phase 3 (H5): Full Input Primitives (`h4_type`, `h4_scroll`, `h4_hotkey`) and
//! Speculative Macro Reflex Engine (`h4_execute_plan`).
//!
//! Executes multi-step conditional intent plans locally under L1-L4 verification
//! with zero LLM roundtrips, interrupting back to the upstream agent only on
//! TOCTOU occlusion, unexpected no-op transitions, or missing targets.

use std::time::{Duration, Instant};

use crate::browser_ops::{tool_navigate, tool_wait_for};
use crate::json::{obj, JsonValue};
use crate::state::H4ServerState;
use crate::tools::{ensure_attached, tool_atomic_click, tool_observe, tool_select_option};

/// Parses a hotkey string like `"Ctrl+A"`, `"Shift+Tab"`, `"Enter"`, `"Escape"`
/// into `(cdp_modifiers_bitmask, key_name, windows_vk_code)`.
/// CDP modifier flags: Alt=1, Ctrl=2, Meta=4, Shift=8.
pub(crate) fn parse_hotkey_spec(spec: &str) -> Result<(u32, String, u32), String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("h4_hotkey requires non-empty key specification".to_string());
    }
    let mut modifiers = 0u32;
    let mut primary = String::new();
    let (prefix, trailing_plus) = if trimmed == "+" {
        ("", true)
    } else if let Some(stripped) = trimmed.strip_suffix("++") {
        (stripped, true)
    } else {
        (trimmed, false)
    };
    for part in prefix.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        match part.to_ascii_lowercase().as_str() {
            "alt" => modifiers |= 1,
            "ctrl" | "control" => modifiers |= 2,
            "meta" | "cmd" | "win" | "super" => modifiers |= 4,
            "shift" => modifiers |= 8,
            _ => {
                if !primary.is_empty() {
                    return Err(format!("h4_hotkey: multiple primary keys in '{spec}'"));
                }
                primary = part.to_string();
            }
        }
    }
    if trailing_plus {
        if !primary.is_empty() {
            return Err(format!("h4_hotkey: multiple primary keys in '{spec}'"));
        }
        primary = "+".to_string();
    }
    if primary.is_empty() {
        return Err(format!("h4_hotkey missing primary key in '{spec}'"));
    }
    let (key_name, vk) = match primary.to_ascii_lowercase().as_str() {
        "enter" | "return" => ("Enter".to_string(), 13),
        "escape" | "esc" => ("Escape".to_string(), 27),
        "tab" => ("Tab".to_string(), 9),
        "backspace" => ("Backspace".to_string(), 8),
        "delete" | "del" => ("Delete".to_string(), 46),
        "space" => (" ".to_string(), 32),
        "arrowup" | "up" => ("ArrowUp".to_string(), 38),
        "arrowdown" | "down" => ("ArrowDown".to_string(), 40),
        "arrowleft" | "left" => ("ArrowLeft".to_string(), 37),
        "arrowright" | "right" => ("ArrowRight".to_string(), 39),
        "home" => ("Home".to_string(), 36),
        "end" => ("End".to_string(), 35),
        "pageup" => ("PageUp".to_string(), 33),
        "pagedown" => ("PageDown".to_string(), 34),
        "+" | "plus" => ("+".to_string(), 0xBB),
        "-" | "minus" => ("-".to_string(), 0xBD),
        "=" => ("=".to_string(), 0xBB),
        "," => (",".to_string(), 0xBC),
        "." => (".".to_string(), 0xBE),
        "/" => ("/".to_string(), 0xBF),
        ";" => (";".to_string(), 0xBA),
        "'" => ("'".to_string(), 0xDE),
        "[" => ("[".to_string(), 0xDB),
        "]" => ("]".to_string(), 0xDD),
        "\\" => ("\\".to_string(), 0xDC),
        "`" => ("`".to_string(), 0xC0),
        _ if primary.chars().count() == 1 => {
            let ch = primary.chars().next().unwrap();
            let vk = if ch.is_ascii_alphanumeric() {
                ch.to_ascii_uppercase() as u32
            } else {
                0
            };
            (primary, vk)
        }
        _ => (primary, 0),
    };
    Ok((modifiers, key_name, vk))
}

/// Dispatches a single keyDown + keyUp pair over CDP `Input.dispatchKeyEvent`.
fn dispatch_cdp_key(
    state: &mut H4ServerState,
    modifiers: u32,
    key: &str,
    vk: u32,
) -> Result<(), String> {
    let rpc = state
        .cdp_rpc
        .as_mut()
        .ok_or_else(|| "CDP RPC client not connected".to_string())?;
    for event_type in ["rawKeyDown", "keyUp"] {
        rpc.call(
            "Input.dispatchKeyEvent",
            obj([
                ("type", JsonValue::String(event_type.to_string())),
                ("modifiers", JsonValue::Number(modifiers as f64)),
                ("key", JsonValue::String(key.to_string())),
                ("windowsVirtualKeyCode", JsonValue::Number(vk as f64)),
                ("nativeVirtualKeyCode", JsonValue::Number(vk as f64)),
            ]),
        )?;
    }
    Ok(())
}

/// `h4_type`: L3-verified focus click (if `ref_id` or `(x,y)` provided) + optional `clear`
/// + CDP `Input.insertText` + optional `submit` (`Enter`).
pub(crate) fn tool_type(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let text = args
        .get_str("text")
        .ok_or_else(|| "h4_type requires 'text' argument".to_string())?;
    let clear = args.get_bool("clear").unwrap_or(false);
    let submit = args.get_bool("submit").unwrap_or(false);

    ensure_attached(state)?;
    let t0 = Instant::now();

    // If a target is specified, focus it safely through the L3 TOCTOU + Z-order atomic click gate
    let has_target = args.get("ref_id").is_some()
        || (args.get_f64("x").is_some() && args.get_f64("y").is_some());
    if has_target {
        let mut click_fields = vec![("verify_transition", JsonValue::Bool(false))];
        if let Some(r) = args.get("ref_id") {
            click_fields.push(("ref_id", r.clone()));
        }
        if let Some(x) = args.get("x") {
            click_fields.push(("x", x.clone()));
        }
        if let Some(y) = args.get("y") {
            click_fields.push(("y", y.clone()));
        }
        if let Some(lbl) = args.get("expected_label") {
            click_fields.push(("expected_label", lbl.clone()));
        }
        let click_out = tool_atomic_click(state, &obj(click_fields))?;
        if click_out.get_bool("aborted") == Some(true) {
            return Ok(click_out);
        }
    }

    if clear {
        dispatch_cdp_key(state, 2, "a", 'A' as u32)?; // Ctrl+A
        dispatch_cdp_key(state, 0, "Backspace", 8)?;
    }

    {
        let rpc = state
            .cdp_rpc
            .as_mut()
            .ok_or_else(|| "CDP RPC client not connected".to_string())?;
        rpc.call(
            "Input.insertText",
            obj([("text", JsonValue::String(text.to_string()))]),
        )?;
    }

    if submit {
        dispatch_cdp_key(state, 0, "Enter", 13)?;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(obj([
        ("dispatched", JsonValue::Bool(true)),
        ("aborted", JsonValue::Bool(false)),
        ("typed_chars", JsonValue::Number(text.chars().count() as f64)),
        ("cleared", JsonValue::Bool(clear)),
        ("submitted", JsonValue::Bool(submit)),
        ("latency_ms", JsonValue::Number(elapsed_ms)),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_scroll`: Dispatches a CDP `mouseWheel` event and optionally awaits a visual frame update.
pub(crate) fn tool_scroll(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let delta_x = args.get_f64("delta_x").unwrap_or(0.0);
    let delta_y = args.get_f64("delta_y").unwrap_or(300.0);
    let x = args.get_f64("x").unwrap_or(state.viewport_css_w * 0.5);
    let y = args.get_f64("y").unwrap_or(state.viewport_css_h * 0.5);

    ensure_attached(state)?;
    let t0 = Instant::now();
    let pre_seq = state
        .push_daemon
        .as_ref()
        .map(|d| d.current_seq())
        .unwrap_or(0);

    let scroll_y_before = {
        let rpc = state
            .cdp_rpc
            .as_mut()
            .ok_or_else(|| "CDP RPC client not connected".to_string())?;
        let y0 = crate::tools::cdp_eval_json(rpc, "window.scrollY || 0")
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        rpc.call(
            "Input.dispatchMouseEvent",
            obj([
                ("type", JsonValue::String("mouseWheel".to_string())),
                ("x", JsonValue::Number(x)),
                ("y", JsonValue::Number(y)),
                ("deltaX", JsonValue::Number(delta_x)),
                ("deltaY", JsonValue::Number(delta_y)),
            ]),
        )?;
        let y1 = crate::tools::cdp_eval_json(rpc, "window.scrollY || 0")
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(y0);
        // Fallback: unfocused pages may ignore CDP mouseWheel; apply deterministic window.scrollBy
        if (y1 - y0).abs() < 1.0 && (delta_x.abs() >= 1.0 || delta_y.abs() >= 1.0) {
            let _ = crate::tools::cdp_eval_json(
                rpc,
                &format!("window.scrollBy({delta_x}, {delta_y}); window.scrollY || 0"),
            );
        }
        y0
    };
    let _ = scroll_y_before;

    let visual_changed = if let Some(ref daemon) = state.push_daemon {
        daemon
            .wait_for_visual_change(pre_seq, Duration::from_millis(60))
            .map(|s| {
                state.last_push_seq = s.seq;
                s.has_pixel_change
            })
            .unwrap_or(false)
    } else {
        false
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(obj([
        ("dispatched", JsonValue::Bool(true)),
        ("aborted", JsonValue::Bool(false)),
        ("x", JsonValue::Number(x)),
        ("y", JsonValue::Number(y)),
        ("delta_x", JsonValue::Number(delta_x)),
        ("delta_y", JsonValue::Number(delta_y)),
        ("visual_changed", JsonValue::Bool(visual_changed)),
        ("latency_ms", JsonValue::Number(elapsed_ms)),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `h4_hotkey`: Dispatches keyboard shortcuts (`Ctrl+A`, `Enter`, `Escape`, `Tab`, etc.).
pub(crate) fn tool_hotkey(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let key_spec = args
        .get_str("key")
        .ok_or_else(|| "h4_hotkey requires 'key' argument".to_string())?;
    let (modifiers, key_name, vk) = parse_hotkey_spec(key_spec)?;

    ensure_attached(state)?;
    let t0 = Instant::now();
    dispatch_cdp_key(state, modifiers, &key_name, vk)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(obj([
        ("dispatched", JsonValue::Bool(true)),
        ("aborted", JsonValue::Bool(false)),
        ("key", JsonValue::String(key_name)),
        ("modifiers", JsonValue::Number(modifiers as f64)),
        ("latency_ms", JsonValue::Number(elapsed_ms)),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

/// `click_text` reflex op: observes the current viewport, finds the first visible element
/// whose label matches `text` (case-insensitive substring, with optional `role`, `exclude_text`,
/// and `min_y` filters), and executes an L3-verified `h4_atomic_click` on it in one step.
fn tool_click_text(state: &mut H4ServerState, args: &JsonValue) -> Result<JsonValue, String> {
    let needle = args
        .get_str("text")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "click_text step requires non-empty 'text'".to_string())?
        .to_ascii_lowercase();
    let role_filter = args
        .get_str("role")
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let exclude = args
        .get_str("exclude_text")
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let min_y = args.get_f64("min_y").unwrap_or(0.0);
    let max_elements = args.get_u64("max_elements").unwrap_or(200).clamp(10, 500);

    let obs = tool_observe(
        state,
        &obj([
            ("mode", JsonValue::String("full".to_string())),
            ("format", JsonValue::String("json".to_string())),
            ("viewport_only", JsonValue::Bool(true)),
            ("max_elements", JsonValue::Number(max_elements as f64)),
        ]),
    )?;
    let elements = obs
        .get("elements")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);

    let matched = elements.iter().find(|el| {
        let lbl = el.get_str("label").unwrap_or("").to_ascii_lowercase();
        if !lbl.contains(&needle) {
            return false;
        }
        if let Some(ref ex) = exclude {
            if lbl.contains(ex.as_str()) {
                return false;
            }
        }
        if let Some(ref rf) = role_filter {
            let r = el.get_str("role").unwrap_or("").to_ascii_lowercase();
            if &r != rf {
                return false;
            }
        }
        let y = el
            .get("bbox")
            .and_then(JsonValue::as_array)
            .and_then(|b| b.get(1))
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0);
        y >= min_y
    });

    let Some(target) = matched else {
        return Err(format!("click_text: no visible element matched '{needle}'"));
    };
    let ref_id = target
        .get_str("ref_id")
        .ok_or_else(|| "click_text: matched element missing ref_id".to_string())?;
    let verify_transition = args.get_bool("verify_transition").unwrap_or(false);
    tool_atomic_click(
        state,
        &obj([
            ("ref_id", JsonValue::String(ref_id.to_string())),
            ("verify_transition", JsonValue::Bool(verify_transition)),
        ]),
    )
}

/// `h4_execute_plan` (H5 Speculative Macro Reflex Engine):
/// Compiles and executes a multi-step action sequence locally under L1-L4 verification
/// without LLM roundtrips, interrupting immediately on TOCTOU abort, error, or optional no-op.
pub(crate) fn tool_execute_plan(
    state: &mut H4ServerState,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let steps = args
        .get("steps")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "h4_execute_plan requires a 'steps' array".to_string())?;
    if steps.is_empty() {
        return Err("h4_execute_plan 'steps' array must not be empty".to_string());
    }

    let abort_on_noop = args.get_bool("abort_on_noop").unwrap_or(false);
    let return_final_delta = args.get_bool("return_final_delta").unwrap_or(true);
    let t_plan = Instant::now();

    let mut step_results = Vec::with_capacity(steps.len());
    let mut completed_steps = 0usize;
    let mut interrupted_at: Option<usize> = None;
    let mut interrupt_reason: Option<String> = None;

    for (idx, step) in steps.iter().enumerate() {
        let op = step.get_str("op").unwrap_or("").trim().to_ascii_lowercase();
        let res = match op.as_str() {
            "click" => tool_atomic_click(state, step),
            "type" => tool_type(state, step),
            "select" => tool_select_option(state, step),
            "scroll" => tool_scroll(state, step),
            "hotkey" => tool_hotkey(state, step),
            "navigate" => tool_navigate(state, step),
            "wait_for" => tool_wait_for(state, step),
            "click_text" => tool_click_text(state, step),
            "await_visual_change" => {
                let timeout_ms = step.get_u64("timeout_ms").unwrap_or(150).min(2000);
                let changed = if let Some(ref daemon) = state.push_daemon {
                    let pre = state.last_push_seq.max(daemon.current_seq());
                    daemon
                        .wait_for_visual_change(pre, Duration::from_millis(timeout_ms))
                        .map(|s| {
                            state.last_push_seq = s.seq;
                            s.has_pixel_change
                        })
                        .unwrap_or(false)
                } else {
                    std::thread::sleep(Duration::from_millis(timeout_ms.min(60)));
                    false
                };
                Ok(obj([
                    ("op", JsonValue::String("await_visual_change".to_string())),
                    ("visual_changed", JsonValue::Bool(changed)),
                    ("aborted", JsonValue::Bool(false)),
                ]))
            }
            other => Err(format!("unknown reflex step op: '{other}'")),
        };

        match res {
            Ok(val) => {
                let aborted = val.get_bool("aborted") == Some(true);
                let is_noop = val
                    .get("transition")
                    .and_then(|t| t.get_bool("is_noop"))
                    .unwrap_or(false);
                step_results.push(obj([
                    ("step_index", JsonValue::Number(idx as f64)),
                    ("op", JsonValue::String(op)),
                    ("result", val.clone()),
                ]));
                if aborted {
                    interrupted_at = Some(idx);
                    interrupt_reason = Some(
                        val.get_str("abort_reason")
                            .unwrap_or("l3_aborted")
                            .to_string(),
                    );
                    break;
                }
                if abort_on_noop && is_noop {
                    interrupted_at = Some(idx);
                    interrupt_reason = Some("post_action_noop".to_string());
                    break;
                }
                completed_steps += 1;
            }
            Err(e) => {
                step_results.push(obj([
                    ("step_index", JsonValue::Number(idx as f64)),
                    ("op", JsonValue::String(op)),
                    ("error", JsonValue::String(e.clone())),
                ]));
                interrupted_at = Some(idx);
                interrupt_reason = Some(e);
                break;
            }
        }
    }

    let final_delta = if return_final_delta && state.attached {
        tool_observe(
            state,
            &obj([
                ("mode", JsonValue::String("delta".to_string())),
                ("format", JsonValue::String("compact".to_string())),
            ]),
        )
        .ok()
        .unwrap_or(JsonValue::Null)
    } else {
        JsonValue::Null
    };

    let total_ms = t_plan.elapsed().as_secs_f64() * 1000.0;
    Ok(obj([
        ("completed_all", JsonValue::Bool(interrupted_at.is_none())),
        ("completed_steps", JsonValue::Number(completed_steps as f64)),
        ("total_steps", JsonValue::Number(steps.len() as f64)),
        (
            "interrupted_at",
            interrupted_at
                .map(|i| JsonValue::Number(i as f64))
                .unwrap_or(JsonValue::Null),
        ),
        (
            "interrupt_reason",
            interrupt_reason
                .map(JsonValue::String)
                .unwrap_or(JsonValue::Null),
        ),
        ("step_results", JsonValue::Array(step_results)),
        ("final_delta", final_delta),
        ("total_latency_ms", JsonValue::Number(total_ms)),
        ("t_pv_tokens", JsonValue::Number(0.0)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotkey_parser_handles_modifiers_and_special_keys() {
        assert_eq!(
            parse_hotkey_spec("Ctrl+Shift+A").unwrap(),
            (2 | 8, "A".to_string(), 'A' as u32)
        );
        assert_eq!(
            parse_hotkey_spec("Enter").unwrap(),
            (0, "Enter".to_string(), 13)
        );
        assert_eq!(
            parse_hotkey_spec("Alt+Tab").unwrap(),
            (1, "Tab".to_string(), 9)
        );
        assert_eq!(
            parse_hotkey_spec("Ctrl++").unwrap(),
            (2, "+".to_string(), 0xBB)
        );
        assert!(parse_hotkey_spec("Ctrl+A+B").is_err());
        assert!(parse_hotkey_spec("   ").is_err());
    }

    #[test]
    fn execute_plan_validates_steps_and_interrupts_on_unknown_op() {
        let mut state = H4ServerState::new();
        assert!(tool_execute_plan(&mut state, &obj([])).is_err());

        let plan = obj([
            (
                "steps",
                JsonValue::Array(vec![
                    obj([
                        ("op", JsonValue::String("await_visual_change".to_string())),
                        ("timeout_ms", JsonValue::Number(5.0)),
                    ]),
                    obj([("op", JsonValue::String("invalid_op".to_string()))]),
                ]),
            ),
            ("return_final_delta", JsonValue::Bool(false)),
        ]);
        let out = tool_execute_plan(&mut state, &plan).unwrap();
        assert_eq!(out.get_bool("completed_all"), Some(false));
        assert_eq!(out.get_u64("completed_steps"), Some(1));
        assert_eq!(out.get_u64("interrupted_at"), Some(1));
        assert!(out
            .get_str("interrupt_reason")
            .unwrap_or("")
            .contains("unknown reflex step op"));
    }
}
