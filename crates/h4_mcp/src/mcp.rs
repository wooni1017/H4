use std::io::{BufRead, BufReader, BufWriter, Read, Write};

use crate::json::{obj, parse_json, JsonValue};
use crate::state::H4ServerState;
use crate::tools::call_tool;

pub fn run_stdio_server<R: Read, W: Write>(reader: R, writer: W, state: &mut H4ServerState) -> std::io::Result<()> {
    let mut buf_in = BufReader::new(reader);
    let mut buf_out = BufWriter::new(writer);
    let mut raw_line = Vec::new();

    loop {
        raw_line.clear();
        let n = buf_in.read_until(b'\n', &mut raw_line)?;
        if n == 0 {
            break;
        }
        let line = match std::str::from_utf8(&raw_line) {
            Ok(s) => s,
            Err(e) => {
                let resp = jsonrpc_error(
                    JsonValue::Null,
                    -32700,
                    &format!("Parse error: invalid UTF-8: {e}"),
                );
                writeln!(buf_out, "{}", resp.to_json_string())?;
                buf_out.flush()?;
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(resp) = handle_jsonrpc_line(state, trimmed) {
            writeln!(buf_out, "{}", resp.to_json_string())?;
            buf_out.flush()?;
        }
    }
    Ok(())
}

/// Processes a single newline-delimited JSON-RPC 2.0 message.
/// Returns `None` for notifications (messages without `"id"` or with `"id": null`).
pub fn handle_jsonrpc_line(state: &mut H4ServerState, line: &str) -> Option<JsonValue> {
    let req = match parse_json(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_error(JsonValue::Null, -32700, &format!("Parse error: {e}")));
        }
    };

    if !matches!(req, JsonValue::Object(_)) {
        return Some(jsonrpc_error(
            JsonValue::Null,
            -32600,
            "Invalid Request: expected JSON object",
        ));
    }

    let id_opt = req.get("id").filter(|v| !v.is_null()).cloned();
    let method = match req.get_str("method") {
        Some(m) => m,
        None => {
            let id = id_opt.unwrap_or(JsonValue::Null);
            return Some(jsonrpc_error(id, -32600, "Invalid Request: missing method"));
        }
    };

    // Notifications (no id) MUST NOT receive a response.
    let id = match id_opt {
        Some(id) => id,
        None => {
            if method == "notifications/initialized" {
                eprintln!("[h4-mcp] client initialized");
            }
            return None;
        }
    };

    let params = req.get("params").cloned().unwrap_or_else(|| obj([]));

    let resp = match method {
        "initialize" => {
            let proto = params
                .get_str("protocolVersion")
                .filter(|s| !s.is_empty())
                .unwrap_or("2024-11-05")
                .to_string();
            jsonrpc_ok(
                id,
                obj([
                    ("protocolVersion", JsonValue::String(proto)),
                    ("capabilities", obj([("tools", obj([]))])),
                    (
                        "serverInfo",
                        obj([
                            ("name", JsonValue::String("h4-mcp".to_string())),
                            ("version", JsonValue::String("0.1.0".to_string())),
                        ]),
                    ),
                ]),
            )
        }
        "ping" => jsonrpc_ok(id, obj([])),
        "tools/list" => jsonrpc_ok(id, obj([("tools", tools_list_json())])),
        "tools/call" => {
            let tool_name = params.get_str("name").unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| obj([]));
            if tool_name.is_empty() {
                jsonrpc_error(id, -32602, "Invalid params: missing tool name")
            } else {
                let out = call_tool(state, tool_name, &args);
                jsonrpc_ok(
                    id,
                    obj([
                        ("content", JsonValue::Array(out.content)),
                        ("isError", JsonValue::Bool(out.is_error)),
                    ]),
                )
            }
        }
        other => jsonrpc_error(id, -32601, &format!("Method not found: {other}")),
    };

    Some(resp)
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> JsonValue {
    obj([
        ("jsonrpc", JsonValue::String("2.0".to_string())),
        ("id", id),
        ("result", result),
    ])
}

fn jsonrpc_error(id: JsonValue, code: i64, message: &str) -> JsonValue {
    obj([
        ("jsonrpc", JsonValue::String("2.0".to_string())),
        ("id", id),
        (
            "error",
            obj([
                ("code", JsonValue::Number(code as f64)),
                ("message", JsonValue::String(message.to_string())),
            ]),
        ),
    ])
}

fn tool_def(name: &str, description: &str, properties: JsonValue, required: &[&str]) -> JsonValue {
    obj([
        ("name", JsonValue::String(name.to_string())),
        ("description", JsonValue::String(description.to_string())),
        (
            "inputSchema",
            obj([
                ("type", JsonValue::String("object".to_string())),
                ("properties", properties),
                (
                    "required",
                    JsonValue::Array(
                        required
                            .iter()
                            .map(|s| JsonValue::String((*s).to_string()))
                            .collect(),
                    ),
                ),
            ]),
        ),
    ])
}

fn prop(ty: &str, description: &str) -> JsonValue {
    obj([
        ("type", JsonValue::String(ty.to_string())),
        ("description", JsonValue::String(description.to_string())),
    ])
}

pub fn tools_list_json() -> JsonValue {
    JsonValue::Array(vec![
        tool_def(
            "h4_attach",
            "Attach to live Chromium CDP and initialize DXGI 1.2 + L4 ONNX Runtime.",
            obj([
                ("cdp_url", prop("string", "CDP HTTP or WebSocket URL (default http://127.0.0.1:9222)")),
                ("models_dir", prop("string", "Directory containing ONNX models and onnxruntime.dll")),
                ("target_url_contains", prop("string", "Optional substring to select matching CDP page target")),
            ]),
            &[],
        ),
        tool_def(
            "h4_observe",
            "Observe live page DOM, DXGI frame, L2 state cache fingerprint, and L4 canvas detections (0 LLM tokens).",
            obj([
                ("mode", prop("string", "Observation mode: 'delta' (default) or 'full'")),
                ("format", prop("string", "Output format: 'json' (default) or 'compact' (high-density DSL cutting tokens ~65%)")),
                ("include_canvas", prop("boolean", "Run L4 ONNX detection+OCR on <canvas> regions (default true)")),
                ("viewport_only", prop("boolean", "Clip observed DOM elements to the active viewport (default true)")),
                ("max_elements", prop("number", "Maximum interactive elements to return (default 150, max 500)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_atomic_click",
            "Execute L3 TOCTOU SSIM + Z-order occlusion gate and dispatch atomic CDP click if safe.",
            obj([
                ("ref_id", prop("string", "Observed ref_id (e.g. 'r1') or numeric backend_node_id")),
                ("x", prop("number", "Optional explicit CSS X coordinate")),
                ("y", prop("number", "Optional explicit CSS Y coordinate")),
                ("preserve_coordinates", prop("boolean", "Preserve explicit (x, y) coordinates without snapping to enclosing node centroid (default false; automatic when ref_id is omitted)")),
                ("expected_label", prop("string", "Optional expected accessible label")),
                ("verify_transition", prop("boolean", "Verify post-click transition via L4 (default true)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_select_option",
            "Select an option in a native <select> element (supports Shadow DOM) after L3 TOCTOU + Z-order verification.",
            obj([
                ("ref_id", prop("string", "Observed ref_id (e.g. 'r1') or numeric backend_node_id of the <select>")),
                ("selector", prop("string", "Optional CSS selector (pierces open Shadow DOM) to locate the <select>")),
                ("value", prop("string", "Option value attribute to select")),
                ("label", prop("string", "Option visible text/label to select")),
                ("verify_transition", prop("boolean", "Verify post-selection transition via L4 (default true)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_type",
            "Focus a target through the L3 TOCTOU + Z-order gate and type text via CDP Input.insertText.",
            obj([
                ("ref_id", prop("string", "Optional observed ref_id or backend_node_id to focus before typing")),
                ("x", prop("number", "Optional explicit CSS X coordinate to focus")),
                ("y", prop("number", "Optional explicit CSS Y coordinate to focus")),
                ("text", prop("string", "Text to insert")),
                ("clear", prop("boolean", "Select-all and clear existing text before typing (default false)")),
                ("submit", prop("boolean", "Press Enter after typing (default false)")),
                ("expected_label", prop("string", "Optional expected accessible label")),
            ]),
            &["text"],
        ),
        tool_def(
            "h4_scroll",
            "Dispatch a mouseWheel scroll event and await visual update via the async push daemon.",
            obj([
                ("delta_x", prop("number", "Horizontal scroll delta in pixels (default 0)")),
                ("delta_y", prop("number", "Vertical scroll delta in pixels (default 300)")),
                ("x", prop("number", "Optional CSS X scroll anchor (default viewport center)")),
                ("y", prop("number", "Optional CSS Y scroll anchor (default viewport center)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_hotkey",
            "Dispatch a keyboard shortcut (e.g. 'Ctrl+A', 'Enter', 'Escape', 'Shift+Tab').",
            obj([
                ("key", prop("string", "Key or chord specification (e.g. 'Ctrl+A', 'Enter', 'Escape')")),
            ]),
            &["key"],
        ),
        tool_def(
            "h4_execute_plan",
            "H5 Speculative Macro Reflex Engine: execute a multi-step intent plan locally under L1-L4 verification with zero LLM roundtrips, interrupting only on TOCTOU abort or error.",
            obj([
                ("steps", prop("array", "Ordered list of step objects ({op: 'click'|'type'|'select'|'scroll'|'hotkey'|'await_visual_change', ...})")),
                ("abort_on_noop", prop("boolean", "Interrupt plan if a verified step produces a visual no-op (default false)")),
                ("return_final_delta", prop("boolean", "Return compact L2 delta observation at completion/interrupt (default true)")),
            ]),
            &["steps"],
        ),
        tool_def(
            "h4_navigate",
            "Navigate to a URL or execute browser history actions ('goto', 'back', 'forward', 'reload') and reset L2 delta cache.",
            obj([
                ("url", prop("string", "Target URL when action='goto'")),
                ("action", prop("string", "Navigation action: 'goto' (default), 'back', 'forward', or 'reload'")),
                ("timeout_ms", prop("number", "Max milliseconds to wait for document.readyState==='complete' (default 5000)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_tabs",
            "List, switch, open ('new'), or close Chromium tabs and rebind the active CDP session.",
            obj([
                ("action", prop("string", "'list' (default), 'switch', 'new', or 'close'")),
                ("target_id", prop("string", "Tab target ID for 'switch' or 'close'")),
                ("url", prop("string", "Optional URL when action='new'")),
            ]),
            &[],
        ),
        tool_def(
            "h4_hover",
            "Move pointer over a target ref_id or (x, y) to reveal hover dropdowns or tooltips.",
            obj([
                ("ref_id", prop("string", "Observed ref_id or backend_node_id")),
                ("x", prop("number", "Optional explicit CSS X coordinate")),
                ("y", prop("number", "Optional explicit CSS Y coordinate")),
            ]),
            &[],
        ),
        tool_def(
            "h4_wait_for",
            "Wait for dynamic SPA text or a visible CSS selector to appear on the page.",
            obj([
                ("text", prop("string", "Substring expected to appear in document.body.innerText")),
                ("selector", prop("string", "CSS selector expected to become visible")),
                ("timeout_ms", prop("number", "Max wait milliseconds (default 3000)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_read_text",
            "Extract normalized readable text (articles, prices, tables, alerts) from the page or a CSS selector.",
            obj([
                ("selector", prop("string", "Optional CSS selector (defaults to main or body)")),
                ("max_chars", prop("number", "Max characters to return (default 3000, max 20000)")),
            ]),
            &[],
        ),
        tool_def(
            "h4_handle_dialog",
            "Accept or dismiss an open JavaScript alert/confirm/prompt dialog.",
            obj([
                ("accept", prop("boolean", "True to accept/OK, false to cancel/dismiss (default true)")),
                ("prompt_text", prop("string", "Optional text to enter for prompt() dialogs")),
            ]),
            &[],
        ),
        tool_def(
            "h4_upload_file",
            "Attach local file(s) to an <input type='file'> directly via CDP DOM.setFileInputFiles without OS dialog.",
            obj([
                ("selector", prop("string", "CSS selector for the file input (default 'input[type=\"file\"]')")),
                ("files", prop("array", "List of absolute local file paths to attach")),
            ]),
            &["files"],
        ),
        tool_def(
            "h4_verify_transition",
            "Compare pre/post ROI via local L2 + L4 verifier without cloud VLM calls.",
            obj([
                ("before_fingerprint", prop("object", "Optional prior StateFingerprint4")),
                ("roi", prop("array", "Optional CSS [x, y, w, h] region of interest")),
            ]),
            &[],
        ),
        tool_def(
            "h4_escalate_screenshot",
            "Explicit fallback: capture PNG screenshot via CDP Page.captureScreenshot.",
            obj([
                ("reason", prop("string", "Reason for visual escalation")),
                ("roi", prop("array", "Optional CSS [x, y, w, h] clip region")),
            ]),
            &["reason"],
        ),
        tool_def(
            "h4_stats",
            "Return zero-token perception telemetry, L2 hit rate, L3 aborts prevented, and latency quantiles.",
            obj([]),
            &[],
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_protocol_initialize_notification_silence_and_tools_list() {
        let mut state = H4ServerState::new();

        // 1. initialize
        let init_resp = handle_jsonrpc_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        )
        .expect("initialize must respond");
        assert_eq!(init_resp.get_i64("id"), Some(1));
        assert_eq!(
            init_resp.get("result").unwrap().get_str("protocolVersion"),
            Some("2024-11-05")
        );

        // 2. notifications/initialized -> MUST NOT reply
        assert!(handle_jsonrpc_line(
            &mut state,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
        )
        .is_none());

        // 3. ping
        let ping_resp =
            handle_jsonrpc_line(&mut state, r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#)
                .expect("ping must respond");
        assert_eq!(ping_resp.get_i64("id"), Some(2));

        // 4. tools/list
        let list_resp = handle_jsonrpc_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
        )
        .expect("tools/list must respond");
        let tools = list_resp
            .get("result")
            .unwrap()
            .get("tools")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(tools.len(), 18);
        let names: Vec<&str> = tools.iter().filter_map(|t| t.get_str("name")).collect();
        assert_eq!(
            names,
            vec![
                "h4_attach",
                "h4_observe",
                "h4_atomic_click",
                "h4_select_option",
                "h4_type",
                "h4_scroll",
                "h4_hotkey",
                "h4_execute_plan",
                "h4_navigate",
                "h4_tabs",
                "h4_hover",
                "h4_wait_for",
                "h4_read_text",
                "h4_handle_dialog",
                "h4_upload_file",
                "h4_verify_transition",
                "h4_escalate_screenshot",
                "h4_stats",
            ]
        );

        let click_props = tools[2]
            .get("inputSchema")
            .unwrap()
            .get("properties")
            .unwrap();
        assert!(click_props.get("preserve_coordinates").is_some());

        let select_props = tools[3]
            .get("inputSchema")
            .unwrap()
            .get("properties")
            .unwrap();
        for key in ["ref_id", "selector", "value", "label", "verify_transition"] {
            assert!(
                select_props.get(key).is_some(),
                "h4_select_option missing property {key}"
            );
        }
    }

    #[test]
    fn mcp_select_option_validates_missing_arguments() {
        let mut state = H4ServerState::new();

        let missing_target = handle_jsonrpc_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"h4_select_option","arguments":{"value":"opt1"}}}"#,
        )
        .expect("tools/call must respond");
        assert_eq!(
            missing_target.get("result").unwrap().get_bool("isError"),
            Some(true)
        );

        let missing_option = handle_jsonrpc_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"h4_select_option","arguments":{"selector":"select#country"}}}"#,
        )
        .expect("tools/call must respond");
        assert_eq!(
            missing_option.get("result").unwrap().get_bool("isError"),
            Some(true)
        );
    }
}
