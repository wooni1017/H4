use std::io::Write;
use std::process::{Command, Stdio};

use h4_mcp::json::parse_json;

#[test]
fn stdio_binary_handles_mcp_handshake_notification_silence_and_stats() {
    let exe = env!("CARGO_BIN_EXE_h4-mcp");
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn h4-mcp binary");

    {
        let stdin = child.stdin.as_mut().expect("stdin piped");
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":2,"method":"ping"}}"#).unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":3,"method":"tools/list"}}"#).unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"h4_stats","arguments":{{}}}}}}"#
        )
        .unwrap();
        stdin.flush().unwrap();
    }

    let output = child.wait_with_output().expect("wait_with_output");
    assert!(
        output.status.success(),
        "h4-mcp exited with {:?}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout_str = String::from_utf8(output.stdout).expect("stdout must be utf-8");
    let lines: Vec<&str> = stdout_str.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        4,
        "expected exactly 4 JSON-RPC responses (no reply to notification), got {}: {:?}",
        lines.len(),
        lines
    );

    let r1 = parse_json(lines[0]).unwrap();
    assert_eq!(r1.get_i64("id"), Some(1));
    assert_eq!(
        r1.get("result").unwrap().get_str("protocolVersion"),
        Some("2024-11-05")
    );

    let r2 = parse_json(lines[1]).unwrap();
    assert_eq!(r2.get_i64("id"), Some(2));

    let r3 = parse_json(lines[2]).unwrap();
    assert_eq!(r3.get_i64("id"), Some(3));
    assert_eq!(
        r3.get("result")
            .unwrap()
            .get("tools")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        18
    );

    let r4 = parse_json(lines[3]).unwrap();
    assert_eq!(r4.get_i64("id"), Some(4));
    let text = r4
        .get("result")
        .unwrap()
        .get("content")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get_str("text")
        .unwrap();
    let stats = parse_json(text).unwrap();
    assert_eq!(stats.get_u64("perception_tokens_used"), Some(0));
    assert_eq!(stats.get_u64("observe_calls"), Some(0));
}
