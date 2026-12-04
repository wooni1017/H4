use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use crate::json::{obj, parse_json, JsonValue};

/// Discovers the CDP `ws://` debugger URL from `cdp_url` (`http://host:port` or `ws://...`).
pub fn discover_ws_url(
    cdp_url: &str,
    target_url_contains: Option<&str>,
    timeout: Duration,
) -> Result<String, String> {
    let trimmed = cdp_url.trim();
    if trimmed.starts_with("ws://") {
        return Ok(trimmed.to_string());
    }

    let (addr, host_header) = parse_http_host_port(trimmed)?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("failed to connect to CDP HTTP endpoint {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let _ = stream.set_nodelay(true);

    let req = format!(
        "GET /json/list HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("CDP /json/list write failed: {e}"))?;

    let body = read_http_response(&mut stream)?;
    let json = parse_json(&body).map_err(|e| format!("invalid /json/list JSON: {e}"))?;
    select_target_ws_url(&json, target_url_contains)
}

fn parse_http_host_port(url: &str) -> Result<(SocketAddr, String), String> {
    let trimmed = url.trim();
    let rest = trimmed.strip_prefix("http://").unwrap_or(trimmed);
    let host_port = rest.split('/').next().unwrap_or(rest).trim();
    if host_port.is_empty() {
        return Err(format!("invalid CDP HTTP address '{url}'"));
    }
    let normalized = if host_port.starts_with("localhost:") {
        host_port.replacen("localhost:", "127.0.0.1:", 1)
    } else if host_port == "localhost" {
        "127.0.0.1:9222".to_string()
    } else if !host_port.contains(':') {
        format!("{host_port}:9222")
    } else {
        host_port.to_string()
    };
    let addr: SocketAddr = normalized
        .parse()
        .map_err(|e| format!("invalid CDP HTTP address '{host_port}': {e}"))?;
    Ok((addr, host_port.to_string()))
}

fn parse_http_headers(header_bytes: &[u8]) -> Result<(Option<usize>, bool), String> {
    let headers_str = String::from_utf8_lossy(header_bytes);
    let mut content_length = None;
    let mut is_chunked = false;

    for line in headers_str.split("\r\n") {
        let lower = line.to_ascii_lowercase();
        if let Some(val) = lower.strip_prefix("content-length:") {
            let trimmed = val.trim();
            let len = trimmed
                .parse::<usize>()
                .map_err(|e| format!("invalid Content-Length header '{trimmed}': {e}"))?;
            content_length = Some(len);
        } else if let Some(val) = lower.strip_prefix("transfer-encoding:") {
            if val.contains("chunked") {
                is_chunked = true;
            }
        }
    }

    Ok((content_length, is_chunked))
}

fn chunked_body_complete(body_bytes: &[u8]) -> bool {
    let mut idx = 0usize;
    loop {
        let Some(line_end) = body_bytes[idx..].windows(2).position(|w| w == b"\r\n") else {
            return false;
        };
        let Ok(size_line) = std::str::from_utf8(&body_bytes[idx..idx + line_end]) else {
            return false;
        };
        let size_str = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_size) = usize::from_str_radix(size_str, 16) else {
            return false;
        };
        idx += line_end + 2;
        if chunk_size == 0 {
            return body_bytes[idx..].starts_with(b"\r\n");
        }
        if idx + chunk_size + 2 > body_bytes.len() {
            return false;
        }
        idx += chunk_size + 2;
    }
}

fn read_http_response(stream: &mut TcpStream) -> Result<String, String> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];

    let hdr_end = loop {
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if raw.len() > 64 * 1024 {
            return Err("CDP /json/list HTTP headers exceeded 64 KiB".to_string());
        }
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("CDP /json/list read failed: {e}"))?;
        if n == 0 {
            return Err("malformed HTTP response from CDP /json/list".to_string());
        }
        raw.extend_from_slice(&buf[..n]);
    };

    let (content_length, is_chunked) = parse_http_headers(&raw[..hdr_end - 4])?;

    if let Some(len) = content_length {
        let target_len = hdr_end + len;
        while raw.len() < target_len {
            let n = stream
                .read(&mut buf)
                .map_err(|e| format!("CDP /json/list read failed: {e}"))?;
            if n == 0 {
                return Err("truncated HTTP body from CDP /json/list".to_string());
            }
            raw.extend_from_slice(&buf[..n]);
        }
        return extract_http_body(&raw[..target_len]);
    }

    if is_chunked {
        while !chunked_body_complete(&raw[hdr_end..]) {
            let n = stream
                .read(&mut buf)
                .map_err(|e| format!("CDP /json/list read failed: {e}"))?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
        }
        return extract_http_body(&raw);
    }

    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("CDP /json/list read failed: {e}"))?;
    extract_http_body(&raw)
}

fn extract_http_body(raw: &[u8]) -> Result<String, String> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from CDP /json/list".to_string())?;
    let (_, is_chunked) = parse_http_headers(&raw[..sep])?;
    let body_bytes = &raw[sep + 4..];

    if is_chunked {
        let mut decoded = Vec::new();
        let mut idx = 0usize;
        while idx < body_bytes.len() {
            let line_end = body_bytes[idx..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or_else(|| "malformed chunked HTTP body".to_string())?;
            let size_str = std::str::from_utf8(&body_bytes[idx..idx + line_end])
                .map_err(|e| format!("invalid chunk size utf8: {e}"))?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let chunk_size = usize::from_str_radix(size_str, 16)
                .map_err(|e| format!("invalid chunk hex size '{size_str}': {e}"))?;
            idx += line_end + 2;
            if chunk_size == 0 {
                break;
            }
            if idx + chunk_size > body_bytes.len() {
                return Err("truncated HTTP chunk".to_string());
            }
            decoded.extend_from_slice(&body_bytes[idx..idx + chunk_size]);
            idx += chunk_size + 2;
        }
        return String::from_utf8(decoded).map_err(|e| format!("invalid utf8 body: {e}"));
    }

    Ok(String::from_utf8_lossy(body_bytes).into_owned())
}

pub fn select_target_ws_url(
    list_json: &JsonValue,
    target_url_contains: Option<&str>,
) -> Result<String, String> {
    let targets = list_json
        .as_array()
        .ok_or_else(|| "CDP /json/list did not return a JSON array".to_string())?;

    let filter = target_url_contains.filter(|s| !s.is_empty());

    if let Some(needle) = filter {
        for t in targets {
            let url = t.get_str("url").unwrap_or("");
            let ws = t.get_str("webSocketDebuggerUrl").unwrap_or("");
            let is_page = t.get_str("type") == Some("page");
            if is_page && url.contains(needle) && !ws.is_empty() {
                return Ok(ws.to_string());
            }
        }
        for t in targets {
            let url = t.get_str("url").unwrap_or("");
            let ws = t.get_str("webSocketDebuggerUrl").unwrap_or("");
            if url.contains(needle) && !ws.is_empty() {
                return Ok(ws.to_string());
            }
        }
        return Err(format!(
            "no CDP target matched target_url_contains='{needle}'"
        ));
    }

    for t in targets {
        if t.get_str("type") == Some("page") {
            if let Some(ws) = t.get_str("webSocketDebuggerUrl").filter(|s| !s.is_empty()) {
                return Ok(ws.to_string());
            }
        }
    }

    Err("no CDP 'page' target with webSocketDebuggerUrl found".to_string())
}

/// Synchronous RFC 6455 WebSocket JSON-RPC client for Chromium CDP.
pub struct CdpRpcClient {
    stream: TcpStream,
    next_id: u64,
    ws_url: String,
    timeout: Duration,
    last_dialog: Option<(String, String)>,
}

impl CdpRpcClient {
    /// Connects to a `ws://host:port/path` CDP WebSocket endpoint.
    pub fn connect_ws_url(ws_url: &str, timeout: Duration) -> Result<Self, String> {
        let stripped = ws_url
            .strip_prefix("ws://")
            .ok_or_else(|| format!("expected ws:// URL, got '{ws_url}'"))?;
        let (host_port, path) = match stripped.find('/') {
            Some(idx) => (&stripped[..idx], &stripped[idx..]),
            None => (stripped, "/"),
        };
        let normalized = if host_port.starts_with("localhost:") {
            host_port.replacen("localhost:", "127.0.0.1:", 1)
        } else {
            host_port.to_string()
        };
        let addr: SocketAddr = normalized
            .parse()
            .map_err(|e| format!("invalid CDP WS address '{host_port}': {e}"))?;

        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("failed to connect CDP WS {addr}: {e}"))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let _ = stream.set_nodelay(true);

        let handshake = format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host_port}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(handshake.as_bytes())
            .map_err(|e| format!("CDP WS handshake write failed: {e}"))?;

        let mut header_buf = Vec::with_capacity(1024);
        let mut byte = [0u8; 1];
        loop {
            stream
                .read_exact(&mut byte)
                .map_err(|e| format!("CDP WS handshake read failed: {e}"))?;
            header_buf.push(byte[0]);
            if header_buf.ends_with(b"\r\n\r\n") {
                break;
            }
            if header_buf.len() > 16 * 1024 {
                return Err("CDP WS handshake header exceeded 16 KiB".to_string());
            }
        }
        let header_str = String::from_utf8_lossy(&header_buf);
        if !header_str.contains("101") {
            return Err(format!("CDP WS upgrade rejected: {header_str}"));
        }

        Ok(Self {
            stream,
            next_id: 1,
            ws_url: ws_url.to_string(),
            timeout,
            last_dialog: None,
        })
    }

    /// Enables the CDP `Page` domain so Chromium attaches its `JavaScriptDialogManager`
    /// delegate (required for `Page.handleJavaScriptDialog` and `Page.javascriptDialogOpening`).
    pub fn enable_page_domain(&mut self) {
        let _ = self.call("Page.enable", obj([]));
    }

    pub fn take_last_dialog(&mut self) -> Option<(String, String)> {
        self.last_dialog.take()
    }

    /// Reconnects this CDP WebSocket using `new_ws_url` or the last known URL.
    pub fn reconnect(&mut self, new_ws_url: Option<&str>) -> Result<(), String> {
        let target = new_ws_url.unwrap_or(&self.ws_url).to_string();
        let fresh = Self::connect_ws_url(&target, self.timeout)?;
        self.stream = fresh.stream;
        self.next_id = fresh.next_id;
        self.ws_url = target;
        self.last_dialog = None;
        Ok(())
    }

    /// Returns `true` if a CDP error string indicates a dropped/broken WebSocket transport.
    pub fn is_transport_error(err: &str) -> bool {
        err.contains("CDP WS write")
            || err.contains("CDP WS flush")
            || err.contains("CDP WS frame")
            || err.contains("CDP WS 16-bit")
            || err.contains("CDP WS 64-bit")
            || err.contains("CDP WS payload")
            || err.contains("closed connection")
            || err.contains("10054")
            || err.contains("10053")
    }

    /// Sends a CDP JSON-RPC command and waits synchronously for the matching `"id"` response.
    pub fn call(&mut self, method: &str, params: JsonValue) -> Result<JsonValue, String> {
        self.call_with_session(method, params, None)
    }

    /// Sends a CDP JSON-RPC command optionally scoped to a flattened OOPIF `session_id`.
    pub fn call_with_session(
        &mut self,
        method: &str,
        params: JsonValue,
        session_id: Option<&str>,
    ) -> Result<JsonValue, String> {
        let id = self.next_id;
        self.next_id += 1;

        let mut fields = vec![
            ("id", JsonValue::Number(id as f64)),
            ("method", JsonValue::String(method.to_string())),
            ("params", params),
        ];
        if let Some(sid) = session_id {
            fields.push(("sessionId", JsonValue::String(sid.to_string())));
        }
        let req = obj(fields);
        self.write_ws_frame(0x81, req.to_json_string().as_bytes())?;

        loop {
            let text = self.read_ws_text_message()?;
            let msg = match parse_json(&text) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if msg.get_u64("id") != Some(id) {
                // Detect JS alert/confirm/prompt opening: Chromium blocks the in-flight
                // input/eval reply until `Page.handleJavaScriptDialog` is sent.
                if msg.get_str("method") == Some("Page.javascriptDialogOpening") {
                    let p = msg.get("params").cloned().unwrap_or(JsonValue::Null);
                    let dtype = p.get_str("type").unwrap_or("alert").to_string();
                    let dmsg = p.get_str("message").unwrap_or("").to_string();
                    self.last_dialog = Some((dtype.clone(), dmsg.clone()));
                    if method != "Page.handleJavaScriptDialog" {
                        return Ok(obj([
                            ("__h4_dialog_opened", JsonValue::Bool(true)),
                            ("dialog_type", JsonValue::String(dtype)),
                            ("dialog_message", JsonValue::String(dmsg)),
                        ]));
                    }
                }
                // Skip other asynchronous CDP events or unrelated responses.
                continue;
            }
            if let Some(err) = msg.get("error") {
                return Err(format!("CDP error on {method}: {}", err.to_json_string()));
            }
            return Ok(msg.get("result").cloned().unwrap_or(JsonValue::Null));
        }
    }

    fn write_ws_frame(&mut self, first_byte: u8, payload: &[u8]) -> Result<(), String> {
        let mut header = Vec::with_capacity(14);
        header.push(first_byte);
        let mask_key = [0x37u8, 0xFA, 0x21, 0x3D];
        if payload.len() < 126 {
            header.push(0x80 | (payload.len() as u8));
        } else if payload.len() <= u16::MAX as usize {
            header.push(0x80 | 126);
            header.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        } else {
            header.push(0x80 | 127);
            header.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        header.extend_from_slice(&mask_key);

        self.stream
            .write_all(&header)
            .map_err(|e| format!("CDP WS write header failed: {e}"))?;

        let mut masked = Vec::with_capacity(payload.len());
        for (i, b) in payload.iter().enumerate() {
            masked.push(b ^ mask_key[i & 3]);
        }
        self.stream
            .write_all(&masked)
            .map_err(|e| format!("CDP WS write payload failed: {e}"))?;
        self.stream
            .flush()
            .map_err(|e| format!("CDP WS flush failed: {e}"))?;
        Ok(())
    }

    fn read_ws_text_message(&mut self) -> Result<String, String> {
        let mut assembled = Vec::new();
        let mut reading_fragmented = false;

        loop {
            let mut hdr = [0u8; 2];
            self.stream
                .read_exact(&mut hdr)
                .map_err(|e| format!("CDP WS frame header read failed: {e}"))?;

            let fin = (hdr[0] & 0x80) != 0;
            let opcode = hdr[0] & 0x0F;
            let masked = (hdr[1] & 0x80) != 0;
            let len_code = hdr[1] & 0x7F;

            let payload_len: usize = if len_code < 126 {
                len_code as usize
            } else if len_code == 126 {
                let mut ext = [0u8; 2];
                self.stream
                    .read_exact(&mut ext)
                    .map_err(|e| format!("CDP WS 16-bit len read failed: {e}"))?;
                u16::from_be_bytes(ext) as usize
            } else {
                let mut ext = [0u8; 8];
                self.stream
                    .read_exact(&mut ext)
                    .map_err(|e| format!("CDP WS 64-bit len read failed: {e}"))?;
                u64::from_be_bytes(ext) as usize
            };

            let mask_key = if masked {
                let mut k = [0u8; 4];
                self.stream
                    .read_exact(&mut k)
                    .map_err(|e| format!("CDP WS mask key read failed: {e}"))?;
                Some(k)
            } else {
                None
            };

            let mut payload = vec![0u8; payload_len];
            if payload_len > 0 {
                self.stream
                    .read_exact(&mut payload)
                    .map_err(|e| format!("CDP WS payload read failed: {e}"))?;
            }
            if let Some(k) = mask_key {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= k[i & 3];
                }
            }

            match opcode {
                0x8 => {
                    return Err("CDP WS connection closed by peer".to_string());
                }
                0x9 => {
                    // Ping -> reply with Pong carrying the same payload
                    self.write_ws_frame(0x8A, &payload)?;
                }
                0xA => {
                    // Unsolicited Pong -> ignore
                }
                0x1 => {
                    assembled.clear();
                    assembled.extend_from_slice(&payload);
                    if fin {
                        return String::from_utf8(assembled)
                            .map_err(|e| format!("CDP WS invalid UTF-8 text: {e}"));
                    }
                    reading_fragmented = true;
                }
                0x0 => {
                    if !reading_fragmented {
                        continue;
                    }
                    assembled.extend_from_slice(&payload);
                    if fin {
                        return String::from_utf8(assembled)
                            .map_err(|e| format!("CDP WS invalid UTF-8 fragmented text: {e}"));
                    }
                }
                _ => {
                    // Ignore binary or reserved opcodes
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn selects_matching_or_first_page_target() {
        let list = parse_json(
            r#"[
                {"type":"background_page","url":"chrome-extension://abc","webSocketDebuggerUrl":"ws://127.0.0.1:9222/devtools/page/bg"},
                {"type":"page","url":"https://example.com/one","webSocketDebuggerUrl":"ws://127.0.0.1:9222/devtools/page/1"},
                {"type":"page","url":"https://example.com/canvas-lab","webSocketDebuggerUrl":"ws://127.0.0.1:9222/devtools/page/2"}
            ]"#,
        )
        .unwrap();

        assert_eq!(
            select_target_ws_url(&list, None).unwrap(),
            "ws://127.0.0.1:9222/devtools/page/1"
        );
        assert_eq!(
            select_target_ws_url(&list, Some("canvas-lab")).unwrap(),
            "ws://127.0.0.1:9222/devtools/page/2"
        );
        assert!(select_target_ws_url(&list, Some("nonexistent")).is_err());
    }

    fn send_server_frame(stream: &mut TcpStream, fin: bool, opcode: u8, payload: &[u8]) {
        let mut hdr = Vec::new();
        hdr.push((if fin { 0x80 } else { 0x00 }) | (opcode & 0x0F));
        if payload.len() < 126 {
            hdr.push(payload.len() as u8);
        } else {
            hdr.push(126);
            hdr.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        stream.write_all(&hdr).unwrap();
        stream.write_all(payload).unwrap();
        stream.flush().unwrap();
    }

    fn read_client_frame_opcode(stream: &mut TcpStream) -> u8 {
        let mut hdr = [0u8; 2];
        stream.read_exact(&mut hdr).unwrap();
        let opcode = hdr[0] & 0x0F;
        let masked = (hdr[1] & 0x80) != 0;
        let len_code = hdr[1] & 0x7F;
        let payload_len = if len_code < 126 {
            len_code as usize
        } else if len_code == 126 {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).unwrap();
            u16::from_be_bytes(ext) as usize
        } else {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).unwrap();
            u64::from_be_bytes(ext) as usize
        };
        if masked {
            let mut k = [0u8; 4];
            stream.read_exact(&mut k).unwrap();
        }
        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            stream.read_exact(&mut payload).unwrap();
        }
        opcode
    }

    #[test]
    fn ws_client_handles_fragmented_frames_ping_and_id_correlation() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            sock.write_all(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
            )
            .unwrap();

            // Read full client masked text frame
            assert_eq!(read_client_frame_opcode(&mut sock), 0x1);

            // 1. Send an async CDP event (no id)
            send_server_frame(&mut sock, true, 0x1, br#"{"method":"Page.loadEventFired"}"#);
            // 2. Send a Ping frame
            send_server_frame(&mut sock, true, 0x9, b"hi");
            // Read client Pong frame
            assert_eq!(read_client_frame_opcode(&mut sock), 0xA);

            // 3. Send fragmented text response for id=1
            send_server_frame(&mut sock, false, 0x1, br#"{"id":1,"result":"#);
            send_server_frame(&mut sock, true, 0x0, br#"{"ok":true}}"#);
        });

        let ws_url = format!("ws://{addr}/devtools/page/test");
        let mut client = CdpRpcClient::connect_ws_url(&ws_url, Duration::from_secs(2)).unwrap();
        let res = client.call("Runtime.evaluate", obj([])).unwrap();
        assert_eq!(res.get_bool("ok"), Some(true));
        server.join().unwrap();
    }

    #[test]
    fn discover_ws_url_returns_immediately_on_keepalive_content_length() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            let body = r#"[{"type":"page","url":"http://localhost:5173/","webSocketDebuggerUrl":"ws://127.0.0.1:9222/devtools/page/keepalive"}]"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).unwrap();
            sock.flush().unwrap();
            // Keep socket open without closing for 2 seconds to simulate Chromium DevTools HTTP/1.1 keep-alive
            thread::sleep(Duration::from_secs(2));
        });

        let start = std::time::Instant::now();
        let ws_url = discover_ws_url(&format!("http://{addr}/"), None, Duration::from_secs(5))
            .expect("discover_ws_url should succeed without waiting for EOF");
        let elapsed = start.elapsed();

        assert_eq!(ws_url, "ws://127.0.0.1:9222/devtools/page/keepalive");
        assert!(
            elapsed < Duration::from_millis(500),
            "discover_ws_url took too long ({elapsed:?}) on keep-alive socket"
        );
        server.join().unwrap();
    }

    #[test]
    fn discover_ws_url_returns_immediately_on_keepalive_chunked() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            let part1 = r#"[{"type":"page","url":"http://localhost:5173/","#;
            let part2 = r#""webSocketDebuggerUrl":"ws://127.0.0.1:9222/devtools/page/chunked"}]"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                part1.len(),
                part1,
                part2.len(),
                part2
            );
            sock.write_all(resp.as_bytes()).unwrap();
            sock.flush().unwrap();
            thread::sleep(Duration::from_secs(2));
        });

        let start = std::time::Instant::now();
        let ws_url = discover_ws_url(&format!("http://{addr}"), None, Duration::from_secs(5))
            .expect("discover_ws_url should succeed on chunked keep-alive");
        let elapsed = start.elapsed();

        assert_eq!(ws_url, "ws://127.0.0.1:9222/devtools/page/chunked");
        assert!(
            elapsed < Duration::from_millis(500),
            "discover_ws_url took too long ({elapsed:?}) on chunked keep-alive socket"
        );
        server.join().unwrap();
    }
}
