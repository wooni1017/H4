//! Chromium DevTools Protocol (CDP) structural tap.
//!
//! Combines `DOMSnapshot.captureSnapshot` (`includePaintOrder: true`) with a
//! `MutationObserver` delta stream to synchronize topmost paint-order DOM nodes
//! with OS compositor dirty rectangles at zero LLM token cost (`T_pv = 0`).

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use contracts::{ContractError, PaintOrderNode, RectI32};

/// Zero-allocation structural delta source synchronized with L1 dirty rects.
pub trait StructuralTapSource {
    /// Polls or applies structural deltas intersecting `dirty_rects`, writing
    /// affected nodes into `out_nodes` (reusing existing capacity).
    fn poll_mutated_nodes(
        &mut self,
        dirty_rects: &[RectI32],
        out_nodes: &mut Vec<PaintOrderNode>,
    ) -> Result<(), ContractError>;
}

/// MutationObserver delta kind streamed from the browser page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutationDeltaKind {
    Added(PaintOrderNode),
    Updated(PaintOrderNode),
    Removed { backend_node_id: u64 },
}

/// A single `MutationObserver` delta record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutationDelta {
    pub frame_id: u64,
    pub kind: MutationDeltaKind,
}

/// A simulated or captured CDP frame containing an optional full snapshot
/// (`DOMSnapshot.captureSnapshot`) and incremental `MutationObserver` deltas.
#[derive(Debug, Clone, Default)]
pub struct CdpFramePayload {
    pub snapshot_nodes: Option<Vec<PaintOrderNode>>,
    pub mutation_deltas: Vec<MutationDelta>,
}

/// Transport abstraction for real Chromium WebSocket CDP or deterministic simulation.
pub trait CdpTransport {
    /// Sends a JSON-RPC 2.0 CDP command and returns the raw JSON response if synchronous.
    fn send_command(&mut self, json_rpc: &str) -> Result<Option<String>, ContractError>;

    /// Non-blocking poll for incoming `DOMSnapshot` or `MutationObserver` payloads.
    fn poll_payload(&mut self) -> Result<Option<CdpFramePayload>, ContractError>;
}

/// Deterministic in-memory CDP transport for CI tests and offline replay.
pub struct MockCdpTransport {
    sent_commands: Vec<String>,
    payloads: VecDeque<CdpFramePayload>,
}

impl MockCdpTransport {
    /// Creates an empty mock CDP transport with pre-allocated queue capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            sent_commands: Vec::with_capacity(16),
            payloads: VecDeque::with_capacity(capacity),
        }
    }

    /// Enqueues a simulated CDP snapshot / mutation payload.
    pub fn push_payload(&mut self, payload: CdpFramePayload) {
        self.payloads.push_back(payload);
    }

    /// Returns all CDP JSON-RPC commands emitted by [`CdpClient`].
    pub fn sent_commands(&self) -> &[String] {
        &self.sent_commands
    }
}

impl CdpTransport for MockCdpTransport {
    fn send_command(&mut self, json_rpc: &str) -> Result<Option<String>, ContractError> {
        self.sent_commands.push(json_rpc.to_string());
        Ok(None)
    }

    fn poll_payload(&mut self) -> Result<Option<CdpFramePayload>, ContractError> {
        Ok(self.payloads.pop_front())
    }
}

/// Localhost Chromium DevTools Protocol transport over `std::net::TcpStream`
/// (RFC 6455 WebSocket framing).
pub struct TcpWebSocketCdpTransport {
    stream: TcpStream,
    read_buf: Vec<u8>,
    pending_bytes: Vec<u8>,
}

impl TcpWebSocketCdpTransport {
    /// Connects to a `ws://host:port/path` Chromium CDP WebSocket URL.
    pub fn connect_ws_url(ws_url: &str, timeout: Duration) -> Result<Self, ContractError> {
        let stripped = ws_url
            .strip_prefix("ws://")
            .ok_or_else(|| ContractError::InvalidConfig(format!("expected ws:// URL, got {ws_url}")))?;
        let (host_port, path) = match stripped.find('/') {
            Some(idx) => (&stripped[..idx], &stripped[idx..]),
            None => (stripped, "/"),
        };
        let normalized = if host_port.starts_with("localhost:") {
            host_port.replacen("localhost:", "127.0.0.1:", 1)
        } else {
            host_port.to_string()
        };
        let addr: SocketAddr = normalized.parse().map_err(|e| {
            ContractError::InvalidConfig(format!("invalid CDP socket address '{host_port}': {e}"))
        })?;
        Self::connect(addr, path, timeout)
    }

    /// Connects to a local Chromium CDP endpoint (e.g., `127.0.0.1:9222`) and
    /// performs the HTTP/1.1 WebSocket upgrade handshake for `ws_path`.
    pub fn connect(addr: SocketAddr, ws_path: &str, timeout: Duration) -> Result<Self, ContractError> {
        let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(|e| {
            ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("failed to connect to CDP endpoint {addr}: {e}"),
            }
        })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let _ = stream.set_nodelay(true);

        let handshake = format!(
            "GET {ws_path} HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(handshake.as_bytes())
            .map_err(|e| ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("CDP WebSocket handshake write failed: {e}"),
            })?;

        let mut resp = [0u8; 1024];
        let n = stream.read(&mut resp).map_err(|e| ContractError::RuntimeFailure {
            layer: "l1_tap::cdp",
            detail: format!("CDP WebSocket handshake read failed: {e}"),
        })?;
        let header = String::from_utf8_lossy(&resp[..n]);
        if !header.contains("101 Switching Protocols") {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: "CDP endpoint rejected WebSocket upgrade".to_string(),
            });
        }
        let _ = stream.set_nonblocking(true);

        Ok(Self {
            stream,
            read_buf: vec![0u8; 64 * 1024],
            pending_bytes: Vec::with_capacity(64 * 1024),
        })
    }

    fn write_ws_text_frame(&mut self, text: &str) -> Result<(), ContractError> {
        let payload = text.as_bytes();
        let mut header = Vec::with_capacity(14);
        header.push(0x81); // FIN + text frame
        let mask_key = [0x12u8, 0x34, 0x56, 0x78];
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
            .map_err(|e| ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("CDP WS frame header write failed: {e}"),
            })?;

        let mut masked = Vec::with_capacity(payload.len());
        for (i, b) in payload.iter().enumerate() {
            masked.push(b ^ mask_key[i & 3]);
        }
        self.stream
            .write_all(&masked)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("CDP WS frame payload write failed: {e}"),
            })?;
        Ok(())
    }

    fn try_pop_ws_text_frame(&mut self) -> Option<String> {
        loop {
            if self.pending_bytes.len() < 2 {
                return None;
            }
            let opcode = self.pending_bytes[0] & 0x0f;
            let len_byte = self.pending_bytes[1] & 0x7f;
            let (hdr_len, payload_len) = if len_byte < 126 {
                (2usize, len_byte as usize)
            } else if len_byte == 126 {
                if self.pending_bytes.len() < 4 {
                    return None;
                }
                (
                    4usize,
                    u16::from_be_bytes([self.pending_bytes[2], self.pending_bytes[3]]) as usize,
                )
            } else {
                if self.pending_bytes.len() < 10 {
                    return None;
                }
                let mut len_bytes = [0u8; 8];
                len_bytes.copy_from_slice(&self.pending_bytes[2..10]);
                (10usize, u64::from_be_bytes(len_bytes) as usize)
            };

            let total_len = hdr_len.saturating_add(payload_len);
            if self.pending_bytes.len() < total_len {
                return None;
            }

            let text = if opcode == 0x01 || opcode == 0x00 {
                Some(String::from_utf8_lossy(&self.pending_bytes[hdr_len..total_len]).into_owned())
            } else {
                None
            };
            self.pending_bytes.drain(..total_len);
            if let Some(t) = text {
                return Some(t);
            }
        }
    }
}

impl CdpTransport for TcpWebSocketCdpTransport {
    fn send_command(&mut self, json_rpc: &str) -> Result<Option<String>, ContractError> {
        self.write_ws_text_frame(json_rpc)?;
        Ok(None)
    }

    fn poll_payload(&mut self) -> Result<Option<CdpFramePayload>, ContractError> {
        loop {
            match self.stream.read(&mut self.read_buf) {
                Ok(0) => {
                    return Err(ContractError::RuntimeFailure {
                        layer: "l1_tap::cdp",
                        detail: "CDP WebSocket closed by peer".to_string(),
                    });
                }
                Ok(n) => {
                    self.pending_bytes.extend_from_slice(&self.read_buf[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => {
                    return Err(ContractError::RuntimeFailure {
                        layer: "l1_tap::cdp",
                        detail: format!("CDP WebSocket read error: {e}"),
                    });
                }
            }
        }

        while let Some(text) = self.try_pop_ws_text_frame() {
            if text.contains("documents") {
                let nodes = parse_dom_snapshot_json(&text)?;
                return Ok(Some(CdpFramePayload {
                    snapshot_nodes: Some(nodes),
                    mutation_deltas: Vec::new(),
                }));
            }
        }
        Ok(None)
    }
}

/// Chromium CDP client managing `DOMSnapshot.captureSnapshot(includePaintOrder: true)`
/// and `MutationObserver` delta streams.
pub struct CdpClient<T: CdpTransport> {
    transport: T,
    next_cmd_id: u64,
    cached_nodes: HashMap<u64, PaintOrderNode>,
    ordered_ids: Vec<u64>,
    dirty_node_ids: Vec<u64>,
}

impl<T: CdpTransport> CdpClient<T> {
    /// Creates a new CDP client over the given transport.
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            next_cmd_id: 1,
            cached_nodes: HashMap::with_capacity(512),
            ordered_ids: Vec::with_capacity(512),
            dirty_node_ids: Vec::with_capacity(128),
        }
    }

    /// Builds the `DOMSnapshot.captureSnapshot` JSON-RPC 2.0 command with
    /// `includePaintOrder: true`.
    pub fn build_capture_snapshot_command(&mut self) -> String {
        let id = self.next_cmd_id;
        self.next_cmd_id = self.next_cmd_id.saturating_add(1);
        format!(
            r#"{{"id":{id},"method":"DOMSnapshot.captureSnapshot","params":{{"computedStyles":["pointer-events"],"includePaintOrder":true,"includeDOMRects":true}}}}"#
        )
    }

    /// Builds the `Runtime.evaluate` command that installs a lightweight
    /// `MutationObserver` delta stream in the target document.
    pub fn build_mutation_observer_install_command(&mut self) -> String {
        let id = self.next_cmd_id;
        self.next_cmd_id = self.next_cmd_id.saturating_add(1);
        let js = "(()=>{if(window.__h4Obs)return;const o=new MutationObserver(ms=>{if(window.__h4_mutation_delta)window.__h4_mutation_delta(JSON.stringify(ms.length));});o.observe(document.documentElement,{subtree:true,childList:true,attributes:true});window.__h4Obs=o;})();";
        format!(
            r#"{{"id":{id},"method":"Runtime.evaluate","params":{{"expression":"{js}"}}}}"#
        )
    }

    /// Requests a `DOMSnapshot.captureSnapshot(includePaintOrder: true)` over the transport.
    pub fn request_paint_order_snapshot(&mut self) -> Result<(), ContractError> {
        let cmd = self.build_capture_snapshot_command();
        let _ = self.transport.send_command(&cmd)?;
        Ok(())
    }

    /// Installs the `MutationObserver` delta hook over the transport.
    pub fn install_mutation_observer(&mut self) -> Result<(), ContractError> {
        let cmd = self.build_mutation_observer_install_command();
        let _ = self.transport.send_command(&cmd)?;
        Ok(())
    }

    /// Returns a reference to the underlying transport.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Returns a mutable reference to the underlying transport.
    pub fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    fn apply_payload(&mut self, payload: CdpFramePayload) {
        self.dirty_node_ids.clear();

        if let Some(nodes) = payload.snapshot_nodes {
            self.cached_nodes.clear();
            self.ordered_ids.clear();
            for node in nodes {
                let id = node.backend_node_id;
                self.ordered_ids.push(id);
                self.dirty_node_ids.push(id);
                self.cached_nodes.insert(id, node);
            }
        }

        for delta in payload.mutation_deltas {
            match delta.kind {
                MutationDeltaKind::Added(node) | MutationDeltaKind::Updated(node) => {
                    let id = node.backend_node_id;
                    if !self.cached_nodes.contains_key(&id) {
                        self.ordered_ids.push(id);
                    }
                    self.cached_nodes.insert(id, node);
                    self.dirty_node_ids.push(id);
                }
                MutationDeltaKind::Removed { backend_node_id } => {
                    self.cached_nodes.remove(&backend_node_id);
                }
            }
        }
    }
}

impl<T: CdpTransport> StructuralTapSource for CdpClient<T> {
    fn poll_mutated_nodes(
        &mut self,
        dirty_rects: &[RectI32],
        out_nodes: &mut Vec<PaintOrderNode>,
    ) -> Result<(), ContractError> {
        out_nodes.clear();

        while let Some(payload) = self.transport.poll_payload()? {
            self.apply_payload(payload);
        }

        if dirty_rects.is_empty() {
            for id in &self.dirty_node_ids {
                if let Some(node) = self.cached_nodes.get(id) {
                    out_nodes.push(node.clone());
                }
            }
            return Ok(());
        }

        for id in &self.ordered_ids {
            if let Some(node) = self.cached_nodes.get(id) {
                if dirty_rects.iter().any(|dr| dr.intersects(&node.bounds)) {
                    out_nodes.push(node.clone());
                }
            }
        }

        // Preserve paint-order ascending/descending determinism (topmost first).
        out_nodes.sort_unstable_by(|a, b| b.paint_order.cmp(&a.paint_order));
        Ok(())
    }
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser for CDP `DOMSnapshot.captureSnapshot`
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        self.as_f64().map(|n| n.max(0.0) as u64)
    }

    fn as_i32(&self) -> Option<i32> {
        self.as_f64().map(|n| n.round() as i32)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, ContractError> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::cdp_json",
                detail: "unexpected end of JSON".to_string(),
            });
        }
        match self.bytes[self.pos] {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            c => Err(ContractError::RuntimeFailure {
                layer: "l1_tap::cdp_json",
                detail: format!("unexpected JSON byte 0x{c:02x}"),
            }),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), ContractError> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(ContractError::RuntimeFailure {
                layer: "l1_tap::cdp_json",
                detail: "invalid JSON literal".to_string(),
            })
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ContractError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::cdp_json",
                detail: "truncated \\uXXXX escape in JSON string".to_string(),
            });
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|e| {
            ContractError::RuntimeFailure {
                layer: "l1_tap::cdp_json",
                detail: format!("invalid UTF-8 in \\uXXXX escape: {e}"),
            }
        })?;
        let val = u16::from_str_radix(hex, 16).map_err(|e| ContractError::RuntimeFailure {
            layer: "l1_tap::cdp_json",
            detail: format!("invalid hex in \\uXXXX escape '{hex}': {e}"),
        })?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, ContractError> {
        self.pos += 1; // skip '"'
        let mut raw: Vec<u8> = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(raw).map_err(|e| ContractError::RuntimeFailure {
                    layer: "l1_tap::cdp_json",
                    detail: format!("invalid UTF-8 in JSON string: {e}"),
                });
            }
            if b == b'\\' && self.pos < self.bytes.len() {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => raw.push(b'"'),
                    b'\\' => raw.push(b'\\'),
                    b'/' => raw.push(b'/'),
                    b'b' => raw.push(0x08),
                    b'f' => raw.push(0x0C),
                    b'n' => raw.push(b'\n'),
                    b'r' => raw.push(b'\r'),
                    b't' => raw.push(b'\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code)
                            && self.pos + 2 <= self.bytes.len()
                            && self.bytes[self.pos] == b'\\'
                            && self.bytes[self.pos + 1] == b'u'
                        {
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER)
                            } else {
                                char::REPLACEMENT_CHARACTER
                            }
                        } else {
                            char::from_u32(code as u32).unwrap_or(char::REPLACEMENT_CHARACTER)
                        };
                        let mut buf = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    other => raw.push(other),
                }
            } else {
                raw.push(b);
            }
        }
        Err(ContractError::RuntimeFailure {
            layer: "l1_tap::cdp_json",
            detail: "unterminated JSON string".to_string(),
        })
    }

    fn parse_number(&mut self) -> Result<JsonVal, ContractError> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| {
            ContractError::RuntimeFailure {
                layer: "l1_tap::cdp_json",
                detail: format!("invalid UTF-8 number: {e}"),
            }
        })?;
        let val = s.parse::<f64>().map_err(|e| ContractError::RuntimeFailure {
            layer: "l1_tap::cdp_json",
            detail: format!("invalid number '{s}': {e}"),
        })?;
        Ok(JsonVal::Num(val))
    }

    fn parse_array(&mut self) -> Result<JsonVal, ContractError> {
        self.pos += 1; // skip '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::cdp_json",
                    detail: "unterminated JSON array".to_string(),
                });
            }
            if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(JsonVal::Arr(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, ContractError> {
        self.pos += 1; // skip '{'
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::cdp_json",
                    detail: "unterminated JSON object".to_string(),
                });
            }
            if self.bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(JsonVal::Obj(entries));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                return Err(ContractError::RuntimeFailure {
                    layer: "l1_tap::cdp_json",
                    detail: "expected ':' in JSON object".to_string(),
                });
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }
}

/// Parses a Chromium CDP `DOMSnapshot.captureSnapshot` (`includePaintOrder: true`)
/// JSON response into [`PaintOrderNode`] records.
pub fn parse_dom_snapshot_json(json: &str) -> Result<Vec<PaintOrderNode>, ContractError> {
    let root = JsonParser::new(json).parse_value()?;
    let payload = root.get("result").unwrap_or(&root);

    let strings: Vec<&str> = payload
        .get("strings")
        .and_then(JsonVal::as_array)
        .map(|arr| arr.iter().map(|v| v.as_str().unwrap_or("")).collect())
        .unwrap_or_default();

    let Some(documents) = payload.get("documents").and_then(JsonVal::as_array) else {
        return Ok(Vec::new());
    };
    let Some(doc) = documents.first() else {
        return Ok(Vec::new());
    };

    let nodes_obj = doc.get("nodes");
    let backend_ids = nodes_obj
        .and_then(|n| n.get("backendNodeId"))
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let node_names = nodes_obj
        .and_then(|n| n.get("nodeName"))
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let node_values = nodes_obj
        .and_then(|n| n.get("nodeValue"))
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);

    let Some(layout) = doc.get("layout") else {
        return Ok(Vec::new());
    };
    let node_indices = layout
        .get("nodeIndex")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let bounds_arr = layout
        .get("bounds")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let paint_orders = layout
        .get("paintOrders")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);
    let styles_arr = layout
        .get("styles")
        .and_then(JsonVal::as_array)
        .unwrap_or(&[]);

    let mut out = Vec::with_capacity(node_indices.len());
    for (i, idx_val) in node_indices.iter().enumerate() {
        let node_idx = idx_val.as_u64().unwrap_or(0) as usize;
        let backend_node_id = backend_ids
            .get(node_idx)
            .and_then(JsonVal::as_u64)
            .unwrap_or(node_idx as u64);

        let paint_order = paint_orders
            .get(i)
            .and_then(JsonVal::as_u64)
            .unwrap_or(i as u64) as u32;

        let rect_arr = bounds_arr
            .get(i)
            .and_then(JsonVal::as_array)
            .unwrap_or(&[]);
        let bounds = RectI32 {
            x: rect_arr.first().and_then(JsonVal::as_i32).unwrap_or(0),
            y: rect_arr.get(1).and_then(JsonVal::as_i32).unwrap_or(0),
            width: rect_arr.get(2).and_then(JsonVal::as_u64).unwrap_or(0) as u32,
            height: rect_arr.get(3).and_then(JsonVal::as_u64).unwrap_or(0) as u32,
        };

        let tag_str = node_names
            .get(node_idx)
            .and_then(JsonVal::as_u64)
            .and_then(|si| strings.get(si as usize).copied())
            .unwrap_or("UNKNOWN");
        let text_str = node_values
            .get(node_idx)
            .and_then(JsonVal::as_u64)
            .and_then(|si| strings.get(si as usize).copied())
            .unwrap_or("");

        let lower_tag = tag_str.to_ascii_lowercase();
        let interactive = matches!(
            lower_tag.as_str(),
            "button" | "a" | "input" | "select" | "textarea"
        );
        let pointer_events_none = styles_arr
            .get(i)
            .and_then(JsonVal::as_array)
            .and_then(|row| row.first())
            .and_then(JsonVal::as_f64)
            .and_then(|n| if n >= 0.0 { Some(n as usize) } else { None })
            .and_then(|si| strings.get(si).copied())
            .map(|s| s.trim().eq_ignore_ascii_case("none"))
            .unwrap_or(false);

        out.push(PaintOrderNode {
            backend_node_id,
            paint_order,
            bounds,
            role: lower_tag,
            accessible_name: text_str.to_string(),
            interactive,
            pointer_events_none,
            in_shadow_dom: false,
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_capture_snapshot_command_with_include_paint_order() {
        let mut client = CdpClient::new(MockCdpTransport::new(4));
        let cmd = client.build_capture_snapshot_command();
        assert!(cmd.contains(r#""method":"DOMSnapshot.captureSnapshot""#));
        assert!(cmd.contains(r#""includePaintOrder":true"#));
    }

    #[test]
    fn parses_cdp_dom_snapshot_with_paint_orders() {
        let raw = r#"{
            "id": 1,
            "result": {
                "strings": ["BUTTON", "Submit", "DIV", ""],
                "documents": [{
                    "nodes": {
                        "backendNodeId": [101, 102],
                        "nodeName": [0, 2],
                        "nodeValue": [1, 3]
                    },
                    "layout": {
                        "nodeIndex": [0, 1],
                        "bounds": [[10, 20, 120, 40], [0, 0, 1920, 1080]],
                        "paintOrders": [42, 10]
                    }
                }]
            }
        }"#;

        let nodes = parse_dom_snapshot_json(raw).unwrap();
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].backend_node_id, 101);
        assert_eq!(nodes[0].paint_order, 42);
        assert_eq!(nodes[0].role, "button");
        assert_eq!(nodes[0].accessible_name, "Submit");
        assert!(nodes[0].interactive);
        assert_eq!(
            nodes[0].bounds,
            RectI32 {
                x: 10,
                y: 20,
                width: 120,
                height: 40
            }
        );
    }

    #[test]
    fn parses_utf8_and_pointer_events_none_from_snapshot() {
        let raw = r#"{
            "id": 1,
            "result": {
                "strings": ["BUTTON", "•", "DIV", "", "none", "auto", "\u2022"],
                "documents": [{
                    "nodes": {
                        "backendNodeId": [201, 202, 203],
                        "nodeName": [0, 2, 0],
                        "nodeValue": [1, 3, 6]
                    },
                    "layout": {
                        "nodeIndex": [0, 1, 2],
                        "bounds": [[10, 20, 40, 40], [0, 0, 1920, 1080], [60, 20, 40, 40]],
                        "paintOrders": [10, 50, 11],
                        "styles": [[5], [4], [-1]]
                    }
                }]
            }
        }"#;

        let nodes = parse_dom_snapshot_json(raw).unwrap();
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].accessible_name, "•");
        assert!(!nodes[0].pointer_events_none);
        assert!(nodes[1].pointer_events_none);
        assert_eq!(nodes[2].accessible_name, "•");
        assert!(!nodes[2].pointer_events_none);
    }

    #[test]
    fn mutation_observer_deltas_update_and_filter_by_dirty_rect() {
        let mut transport = MockCdpTransport::new(4);
        transport.push_payload(CdpFramePayload {
            snapshot_nodes: Some(vec![
                PaintOrderNode {
                    backend_node_id: 1,
                    paint_order: 5,
                    bounds: RectI32 {
                        x: 10,
                        y: 10,
                        width: 100,
                        height: 40,
                    },
                    role: "button".to_string(),
                    accessible_name: "Save".to_string(),
                    interactive: true,
                    pointer_events_none: false,
                    in_shadow_dom: false,
                },
                PaintOrderNode {
                    backend_node_id: 2,
                    paint_order: 3,
                    bounds: RectI32 {
                        x: 900,
                        y: 900,
                        width: 50,
                        height: 20,
                    },
                    role: "link".to_string(),
                    accessible_name: "Help".to_string(),
                    interactive: true,
                    pointer_events_none: false,
                    in_shadow_dom: false,
                },
            ]),
            mutation_deltas: vec![MutationDelta {
                frame_id: 1,
                kind: MutationDeltaKind::Added(PaintOrderNode {
                    backend_node_id: 3,
                    paint_order: 99,
                    bounds: RectI32 {
                        x: 15,
                        y: 15,
                        width: 90,
                        height: 30,
                    },
                    role: "div".to_string(),
                    accessible_name: "".to_string(),
                    interactive: false,
                    pointer_events_none: true,
                    in_shadow_dom: true,
                }),
            }],
        });

        let mut client = CdpClient::new(transport);
        let dirty = [RectI32 {
            x: 0,
            y: 0,
            width: 200,
            height: 200,
        }];
        let mut out = Vec::with_capacity(16);
        client.poll_mutated_nodes(&dirty, &mut out).unwrap();

        assert_eq!(out.len(), 2);
        // Sorted topmost paint_order first.
        assert_eq!(out[0].backend_node_id, 3);
        assert_eq!(out[1].backend_node_id, 1);
    }
}
