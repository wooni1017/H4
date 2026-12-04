//! L1 Subframe Damage & Structural Tap (`crates/l1_tap`).
//!
//! Implements `contracts::CompositorTap` by fusing:
//! - OS compositor dirty rectangles (`DxgiOutputDuplicationTap`, `MacOsScreenCaptureKitTap`, `MockDamageFeeder`)
//! - Chromium CDP structural tap (`DOMSnapshot.captureSnapshot` with `includePaintOrder: true` + `MutationObserver` deltas)
//! - Zero-allocation monotonic hardware telemetry into `contracts::LockFreeLatencyRing`

pub mod cdp;
pub mod clock;
pub mod native_os;
pub mod os_damage;
pub mod window_capture;

use std::sync::Arc;

use contracts::{
    sample_flags, AccessibilityCoverage, CompositorTap, ContractError, DirtyRectEvent,
    LatencySample, LockFreeLatencyRing, PaintOrderNode, RectI32, DEFAULT_DIRTY_THROTTLE_RATIO,
};

pub use cdp::{
    parse_dom_snapshot_json, CdpClient, CdpFramePayload, CdpTransport, MockCdpTransport,
    MutationDelta, MutationDeltaKind, StructuralTapSource, TcpWebSocketCdpTransport,
};
pub use clock::{MonotonicClock, MonotonicClockSource};
pub use os_damage::{
    DxgiOutputDuplicationTap, MacOsScreenCaptureKitTap, MockDamageFeeder, MockDamageFrame,
    OsDamageFrameMeta, OsDamageSource, ScreenCaptureKitFrame, Win32Rect,
};
pub use native_os::{
    dispatch_native_click, dispatch_native_scroll, dispatch_native_text,
    enumerate_native_paint_nodes, is_interactive_win32_class, NativeControlInfo,
};
pub use window_capture::{
    compute_tile_dirty_rects, AsyncPushCaptureDaemon, CapturedFrameSnapshot,
    WindowScopedCaptureTap, DIRTY_TILE_PX,
};

/// L1 Subframe Damage & Structural Tap orchestrator.
///
/// Pre-allocates internal scratch buffers at construction so steady-state
/// `poll_damage` execution incurs zero internal scratch reallocations, zero
/// disk I/O, and zero stdout/stderr flushes.
pub struct L1CompositorTap<O, S, C = MonotonicClock>
where
    O: OsDamageSource,
    S: StructuralTapSource,
    C: MonotonicClockSource,
{
    os_source: O,
    structural_source: S,
    clock: C,
    latency_ring: Arc<LockFreeLatencyRing>,
    dirty_rect_scratch: Vec<RectI32>,
    node_scratch: Vec<PaintOrderNode>,
}

impl<O, S> L1CompositorTap<O, S, MonotonicClock>
where
    O: OsDamageSource,
    S: StructuralTapSource,
{
    /// Creates an [`L1CompositorTap`] backed by the hardware [`MonotonicClock`].
    pub fn new(
        os_source: O,
        structural_source: S,
        latency_ring: Arc<LockFreeLatencyRing>,
    ) -> Self {
        Self::with_clock(os_source, structural_source, MonotonicClock::new(), latency_ring)
    }
}

impl<O, S, C> L1CompositorTap<O, S, C>
where
    O: OsDamageSource,
    S: StructuralTapSource,
    C: MonotonicClockSource,
{
    /// Creates an [`L1CompositorTap`] with an explicit [`MonotonicClockSource`].
    pub fn with_clock(
        os_source: O,
        structural_source: S,
        clock: C,
        latency_ring: Arc<LockFreeLatencyRing>,
    ) -> Self {
        Self {
            os_source,
            structural_source,
            clock,
            latency_ring,
            dirty_rect_scratch: Vec::with_capacity(256),
            node_scratch: Vec::with_capacity(512),
        }
    }

    /// Returns a shared handle to the lock-free telemetry ring buffer.
    #[inline]
    pub fn latency_ring(&self) -> &Arc<LockFreeLatencyRing> {
        &self.latency_ring
    }

    /// Returns a mutable reference to the OS damage source.
    #[inline]
    pub fn os_source_mut(&mut self) -> &mut O {
        &mut self.os_source
    }

    /// Returns a mutable reference to the structural tap source.
    #[inline]
    pub fn structural_source_mut(&mut self) -> &mut S {
        &mut self.structural_source
    }
}

impl<O, S, C> CompositorTap for L1CompositorTap<O, S, C>
where
    O: OsDamageSource,
    S: StructuralTapSource,
    C: MonotonicClockSource,
{
    fn poll_damage(&mut self) -> Result<Option<DirtyRectEvent>, ContractError> {
        let t_capture_ns = self.clock.now_ns();

        let Some(meta) = self.os_source.poll_dirty_rects(&mut self.dirty_rect_scratch)? else {
            return Ok(None);
        };

        self.structural_source
            .poll_mutated_nodes(&self.dirty_rect_scratch, &mut self.node_scratch)?;

        let coverage = meta
            .coverage_hint
            .unwrap_or_else(|| classify_coverage(&self.node_scratch));

        let event = DirtyRectEvent {
            frame_id: meta.frame_id,
            monotonic_ns: t_capture_ns,
            viewport_width: meta.viewport_width,
            viewport_height: meta.viewport_height,
            dpi_scale_pct: meta.dpi_scale_pct,
            dirty_rects: self.dirty_rect_scratch.clone(),
            coverage,
            mutated_nodes: self.node_scratch.clone(),
        };

        let ratio = event.dirty_area_ratio();
        let dirty_area_bps = event.dirty_area_bps();
        let flags = if ratio > DEFAULT_DIRTY_THROTTLE_RATIO {
            sample_flags::H4A_THROTTLED
        } else {
            0
        };

        let t_l1_done_ns = self.clock.now_ns();
        let sample = LatencySample {
            frame_id: meta.frame_id,
            t_capture_ns,
            t_l1_done_ns,
            t_l2_l3_done_ns: t_l1_done_ns,
            t_l4_done_ns: t_l1_done_ns,
            dirty_area_bps,
            flags,
            _reserved: 0,
        };

        // Lock-free SPSC push: zero heap allocations, zero I/O, never blocks hot path.
        let _ = self.latency_ring.try_push(sample);

        Ok(Some(event))
    }
}

#[inline]
fn classify_coverage(nodes: &[PaintOrderNode]) -> AccessibilityCoverage {
    if nodes.is_empty() {
        return AccessibilityCoverage::MissingOrCanvas;
    }

    let mut has_canvas_only = true;
    let mut all_labeled = true;

    for node in nodes {
        let is_canvas = node.role.eq_ignore_ascii_case("canvas");
        if !is_canvas {
            has_canvas_only = false;
        }
        if node.interactive && (node.role.is_empty() || node.accessible_name.is_empty()) {
            all_labeled = false;
        }
    }

    if has_canvas_only {
        AccessibilityCoverage::MissingOrCanvas
    } else if all_labeled {
        AccessibilityCoverage::Full
    } else {
        AccessibilityCoverage::Partial
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct SteppingClock {
        tick: AtomicU64,
        step_ns: u64,
    }

    impl SteppingClock {
        fn new(start_ns: u64, step_ns: u64) -> Self {
            Self {
                tick: AtomicU64::new(start_ns),
                step_ns,
            }
        }
    }

    impl MonotonicClockSource for SteppingClock {
        fn now_ns(&self) -> u64 {
            self.tick.fetch_add(self.step_ns, Ordering::Relaxed)
        }
    }

    #[test]
    fn poll_damage_fuses_dirty_rects_cdp_and_records_telemetry() {
        let ring = Arc::new(LockFreeLatencyRing::new(16).unwrap());
        let os = MockDamageFeeder::from_frames([MockDamageFrame {
            frame_id: 7,
            viewport_width: 1000,
            viewport_height: 1000,
            dpi_scale_pct: 150,
            dirty_rects: vec![RectI32 {
                x: 50,
                y: 50,
                width: 100,
                height: 100,
            }],
            coverage_hint: None,
        }]);

        let mut cdp_transport = MockCdpTransport::new(4);
        cdp_transport.push_payload(CdpFramePayload {
            snapshot_nodes: Some(vec![PaintOrderNode {
                backend_node_id: 42,
                paint_order: 12,
                bounds: RectI32 {
                    x: 60,
                    y: 60,
                    width: 80,
                    height: 30,
                },
                role: "button".to_string(),
                accessible_name: "Confirm".to_string(),
                interactive: true,
                pointer_events_none: false,
                in_shadow_dom: false,
            }]),
            mutation_deltas: Vec::new(),
        });

        let mut tap = L1CompositorTap::with_clock(
            os,
            CdpClient::new(cdp_transport),
            SteppingClock::new(1_000_000, 250_000),
            Arc::clone(&ring),
        );

        let event = tap.poll_damage().unwrap().expect("expected damage event");
        assert_eq!(event.frame_id, 7);
        assert_eq!(event.dpi_scale_pct, 150);
        assert_eq!(event.coverage, AccessibilityCoverage::Full);
        assert_eq!(event.mutated_nodes.len(), 1);
        assert_eq!(event.mutated_nodes[0].backend_node_id, 42);
        assert_eq!(event.dirty_area_bps(), 100); // 10_000 / 1_000_000 = 1% = 100 bps

        let samples = ring.drain_all();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].frame_id, 7);
        assert_eq!(samples[0].t_capture_ns, 1_000_000);
        assert_eq!(samples[0].t_l1_done_ns, 1_250_000);
        assert_eq!(samples[0].dirty_area_bps, 100);
        assert_eq!(samples[0].flags, 0);

        // Next poll is idle and emits nothing.
        assert!(tap.poll_damage().unwrap().is_none());
        assert!(ring.drain_all().is_empty());
    }

    #[test]
    fn high_dirty_area_sets_h4a_throttled_flag_and_canvas_coverage() {
        let ring = Arc::new(LockFreeLatencyRing::new(8).unwrap());
        let os = MockDamageFeeder::from_frames([MockDamageFrame {
            frame_id: 99,
            viewport_width: 100,
            viewport_height: 100,
            dpi_scale_pct: 100,
            dirty_rects: vec![RectI32 {
                x: 0,
                y: 0,
                width: 90,
                height: 90,
            }],
            coverage_hint: None,
        }]);
        let mut cdp_transport = MockCdpTransport::new(2);
        cdp_transport.push_payload(CdpFramePayload {
            snapshot_nodes: Some(vec![PaintOrderNode {
                backend_node_id: 500,
                paint_order: 1,
                bounds: RectI32 {
                    x: 0,
                    y: 0,
                    width: 100,
                    height: 100,
                },
                role: "canvas".to_string(),
                accessible_name: String::new(),
                interactive: false,
                pointer_events_none: false,
                in_shadow_dom: false,
            }]),
            mutation_deltas: Vec::new(),
        });

        let mut tap = L1CompositorTap::new(os, CdpClient::new(cdp_transport), Arc::clone(&ring));
        let event = tap.poll_damage().unwrap().unwrap();
        assert_eq!(event.coverage, AccessibilityCoverage::MissingOrCanvas);
        assert_eq!(event.dirty_area_bps(), 8100);

        let samples = ring.drain_all();
        assert_eq!(samples.len(), 1);
        assert_ne!(samples[0].flags & sample_flags::H4A_THROTTLED, 0);
        assert!(samples[0].t_l1_done_ns >= samples[0].t_capture_ns);
    }

    #[test]
    fn macos_screencapturekit_stub_drains_dirty_rects() {
        let ring = Arc::new(LockFreeLatencyRing::new(8).unwrap());
        let mut sc = MacOsScreenCaptureKitTap::new(4);
        sc.push_sc_frame_dirty_rects(ScreenCaptureKitFrame {
            dirty_rects: vec![RectI32 {
                x: 10,
                y: 20,
                width: 30,
                height: 40,
            }],
            viewport_width: 1920,
            viewport_height: 1080,
            dpi_scale_pct: 200,
        });

        let mut tap = L1CompositorTap::new(
            sc,
            CdpClient::new(MockCdpTransport::new(2)),
            Arc::clone(&ring),
        );
        let ev = tap.poll_damage().unwrap().unwrap();
        assert_eq!(ev.dpi_scale_pct, 200);
        assert_eq!(ev.dirty_rects.len(), 1);
        assert_eq!(ev.coverage, AccessibilityCoverage::MissingOrCanvas);
    }
}
