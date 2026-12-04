pub mod fingerprint;
pub mod visual_gate;
pub mod z_order;

use std::collections::HashMap;

use contracts::{
    AbortReason, AccessibilityCoverage, ActionIntent, CacheDecision, ContractError, DirtyRectEvent,
    PaintOrderNode, PreActionGateConfig, PreActionVerdict, RectI32, StateCacheAndGate,
    StateFingerprint4,
};

pub use fingerprint::{
    compute_crop_phash, compute_fingerprint4, compute_h_dom, compute_h_frame, compute_h_text,
};
pub use visual_gate::{
    clamped_patch_bounds, compute_global_diff_ratio, compute_local_patch_ssim,
    compute_perimeter_ring_diff_ratio,
};
pub use z_order::{evaluate_z_order, node_center, ZOrderOutcome};

/// L2 Procedural State Cache & Diff Gate + L3 Pre-Action Atomic Visual-Z Gate.
#[derive(Debug, Clone)]
pub struct L2L3Gate {
    config: PreActionGateConfig,
    last_fingerprint: Option<StateFingerprint4>,
    cached_refs: HashMap<u64, PaintOrderNode>,
    last_mutated_refs: Vec<PaintOrderNode>,
    last_dirty_rects: Vec<RectI32>,
    cache_hits: u64,
    cache_misses: u64,
}

impl Default for L2L3Gate {
    fn default() -> Self {
        Self::new()
    }
}

impl L2L3Gate {
    /// Creates a new `L2L3Gate` with calibrated default `PreActionGateConfig`.
    pub fn new() -> Self {
        Self {
            config: PreActionGateConfig::default(),
            last_fingerprint: None,
            cached_refs: HashMap::new(),
            last_mutated_refs: Vec::new(),
            last_dirty_rects: Vec::new(),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Creates a new `L2L3Gate` after validating the provided `PreActionGateConfig`.
    pub fn with_config(config: PreActionGateConfig) -> Result<Self, ContractError> {
        config.validate()?;
        Ok(Self {
            config,
            last_fingerprint: None,
            cached_refs: HashMap::new(),
            last_mutated_refs: Vec::new(),
            last_dirty_rects: Vec::new(),
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    /// Returns the active calibrated gate configuration.
    #[inline]
    pub fn config(&self) -> &PreActionGateConfig {
        &self.config
    }

    /// Returns the cached accessible node references keyed by `backend_node_id`.
    #[inline]
    pub fn cached_refs(&self) -> &HashMap<u64, PaintOrderNode> {
        &self.cached_refs
    }

    /// Returns the minimal mutated node references emitted by the most recent `evaluate_cache` call.
    #[inline]
    pub fn last_mutated_refs(&self) -> &[PaintOrderNode] {
        &self.last_mutated_refs
    }

    /// Returns the dirty rectangles routed to L4 on the most recent `evaluate_cache` call.
    #[inline]
    pub fn last_dirty_rects(&self) -> &[RectI32] {
        &self.last_dirty_rects
    }

    /// Returns total L2 cache hits (`UnchangedUseCachedRefs`).
    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Returns total L2 cache misses.
    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    /// Returns the L2 cache hit rate in `[0.0, 1.0]`.
    #[inline]
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            (self.cache_hits as f64) / (total as f64)
        }
    }

    /// Computes `patch_ssim` and `global_diff_ratio` directly from raw 8-bit luma buffers
    /// and executes the L3 pre-action visual + structural Z-order gate.
    pub fn verify_pre_action_with_buffers(
        &self,
        intent: &ActionIntent,
        live_z_stack: &[PaintOrderNode],
        ref_luma: &[u8],
        live_luma: &[u8],
        width: u32,
        height: u32,
        gate_latency_ns: u64,
    ) -> Result<PreActionVerdict, ContractError> {
        let patch_ssim = compute_local_patch_ssim(
            ref_luma,
            live_luma,
            width,
            height,
            intent.proposed_cx,
            intent.proposed_cy,
            self.config.patch_size_px,
        )?;
        let global_diff_ratio =
            compute_global_diff_ratio(ref_luma, live_luma, self.config.global_diff_noise_delta)?;
        self.verify_pre_action(
            intent,
            live_z_stack,
            patch_ssim,
            global_diff_ratio,
            gate_latency_ns,
        )
    }

    /// Target-centric L3 pre-action verification (Phase 1 upgrade):
    /// replaces full-screen `global_diff_ratio` gating with a target-local perimeter ring
    /// diff check (`ring_margin_px = 24`, `perimeter_diff_max`) so unrelated background
    /// desktop/window churn never causes false aborts while modals/overlays encroaching
    /// on the target still abort immediately.
    pub fn verify_pre_action_target_centric(
        &self,
        intent: &ActionIntent,
        live_z_stack: &[PaintOrderNode],
        patch_ssim: f32,
        perimeter_ring_diff_ratio: f32,
        perimeter_diff_max: f32,
        gate_latency_ns: u64,
    ) -> Result<PreActionVerdict, ContractError> {
        self.config.validate()?;

        if !(patch_ssim >= self.config.ssim_abort_threshold) {
            return Ok(PreActionVerdict {
                allow_dispatch: false,
                snapped_cx: intent.proposed_cx,
                snapped_cy: intent.proposed_cy,
                snapped_node_id: None,
                patch_ssim,
                global_diff_ratio: perimeter_ring_diff_ratio,
                gate_latency_ns,
                abort_reason: Some(AbortReason::LocalPatchSsimTooLow {
                    observed: patch_ssim,
                    threshold: self.config.ssim_abort_threshold,
                }),
            });
        }

        if !(perimeter_ring_diff_ratio <= perimeter_diff_max) {
            return Ok(PreActionVerdict {
                allow_dispatch: false,
                snapped_cx: intent.proposed_cx,
                snapped_cy: intent.proposed_cy,
                snapped_node_id: None,
                patch_ssim,
                global_diff_ratio: perimeter_ring_diff_ratio,
                gate_latency_ns,
                abort_reason: Some(AbortReason::GlobalDiffRatioExceeded {
                    observed: perimeter_ring_diff_ratio,
                    threshold: perimeter_diff_max,
                }),
            });
        }

        match evaluate_z_order(intent, live_z_stack) {
            ZOrderOutcome::Snapped {
                snapped_cx,
                snapped_cy,
                snapped_node_id,
            } => Ok(PreActionVerdict {
                allow_dispatch: true,
                snapped_cx,
                snapped_cy,
                snapped_node_id: Some(snapped_node_id),
                patch_ssim,
                global_diff_ratio: perimeter_ring_diff_ratio,
                gate_latency_ns,
                abort_reason: None,
            }),
            ZOrderOutcome::Aborted(reason) => Ok(PreActionVerdict {
                allow_dispatch: false,
                snapped_cx: intent.proposed_cx,
                snapped_cy: intent.proposed_cy,
                snapped_node_id: None,
                patch_ssim,
                global_diff_ratio: perimeter_ring_diff_ratio,
                gate_latency_ns,
                abort_reason: Some(reason),
            }),
        }
    }

    fn update_cached_nodes(&mut self, mutated_nodes: &[PaintOrderNode]) {
        self.last_mutated_refs.clear();
        for node in mutated_nodes {
            let changed = self.cached_refs.get(&node.backend_node_id) != Some(node);
            if changed {
                self.cached_refs.insert(node.backend_node_id, node.clone());
                self.last_mutated_refs.push(node.clone());
            }
        }
    }
}

impl StateCacheAndGate for L2L3Gate {
    fn evaluate_cache(
        &mut self,
        event: &DirtyRectEvent,
        fingerprint: StateFingerprint4,
    ) -> CacheDecision {
        if self.last_fingerprint == Some(fingerprint) {
            self.cache_hits += 1;
            self.last_mutated_refs.clear();
            self.last_dirty_rects.clear();
            return CacheDecision::UnchangedUseCachedRefs;
        }

        self.cache_misses += 1;
        self.last_fingerprint = Some(fingerprint);

        match event.coverage {
            AccessibilityCoverage::Full => {
                self.last_dirty_rects.clear();
                self.update_cached_nodes(&event.mutated_nodes);
                CacheDecision::StructuralDeltaOnly
            }
            AccessibilityCoverage::Partial => {
                self.update_cached_nodes(&event.mutated_nodes);
                let uncovered_dirty = event.dirty_rects.iter().any(|dirty| {
                    !event
                        .mutated_nodes
                        .iter()
                        .any(|node| node.bounds.intersects(dirty))
                });
                if uncovered_dirty || (event.mutated_nodes.is_empty() && !event.dirty_rects.is_empty())
                {
                    self.last_dirty_rects.clone_from(&event.dirty_rects);
                    CacheDecision::NonAccessibleDirtyFallback
                } else {
                    self.last_dirty_rects.clear();
                    CacheDecision::StructuralDeltaOnly
                }
            }
            AccessibilityCoverage::MissingOrCanvas => {
                self.last_mutated_refs.clear();
                self.last_dirty_rects.clone_from(&event.dirty_rects);
                CacheDecision::NonAccessibleDirtyFallback
            }
        }
    }

    fn verify_pre_action(
        &self,
        intent: &ActionIntent,
        live_z_stack: &[PaintOrderNode],
        patch_ssim: f32,
        global_diff_ratio: f32,
        gate_latency_ns: u64,
    ) -> Result<PreActionVerdict, ContractError> {
        self.config.validate()?;

        if !(patch_ssim >= self.config.ssim_abort_threshold) {
            return Ok(PreActionVerdict {
                allow_dispatch: false,
                snapped_cx: intent.proposed_cx,
                snapped_cy: intent.proposed_cy,
                snapped_node_id: None,
                patch_ssim,
                global_diff_ratio,
                gate_latency_ns,
                abort_reason: Some(AbortReason::LocalPatchSsimTooLow {
                    observed: patch_ssim,
                    threshold: self.config.ssim_abort_threshold,
                }),
            });
        }

        if !(global_diff_ratio <= self.config.global_diff_ratio_max) {
            return Ok(PreActionVerdict {
                allow_dispatch: false,
                snapped_cx: intent.proposed_cx,
                snapped_cy: intent.proposed_cy,
                snapped_node_id: None,
                patch_ssim,
                global_diff_ratio,
                gate_latency_ns,
                abort_reason: Some(AbortReason::GlobalDiffRatioExceeded {
                    observed: global_diff_ratio,
                    threshold: self.config.global_diff_ratio_max,
                }),
            });
        }

        match evaluate_z_order(intent, live_z_stack) {
            ZOrderOutcome::Snapped {
                snapped_cx,
                snapped_cy,
                snapped_node_id,
            } => Ok(PreActionVerdict {
                allow_dispatch: true,
                snapped_cx,
                snapped_cy,
                snapped_node_id: Some(snapped_node_id),
                patch_ssim,
                global_diff_ratio,
                gate_latency_ns,
                abort_reason: None,
            }),
            ZOrderOutcome::Aborted(reason) => Ok(PreActionVerdict {
                allow_dispatch: false,
                snapped_cx: intent.proposed_cx,
                snapped_cy: intent.proposed_cy,
                snapped_node_id: None,
                patch_ssim,
                global_diff_ratio,
                gate_latency_ns,
                abort_reason: Some(reason),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_node(
        id: u64,
        paint_order: u32,
        bounds: RectI32,
        name: &str,
        interactive: bool,
        pointer_events_none: bool,
        in_shadow_dom: bool,
    ) -> PaintOrderNode {
        PaintOrderNode {
            backend_node_id: id,
            paint_order,
            bounds,
            role: if interactive { "button" } else { "generic" }.to_string(),
            accessible_name: name.to_string(),
            interactive,
            pointer_events_none,
            in_shadow_dom,
        }
    }

    fn make_textured_luma(width: u32, height: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let v = ((x * 3 + y * 5) % 200 + 28) as u8;
                buf[(y * width + x) as usize] = v;
            }
        }
        buf
    }

    fn make_intent(target_ref_id: u64, label: &str, cx: i32, cy: i32) -> ActionIntent {
        ActionIntent {
            target_ref_id,
            expected_label: label.to_string(),
            proposed_cx: cx,
            proposed_cy: cy,
            t_obs_ns: 1_000_000,
            reference_fingerprint: StateFingerprint4::default(),
        }
    }

    #[test]
    fn transparent_overlay_occlusion_aborts() {
        let gate = L2L3Gate::new();
        let target = make_node(
            42,
            10,
            RectI32 {
                x: 100,
                y: 100,
                width: 120,
                height: 40,
            },
            "Submit",
            true,
            false,
            false,
        );
        let overlay = make_node(
            99,
            50,
            RectI32 {
                x: 0,
                y: 0,
                width: 400,
                height: 400,
            },
            "",
            false,
            false,
            false,
        );
        let intent = make_intent(42, "Submit", 150, 120);
        let verdict = gate
            .verify_pre_action(&intent, &[target, overlay], 0.99, 0.0, 500_000)
            .expect("verify should succeed");

        assert!(!verdict.allow_dispatch);
        assert_eq!(
            verdict.abort_reason,
            Some(AbortReason::ZOrderOccluded {
                top_node_id: 99,
                expected_ref_id: 42,
            })
        );
    }

    #[test]
    fn window_raise_ssim_below_threshold_aborts() {
        let gate = L2L3Gate::new();
        let w = 320u32;
        let h = 240u32;
        let ref_luma = make_textured_luma(w, h);
        let mut live_luma = ref_luma.clone();

        // Simulate a raised window overwriting the 160x160 target patch around (160, 120).
        for y in 40..200 {
            for x in 80..240 {
                live_luma[(y * w + x) as usize] = 245;
            }
        }

        let target = make_node(
            10,
            10,
            RectI32 {
                x: 120,
                y: 100,
                width: 80,
                height: 40,
            },
            "Confirm",
            true,
            false,
            false,
        );
        let intent = make_intent(10, "Confirm", 160, 120);
        let verdict = gate
            .verify_pre_action_with_buffers(
                &intent,
                &[target],
                &ref_luma,
                &live_luma,
                w,
                h,
                750_000,
            )
            .expect("buffer verification should succeed");

        assert!(verdict.patch_ssim < 0.92, "ssim={}", verdict.patch_ssim);
        assert!(!verdict.allow_dispatch);
        assert!(matches!(
            verdict.abort_reason,
            Some(AbortReason::LocalPatchSsimTooLow { .. })
        ));
    }

    #[test]
    fn benign_cursor_blink_ssim_above_097_passes() {
        let gate = L2L3Gate::new();
        let w = 640u32;
        let h = 480u32;
        let ref_luma = make_textured_luma(w, h);
        let mut live_luma = ref_luma.clone();

        // Simulate a benign 2x14 cursor blink inside the 160x160 patch around (320, 240).
        for y in 233..247 {
            for x in 319..321 {
                live_luma[(y * w + x) as usize] ^= 0xFF;
            }
        }

        let target = make_node(
            11,
            10,
            RectI32 {
                x: 280,
                y: 220,
                width: 80,
                height: 40,
            },
            "Search",
            true,
            false,
            false,
        );
        let intent = make_intent(11, "Search", 320, 240);
        let verdict = gate
            .verify_pre_action_with_buffers(
                &intent,
                &[target],
                &ref_luma,
                &live_luma,
                w,
                h,
                400_000,
            )
            .expect("buffer verification should succeed");

        assert!(verdict.patch_ssim > 0.97, "ssim={}", verdict.patch_ssim);
        assert!(verdict.global_diff_ratio <= 0.002);
        assert!(verdict.allow_dispatch);
        assert_eq!(verdict.abort_reason, None);
        assert_eq!(verdict.snapped_node_id, Some(11));
        assert_eq!((verdict.snapped_cx, verdict.snapped_cy), (320, 240));
    }

    #[test]
    fn shadow_dom_and_pointer_events_none_passthrough_snaps_to_target() {
        let gate = L2L3Gate::new();
        let shadow_btn = make_node(
            77,
            15,
            RectI32 {
                x: 100,
                y: 100,
                width: 80,
                height: 40,
            },
            "Shadow Save",
            true,
            false,
            true,
        );
        let passthrough_overlay = make_node(
            88,
            90,
            RectI32 {
                x: 0,
                y: 0,
                width: 300,
                height: 300,
            },
            "",
            false,
            true, // pointer-events: none
            false,
        );
        // Proposed point is off-center inside shadow_btn; should snap to (140, 120).
        let intent = make_intent(77, "Shadow Save", 108, 110);
        let verdict = gate
            .verify_pre_action(
                &intent,
                &[shadow_btn, passthrough_overlay],
                0.995,
                0.0001,
                300_000,
            )
            .expect("verify should succeed");

        assert!(verdict.allow_dispatch);
        assert_eq!(verdict.snapped_node_id, Some(77));
        assert_eq!((verdict.snapped_cx, verdict.snapped_cy), (140, 120));
    }

    #[test]
    fn label_mismatch_and_global_diff_ratio_abort() {
        let gate = L2L3Gate::new();
        let target = make_node(
            5,
            10,
            RectI32 {
                x: 10,
                y: 10,
                width: 100,
                height: 40,
            },
            "Delete",
            true,
            false,
            false,
        );
        let intent = make_intent(5, "Save", 50, 30);

        let label_verdict = gate
            .verify_pre_action(&intent, &[target.clone()], 0.99, 0.0, 100_000)
            .expect("verify should succeed");
        assert!(!label_verdict.allow_dispatch);
        assert_eq!(
            label_verdict.abort_reason,
            Some(AbortReason::LabelMismatch {
                observed: "Delete".to_string(),
                expected: "Save".to_string(),
            })
        );

        let diff_verdict = gate
            .verify_pre_action(&intent, &[target], 0.99, 0.05, 100_000)
            .expect("verify should succeed");
        assert!(!diff_verdict.allow_dispatch);
        assert!(matches!(
            diff_verdict.abort_reason,
            Some(AbortReason::GlobalDiffRatioExceeded { .. })
        ));
    }

    #[test]
    fn l2_cache_hit_rate_and_routing_decisions() {
        let mut gate = L2L3Gate::new();
        let luma = make_textured_luma(128, 128);
        let btn = make_node(
            1,
            10,
            RectI32 {
                x: 10,
                y: 10,
                width: 60,
                height: 30,
            },
            "OK",
            true,
            false,
            false,
        );

        let fp1 = compute_fingerprint4(
            std::slice::from_ref(&btn),
            0,
            0,
            &["main"],
            &luma,
            128,
            128,
            None,
        );

        let event1 = DirtyRectEvent {
            frame_id: 1,
            monotonic_ns: 1_000,
            viewport_width: 128,
            viewport_height: 128,
            dpi_scale_pct: 100,
            dirty_rects: vec![btn.bounds],
            coverage: AccessibilityCoverage::Full,
            mutated_nodes: vec![btn.clone()],
        };

        assert_eq!(
            gate.evaluate_cache(&event1, fp1),
            CacheDecision::StructuralDeltaOnly
        );
        assert_eq!(gate.last_mutated_refs().len(), 1);

        // 9 invariant frames -> 90% cache hit rate (9 / 10).
        for frame_id in 2..=10 {
            let mut ev = event1.clone();
            ev.frame_id = frame_id;
            assert_eq!(
                gate.evaluate_cache(&ev, fp1),
                CacheDecision::UnchangedUseCachedRefs
            );
        }
        assert_eq!(gate.cache_hits(), 9);
        assert_eq!(gate.cache_misses(), 1);
        assert!((gate.cache_hit_rate() - 0.9).abs() < 1e-6);

        // Non-accessible canvas dirty region routes to L4 fallback.
        let mut luma_changed = luma.clone();
        for p in luma_changed.iter_mut().take(4096) {
            *p = p.wrapping_add(100);
        }
        let fp2 = compute_fingerprint4(
            &[],
            0,
            0,
            &["main"],
            &luma_changed,
            128,
            128,
            None,
        );
        let canvas_event = DirtyRectEvent {
            frame_id: 11,
            monotonic_ns: 2_000,
            viewport_width: 128,
            viewport_height: 128,
            dpi_scale_pct: 100,
            dirty_rects: vec![RectI32 {
                x: 0,
                y: 0,
                width: 64,
                height: 64,
            }],
            coverage: AccessibilityCoverage::MissingOrCanvas,
            mutated_nodes: Vec::new(),
        };
        assert_eq!(
            gate.evaluate_cache(&canvas_event, fp2),
            CacheDecision::NonAccessibleDirtyFallback
        );
        assert_eq!(gate.last_dirty_rects().len(), 1);
    }

    #[test]
    fn target_centric_perimeter_ring_ignores_unrelated_background_churn() {
        let gate = L2L3Gate::new();
        let w = 400u32;
        let h = 400u32;
        let ref_luma = make_textured_luma(w, h);
        let mut live_luma = ref_luma.clone();

        // Heavily mutate far-away background corner (0..80, 0..80) -> >4% global diff
        for y in 0..80 {
            for x in 0..80 {
                live_luma[(y * w + x) as usize] = 255;
            }
        }

        let target = make_node(
            42,
            10,
            RectI32 {
                x: 240,
                y: 240,
                width: 80,
                height: 40,
            },
            "Submit",
            true,
            false,
            false,
        );
        let intent = make_intent(42, "Submit", 280, 260);

        let ssim = compute_local_patch_ssim(&ref_luma, &live_luma, w, h, 280, 260, 160).unwrap();
        let ring_diff =
            compute_perimeter_ring_diff_ratio(&ref_luma, &live_luma, w, h, 280, 260, 160, 24, 20)
                .unwrap();
        assert!(ring_diff < 0.001);

        let verdict = gate
            .verify_pre_action_target_centric(&intent, &[target.clone()], ssim, ring_diff, 0.15, 500)
            .unwrap();
        assert!(verdict.allow_dispatch);

        // Now corrupt the perimeter ring right next to the target (modal encroaching)
        for y in 160..180 {
            for x in 180..380 {
                live_luma[(y * w + x) as usize] = 255;
            }
        }
        let ring_diff_modal =
            compute_perimeter_ring_diff_ratio(&ref_luma, &live_luma, w, h, 280, 260, 160, 24, 20)
                .unwrap();
        assert!(ring_diff_modal > 0.15);
        let abort_verdict = gate
            .verify_pre_action_target_centric(&intent, &[target], ssim, ring_diff_modal, 0.15, 500)
            .unwrap();
        assert!(!abort_verdict.allow_dispatch);
    }
}
