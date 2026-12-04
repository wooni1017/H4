//! L4 Dirty-Rect Scoped Local Vision Fallback & Post-Action Verifier.
//!
//! Implements [`contracts::LocalVisionFallback`] with zero cloud VLM/LLM calls
//! (`T_pv == 0`), enforcing:
//! 1. **Trigger Gate:** Executes only on `AccessibilityCoverage::MissingOrCanvas`
//!    or a single `<canvas>`/`WebGL` node. Never runs full-screen inference on
//!    normal DOM updates.
//! 2. **On-Device Pipeline:** Scoped YOLOv11 UI detection + PaddleOCR ONNX
//!    session wrapper (`OnnxVisionSession`) with deterministic offline fallback.
//! 3. **Post-Action Transition Verifier:** Lightweight Siamese latent patch
//!    embedder (`semantic_cosine_distance`) + `post_ssim > 0.98` no-op detector.
//! 4. **H4a Boundary Mitigation:** Adaptive ROI throttling (`FullVSync`,
//!    `IntentRoiBound`, `SubsampledCadence { divisor }`) preserving the 16.6 ms
//!    L1–L3 subframe budget.

pub mod onnx_runtime;
pub mod onnx_session;
pub mod verifier;

pub use onnx_runtime::OnnxRuntimeSession;

use std::time::Instant;

use contracts::{
    ActionIntent, AccessibilityCoverage, ContractError, DirtyRectEvent, LocalUiDetection,
    LocalVisionFallback, LocalVisionPatch, PaintOrderNode, PostActionTransitionVerdict, RectI32,
    ThrottleMode, DEFAULT_DIRTY_THROTTLE_RATIO, DEFAULT_NOOP_SSIM_THRESHOLD,
};

use crate::onnx_session::{validate_rgb_buffer, DeterministicLocalOnnxSession, OnnxVisionSession};

/// Default extreme dirty-area stress threshold (`rho_dirty > 0.80`) for H4a subsampling.
pub const DEFAULT_EXTREME_DIRTY_RATIO: f32 = 0.80;

/// Default frame cadence divisor under extreme (`> 0.80`) full-screen pixel churn.
pub const DEFAULT_SUBSAMPLE_DIVISOR: u8 = 4;

/// Default minimum calibrated integrity score for a valid non-noop transition.
pub const DEFAULT_MIN_TRANSITION_INTEGRITY: f32 = 0.12;

/// Configuration for [`L4VisionEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct L4VisionConfig {
    /// Dirty area fraction above which L4 binds strictly to `intent_roi` (default `0.50`).
    pub dirty_throttle_ratio: f32,
    /// Extreme dirty area fraction above which L4 subsamples frame cadence (default `0.80`).
    pub extreme_dirty_ratio: f32,
    /// Cadence divisor when `ThrottleMode::SubsampledCadence` is active (default `4`).
    pub subsample_divisor: u8,
    /// SSIM threshold above which a post-action transition is flagged as a visual no-op (`0.98`).
    pub noop_ssim_threshold: f32,
    /// Minimum calibrated integrity score for `transition_valid == true`.
    pub min_transition_integrity: f32,
}

impl Default for L4VisionConfig {
    fn default() -> Self {
        Self {
            dirty_throttle_ratio: DEFAULT_DIRTY_THROTTLE_RATIO,
            extreme_dirty_ratio: DEFAULT_EXTREME_DIRTY_RATIO,
            subsample_divisor: DEFAULT_SUBSAMPLE_DIVISOR,
            noop_ssim_threshold: DEFAULT_NOOP_SSIM_THRESHOLD,
            min_transition_integrity: DEFAULT_MIN_TRANSITION_INTEGRITY,
        }
    }
}

impl L4VisionConfig {
    /// Validates threshold ranges and ordering invariants.
    pub fn validate(&self) -> Result<(), ContractError> {
        if !(0.0..=1.0).contains(&self.dirty_throttle_ratio) {
            return Err(ContractError::InvalidConfig(format!(
                "dirty_throttle_ratio must be in [0.0, 1.0], got {}",
                self.dirty_throttle_ratio
            )));
        }
        if !(0.0..=1.0).contains(&self.extreme_dirty_ratio)
            || self.extreme_dirty_ratio < self.dirty_throttle_ratio
        {
            return Err(ContractError::InvalidConfig(format!(
                "extreme_dirty_ratio ({}) must be in [dirty_throttle_ratio ({}), 1.0]",
                self.extreme_dirty_ratio, self.dirty_throttle_ratio
            )));
        }
        if self.subsample_divisor < 2 {
            return Err(ContractError::InvalidConfig(format!(
                "subsample_divisor must be >= 2, got {}",
                self.subsample_divisor
            )));
        }
        if !(0.0..=1.0).contains(&self.noop_ssim_threshold) {
            return Err(ContractError::InvalidConfig(format!(
                "noop_ssim_threshold must be in [0.0, 1.0], got {}",
                self.noop_ssim_threshold
            )));
        }
        if !(0.0..=1.0).contains(&self.min_transition_integrity) {
            return Err(ContractError::InvalidConfig(format!(
                "min_transition_integrity must be in [0.0, 1.0], got {}",
                self.min_transition_integrity
            )));
        }
        Ok(())
    }
}

/// Trigger gate ensuring L4 never executes on normal accessible DOM updates.
pub struct TriggerGate;

impl TriggerGate {
    /// Returns `true` if `node` represents a `<canvas>` or `WebGL` surface.
    pub fn is_canvas_or_webgl_node(node: &PaintOrderNode) -> bool {
        let role = node.role.to_ascii_lowercase();
        let name = node.accessible_name.to_ascii_lowercase();
        role == "canvas"
            || role == "webgl"
            || role.contains("canvas")
            || role.contains("webgl")
            || name.contains("webgl")
            || name.contains("<canvas>")
    }

    /// Returns `true` ONLY when L1 reports a non-empty dirty rect over a non-accessible
    /// region (`AccessibilityCoverage::MissingOrCanvas`) or a single `<canvas>`/`WebGL` node.
    pub fn should_invoke_l4(event: &DirtyRectEvent) -> bool {
        if event.dirty_rects.is_empty() {
            return false;
        }
        if event.coverage == AccessibilityCoverage::MissingOrCanvas {
            return true;
        }
        event.mutated_nodes.len() == 1 && Self::is_canvas_or_webgl_node(&event.mutated_nodes[0])
    }

    /// Filters `event.dirty_rects` to only the rectangles eligible for L4 parsing.
    pub fn filter_non_accessible_dirty_rects(event: &DirtyRectEvent) -> Vec<RectI32> {
        if !Self::should_invoke_l4(event) {
            return Vec::new();
        }
        if event.coverage == AccessibilityCoverage::MissingOrCanvas {
            return event.dirty_rects.clone();
        }
        let canvas_bounds = event.mutated_nodes[0].bounds;
        event
            .dirty_rects
            .iter()
            .copied()
            .filter(|r| r.intersects(&canvas_bounds))
            .collect()
    }
}

/// L4 Dirty-Rect Scoped Local Vision Fallback & Post-Action Verifier engine.
#[derive(Debug, Clone)]
pub struct L4VisionEngine<S: OnnxVisionSession = DeterministicLocalOnnxSession> {
    config: L4VisionConfig,
    session: S,
}

impl L4VisionEngine<DeterministicLocalOnnxSession> {
    /// Creates an engine backed by the deterministic zero-download local ONNX session.
    pub fn new(config: L4VisionConfig) -> Result<Self, ContractError> {
        config.validate()?;
        Ok(Self {
            config,
            session: DeterministicLocalOnnxSession::default(),
        })
    }
}

impl<S: OnnxVisionSession> L4VisionEngine<S> {
    /// Creates an engine with a custom [`OnnxVisionSession`] implementation.
    pub fn with_session(config: L4VisionConfig, session: S) -> Result<Self, ContractError> {
        config.validate()?;
        Ok(Self { config, session })
    }

    /// Returns a reference to the active configuration.
    pub fn config(&self) -> &L4VisionConfig {
        &self.config
    }

    /// Returns a reference to the underlying ONNX session.
    pub fn session(&self) -> &S {
        &self.session
    }

    /// Trigger-gated entry point: evaluates `TriggerGate::should_invoke_l4` before
    /// invoking [`LocalVisionFallback::parse_non_accessible_dirty_rect`].
    ///
    /// Returns `Ok(None)` immediately on normal accessible DOM updates.
    pub fn process_dirty_event(
        &mut self,
        event: &DirtyRectEvent,
        rgb_crop: &[u8],
        intent_roi: Option<RectI32>,
    ) -> Result<Option<LocalVisionPatch>, ContractError> {
        let eligible = TriggerGate::filter_non_accessible_dirty_rects(event);
        let Some(&target_rect) = eligible.first() else {
            return Ok(None);
        };
        let patch = self.parse_non_accessible_dirty_rect(
            event.frame_id,
            target_rect,
            rgb_crop,
            intent_roi,
            event.dirty_area_ratio(),
        )?;
        Ok(Some(patch))
    }
}

/// Intersects two screen-space rectangles, returning `None` if they do not overlap.
fn intersect_rect(a: RectI32, b: RectI32) -> Option<RectI32> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let a_x1 = (a.x as i64) + (a.width as i64);
    let b_x1 = (b.x as i64) + (b.width as i64);
    let a_y1 = (a.y as i64) + (a.height as i64);
    let b_y1 = (b.y as i64) + (b.height as i64);
    let x1 = a_x1.min(b_x1);
    let y1 = a_y1.min(b_y1);
    if x1 <= (x0 as i64) || y1 <= (y0 as i64) {
        return None;
    }
    Some(RectI32 {
        x: x0,
        y: y0,
        width: (x1 - (x0 as i64)) as u32,
        height: (y1 - (y0 as i64)) as u32,
    })
}

/// Extracts an RGB24 sub-crop `sub_rect` from `src_rgb` whose dimensions match `src_rect`.
fn extract_rgb_subcrop(
    src_rgb: &[u8],
    src_rect: RectI32,
    sub_rect: RectI32,
) -> Vec<u8> {
    let local_x0 = (sub_rect.x - src_rect.x) as usize;
    let local_y0 = (sub_rect.y - src_rect.y) as usize;
    let src_stride = (src_rect.width as usize) * 3;
    let dst_row_bytes = (sub_rect.width as usize) * 3;
    let mut out = Vec::with_capacity(dst_row_bytes * (sub_rect.height as usize));

    for row in 0..(sub_rect.height as usize) {
        let src_off = (local_y0 + row) * src_stride + local_x0 * 3;
        out.extend_from_slice(&src_rgb[src_off..src_off + dst_row_bytes]);
    }
    out
}

impl<S: OnnxVisionSession> LocalVisionFallback for L4VisionEngine<S> {
    fn select_throttle_mode(&self, dirty_area_ratio: f32) -> ThrottleMode {
        let ratio = if dirty_area_ratio.is_nan() {
            1.0
        } else {
            dirty_area_ratio.clamp(0.0, 1.0)
        };
        if ratio <= self.config.dirty_throttle_ratio {
            ThrottleMode::FullVSync
        } else if ratio <= self.config.extreme_dirty_ratio {
            ThrottleMode::IntentRoiBound
        } else {
            ThrottleMode::SubsampledCadence {
                divisor: self.config.subsample_divisor,
            }
        }
    }

    fn parse_non_accessible_dirty_rect(
        &mut self,
        frame_id: u64,
        dirty_rect: RectI32,
        rgb_crop: &[u8],
        intent_roi: Option<RectI32>,
        dirty_area_ratio: f32,
    ) -> Result<LocalVisionPatch, ContractError> {
        let t0 = Instant::now();
        validate_rgb_buffer(rgb_crop, dirty_rect.width, dirty_rect.height)?;

        let throttle_mode = self.select_throttle_mode(dirty_area_ratio);

        // H4a extreme-load subsampling: skip non-sampled frames in sub-microsecond time.
        if let ThrottleMode::SubsampledCadence { divisor } = throttle_mode {
            if frame_id % (divisor as u64) != 0 {
                return Ok(LocalVisionPatch {
                    frame_id,
                    source_dirty_rect: dirty_rect,
                    throttle_mode,
                    detections: Vec::new(),
                    inference_ns: t0.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                });
            }
        }

        // H4a Intent-ROI binding: restrict L4 inference strictly to `dirty_rect ∩ intent_roi`.
        let (effective_rect, owned_subcrop) = match (throttle_mode, intent_roi) {
            (ThrottleMode::IntentRoiBound | ThrottleMode::SubsampledCadence { .. }, Some(roi)) => {
                match intersect_rect(dirty_rect, roi) {
                    Some(clipped) if clipped != dirty_rect => {
                        let sub = extract_rgb_subcrop(rgb_crop, dirty_rect, clipped);
                        (clipped, Some(sub))
                    }
                    Some(_) => (dirty_rect, None),
                    None => {
                        return Ok(LocalVisionPatch {
                            frame_id,
                            source_dirty_rect: dirty_rect,
                            throttle_mode,
                            detections: Vec::new(),
                            inference_ns: t0.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                        });
                    }
                }
            }
            _ => (dirty_rect, None),
        };

        let crop_slice = owned_subcrop.as_deref().unwrap_or(rgb_crop);
        let raw_detections = self.session.detect_ui_elements(
            crop_slice,
            effective_rect.width,
            effective_rect.height,
        )?;

        let mut detections = Vec::with_capacity(raw_detections.len());
        for raw in raw_detections {
            let ocr_text = self.session.recognize_ocr(
                crop_slice,
                effective_rect.width,
                effective_rect.height,
                raw.local_bounds,
            )?;
            detections.push(LocalUiDetection {
                bounds: RectI32 {
                    x: effective_rect.x + raw.local_bounds.x,
                    y: effective_rect.y + raw.local_bounds.y,
                    width: raw.local_bounds.width,
                    height: raw.local_bounds.height,
                },
                class_label: raw.class_label,
                ocr_text,
                confidence: raw.confidence,
            });
        }

        let inference_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(LocalVisionPatch {
            frame_id,
            source_dirty_rect: effective_rect,
            throttle_mode,
            detections,
            inference_ns,
        })
    }

    fn verify_post_action_transition(
        &mut self,
        pre_roi_rgb: &[u8],
        post_roi_rgb: &[u8],
        action: &ActionIntent,
    ) -> Result<PostActionTransitionVerdict, ContractError> {
        verifier::verify_transition(
            &mut self.session,
            pre_roi_rgb,
            post_roi_rgb,
            action,
            self.config.noop_ssim_threshold,
            self.config.min_transition_integrity,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx_session::{OnnxModelPaths, RawYoloDetection};
    use contracts::{StateFingerprint4, L4_P95_BUDGET_NS, SUBFRAME_BUDGET_NS};
    use std::path::PathBuf;

    fn solid_rgb(width: u32, height: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
        let px = (width as usize) * (height as usize);
        let mut buf = Vec::with_capacity(px * 3);
        for _ in 0..px {
            buf.push(r);
            buf.push(g);
            buf.push(b);
        }
        buf
    }

    fn draw_box(
        buf: &mut [u8],
        width: u32,
        rx: u32,
        ry: u32,
        rw: u32,
        rh: u32,
        r: u8,
        g: u8,
        b: u8,
    ) {
        let stride = (width as usize) * 3;
        for y in ry..(ry + rh) {
            for x in rx..(rx + rw) {
                let idx = (y as usize) * stride + (x as usize) * 3;
                buf[idx] = r;
                buf[idx + 1] = g;
                buf[idx + 2] = b;
            }
        }
    }

    fn dummy_intent() -> ActionIntent {
        ActionIntent {
            target_ref_id: 42,
            expected_label: "Submit".to_string(),
            proposed_cx: 80,
            proposed_cy: 80,
            t_obs_ns: 1_000_000,
            reference_fingerprint: StateFingerprint4::default(),
        }
    }

    #[test]
    fn test_trigger_gate_skips_normal_dom_and_accepts_canvas_or_missing() {
        let rect = RectI32 {
            x: 100,
            y: 100,
            width: 64,
            height: 64,
        };
        let dom_button = PaintOrderNode {
            backend_node_id: 1,
            paint_order: 10,
            bounds: rect,
            role: "button".to_string(),
            accessible_name: "Save".to_string(),
            interactive: true,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let normal_dom_event = DirtyRectEvent {
            frame_id: 1,
            monotonic_ns: 1_000,
            viewport_width: 1920,
            viewport_height: 1080,
            dpi_scale_pct: 100,
            dirty_rects: vec![rect],
            coverage: AccessibilityCoverage::Full,
            mutated_nodes: vec![dom_button],
        };
        assert!(!TriggerGate::should_invoke_l4(&normal_dom_event));

        let mut engine = L4VisionEngine::new(L4VisionConfig::default()).expect("valid config");
        let rgb = solid_rgb(64, 64, 200, 200, 200);
        let skipped = engine
            .process_dirty_event(&normal_dom_event, &rgb, None)
            .expect("ok");
        assert!(skipped.is_none(), "normal DOM update must never invoke L4");

        // Single <canvas> / WebGL node should trigger L4.
        let canvas_node = PaintOrderNode {
            backend_node_id: 2,
            paint_order: 20,
            bounds: rect,
            role: "canvas".to_string(),
            accessible_name: "WebGL Viewport".to_string(),
            interactive: true,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let canvas_event = DirtyRectEvent {
            coverage: AccessibilityCoverage::Partial,
            mutated_nodes: vec![canvas_node],
            ..normal_dom_event.clone()
        };
        assert!(TriggerGate::should_invoke_l4(&canvas_event));
        let ran_canvas = engine
            .process_dirty_event(&canvas_event, &rgb, None)
            .expect("ok");
        assert!(ran_canvas.is_some());

        // MissingOrCanvas should also trigger L4.
        let missing_event = DirtyRectEvent {
            coverage: AccessibilityCoverage::MissingOrCanvas,
            mutated_nodes: Vec::new(),
            ..normal_dom_event
        };
        assert!(TriggerGate::should_invoke_l4(&missing_event));
    }

    #[test]
    fn test_mock_onnx_session_scoped_dirty_rect_and_ocr() {
        let paths = OnnxModelPaths {
            yolo_v11_ui_path: PathBuf::from("local/yolov11_ui.onnx"),
            paddle_ocr_path: PathBuf::from("local/paddleocr.onnx"),
            siamese_embedder_path: Some(PathBuf::from("local/siamese.onnx")),
        };
        let mock_session = DeterministicLocalOnnxSession::new(paths.clone())
            .with_mock_detections(vec![RawYoloDetection {
                local_bounds: RectI32 {
                    x: 10,
                    y: 20,
                    width: 40,
                    height: 24,
                },
                class_label: "button".to_string(),
                confidence: 0.94,
            }])
            .with_mock_ocr_label("Play");

        let mut engine =
            L4VisionEngine::with_session(L4VisionConfig::default(), mock_session).expect("ok");
        assert_eq!(engine.session().model_paths(), &paths);

        let dirty_rect = RectI32 {
            x: 300,
            y: 400,
            width: 120,
            height: 80,
        };
        let rgb = solid_rgb(120, 80, 30, 30, 40);
        let patch = engine
            .parse_non_accessible_dirty_rect(7, dirty_rect, &rgb, None, 0.15)
            .expect("inference ok");

        assert_eq!(patch.frame_id, 7);
        assert_eq!(patch.throttle_mode, ThrottleMode::FullVSync);
        assert_eq!(patch.detections.len(), 1);
        let det = &patch.detections[0];
        assert_eq!(
            det.bounds,
            RectI32 {
                x: 310,
                y: 420,
                width: 40,
                height: 24
            }
        );
        assert_eq!(det.class_label, "button");
        assert_eq!(det.ocr_text, "Play");
        assert!((det.confidence - 0.94).abs() < 1e-6);
    }

    #[test]
    fn test_post_action_transition_and_noop_detection() {
        let mut engine = L4VisionEngine::new(L4VisionConfig::default()).expect("valid config");
        let intent = dummy_intent();

        // 1. Visual no-op: identical pre/post 160x160 ROI -> post_ssim > 0.98, is_noop == true.
        let mut pre_rgb = solid_rgb(160, 160, 240, 240, 240);
        draw_box(&mut pre_rgb, 160, 40, 60, 80, 36, 30, 110, 230);
        let noop_verdict = engine
            .verify_post_action_transition(&pre_rgb, &pre_rgb, &intent)
            .expect("noop check ok");
        assert!(noop_verdict.post_ssim > 0.98);
        assert!(noop_verdict.is_noop);
        assert!(!noop_verdict.transition_valid);
        assert!(noop_verdict.semantic_cosine_distance < 1e-5);
        assert!((0.0..=1.0).contains(&noop_verdict.integrity_score));
        assert!(noop_verdict.peak_vram_bytes > 0);

        // 2. Real semantic transition: button toggles from blue to green + new badge.
        let mut post_rgb = solid_rgb(160, 160, 240, 240, 240);
        draw_box(&mut post_rgb, 160, 40, 60, 80, 36, 20, 185, 70);
        draw_box(&mut post_rgb, 160, 10, 10, 40, 40, 220, 50, 50);
        let tx_verdict = engine
            .verify_post_action_transition(&pre_rgb, &post_rgb, &intent)
            .expect("transition check ok");
        assert!(!tx_verdict.is_noop);
        assert!(tx_verdict.transition_valid);
        assert!(tx_verdict.semantic_cosine_distance > 0.01);
        assert!(tx_verdict.integrity_score > noop_verdict.integrity_score);
        assert!((0.0..=1.0).contains(&tx_verdict.integrity_score));
    }

    #[test]
    fn test_h4a_adaptive_roi_throttling_and_cadence_subsampling() {
        let mut engine = L4VisionEngine::new(L4VisionConfig::default()).expect("valid config");

        assert_eq!(engine.select_throttle_mode(0.25), ThrottleMode::FullVSync);
        assert_eq!(engine.select_throttle_mode(0.50), ThrottleMode::FullVSync);
        assert_eq!(
            engine.select_throttle_mode(0.65),
            ThrottleMode::IntentRoiBound
        );
        assert_eq!(
            engine.select_throttle_mode(0.85),
            ThrottleMode::SubsampledCadence {
                divisor: DEFAULT_SUBSAMPLE_DIVISOR
            }
        );

        // Moderate-high dirty area (0.65) -> IntentRoiBound clips dirty_rect to intent_roi.
        let dirty_rect = RectI32 {
            x: 0,
            y: 0,
            width: 200,
            height: 200,
        };
        let mut rgb = solid_rgb(200, 200, 250, 250, 250);
        // Contrast element inside intent_roi [100..180, 100..180].
        draw_box(&mut rgb, 200, 110, 110, 40, 40, 10, 10, 10);
        let intent_roi = RectI32 {
            x: 100,
            y: 100,
            width: 80,
            height: 80,
        };

        let roi_patch = engine
            .parse_non_accessible_dirty_rect(1, dirty_rect, &rgb, Some(intent_roi), 0.65)
            .expect("roi bound ok");
        assert_eq!(roi_patch.throttle_mode, ThrottleMode::IntentRoiBound);
        assert_eq!(roi_patch.source_dirty_rect, intent_roi);
        assert!(!roi_patch.detections.is_empty());
        for det in &roi_patch.detections {
            assert!(det.bounds.intersects(&intent_roi));
        }

        // Extreme dirty area (0.90) -> SubsampledCadence { divisor: 4 }.
        // Frame 1 (1 % 4 != 0) must be skipped immediately with 0 detections.
        let skipped_patch = engine
            .parse_non_accessible_dirty_rect(1, dirty_rect, &rgb, Some(intent_roi), 0.90)
            .expect("subsampled skip ok");
        assert_eq!(
            skipped_patch.throttle_mode,
            ThrottleMode::SubsampledCadence { divisor: 4 }
        );
        assert!(skipped_patch.detections.is_empty());

        // Frame 4 (4 % 4 == 0) executes on the ROI-bound crop.
        let sampled_patch = engine
            .parse_non_accessible_dirty_rect(4, dirty_rect, &rgb, Some(intent_roi), 0.90)
            .expect("subsampled execute ok");
        assert!(!sampled_patch.detections.is_empty());
    }

    #[test]
    fn test_real_latency_benchmark_within_l4_and_subframe_budgets() {
        let mut engine = L4VisionEngine::new(L4VisionConfig::default()).expect("valid config");
        let intent = dummy_intent();
        let rect = RectI32 {
            x: 0,
            y: 0,
            width: 160,
            height: 160,
        };
        let mut pre = solid_rgb(160, 160, 220, 220, 220);
        draw_box(&mut pre, 160, 30, 30, 60, 30, 20, 40, 180);
        let mut post = solid_rgb(160, 160, 220, 220, 220);
        draw_box(&mut post, 160, 30, 30, 60, 30, 20, 180, 60);

        let mut parse_ns = Vec::with_capacity(50);
        let mut verify_ns = Vec::with_capacity(50);

        for frame_id in 0..50u64 {
            let patch = engine
                .parse_non_accessible_dirty_rect(frame_id, rect, &pre, Some(rect), 0.25)
                .expect("parse ok");
            parse_ns.push(patch.inference_ns);

            let verdict = engine
                .verify_post_action_transition(&pre, &post, &intent)
                .expect("verify ok");
            verify_ns.push(verdict.verifier_ns);
        }

        parse_ns.sort_unstable();
        verify_ns.sort_unstable();
        let parse_p95 = parse_ns[(parse_ns.len() * 95) / 100];
        let verify_p95 = verify_ns[(verify_ns.len() * 95) / 100];

        assert!(
            parse_p95 < L4_P95_BUDGET_NS,
            "L4 parse p95 {} ns exceeded 33.3 ms budget",
            parse_p95
        );
        assert!(
            verify_p95 < SUBFRAME_BUDGET_NS,
            "L4 verifier p95 {} ns exceeded 16.6 ms budget",
            verify_p95
        );
    }
}
