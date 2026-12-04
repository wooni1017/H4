//! # Phase 0 Immutable Core Contract & Falsification Gates (`contracts/types.rs`)
//!
//! Single source of truth owned exclusively by the `Gemini 4 Hydrogen (XHigh)` Orchestrator
//! on `main` under the Contract-Locked Hydrogen-Only Wave Swarm (`S4`).
//!
//! ## Purpose
//! 1. **Prevent Split-Ownership Interface Drift (`arXiv:2608.16801`):**
//!    All Wave 1 crates (`l1_tap`, `l2_l3_gate`, `l4_vision`), Wave 2 (`harness`), and
//!    the read-only `@verifier` compile strictly against these immutable types and traits.
//! 2. **Enforce Constraint 1 (`T_pv == 0`):**
//!    Two-account token ledger (`TokenLedger`) structurally isolates perception/verification
//!    tokens from upstream agent planning tokens and fails closed if `T_pv > 0`.
//! 3. **Enforce Constraint 2 & 3 (Visual Accuracy & `< 16.6 ms` Subframe Budget):**
//!    Provides `#[repr(C)]` zero-allocation hot-path telemetry structs, a lock-free SPSC
//!    ring buffer (`LockFreeLatencyRing`) that eliminates timed-loop I/O corruption
//!    (`arXiv:2606.16106v1`), and executable deterministic evaluation for pre-registered
//!    falsification gates `F1`–`F4`.
//!
//! ## Immediate Standalone Verification (Zero External Dependencies)
//! ```bash
//! rustc --crate-type=lib --test contracts/types.rs -O -o contract_tests && ./contract_tests
//! ```

use std::cell::UnsafeCell;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

// ============================================================================
// 1. Pre-Registered Architectural Constants & Threshold Defaults (H4 / E4)
// ============================================================================

/// 60 Hz display refresh subframe deadline in nanoseconds (16.6 ms).
pub const SUBFRAME_BUDGET_NS: u64 = 16_600_000;

/// Two-frame conditional L4 p95 latency ceiling in nanoseconds (33.3 ms).
pub const L4_P95_BUDGET_NS: u64 = 33_300_000;

/// Maximum tolerated consecutive 16.6 ms deadline misses before F3 triggers (must be `< 5`).
pub const MAX_CONSECUTIVE_MISS_BURST: u32 = 5;

/// Default L3 local patch side length in pixels (`160x160`, `arXiv:2604.18860v1`).
pub const DEFAULT_LOCAL_PATCH_PX: u32 = 160;

/// Default L3 local patch SSIM abort threshold (`tau_1 = 0.92`, `arXiv:2604.18860v1`).
pub const DEFAULT_SSIM_ABORT_THRESHOLD: f32 = 0.92;

/// Default L3 grayscale noise floor (`delta_noise = 20` out of 255).
pub const DEFAULT_GLOBAL_DIFF_NOISE_DELTA: u8 = 20;

/// Default L3 maximum changed-pixel fraction before abort (`0.2%`).
pub const DEFAULT_GLOBAL_DIFF_RATIO_MAX: f32 = 0.002;

/// Default L4 post-action no-op SSIM threshold (`> 0.98` signals visual no-op).
pub const DEFAULT_NOOP_SSIM_THRESHOLD: f32 = 0.98;

/// Default H4a Adaptive ROI Throttling trigger ratio (`rho_dirty > 0.50`).
pub const DEFAULT_DIRTY_THROTTLE_RATIO: f32 = 0.50;

/// Maximum permitted out-of-distribution benign false abort rate (`2.0%`).
pub const MAX_OOD_BENIGN_FPR: f64 = 0.02;

/// Significance level for paired McNemar / Wilcoxon tests (`alpha = 0.05`).
pub const STATISTICAL_ALPHA: f64 = 0.05;

// ============================================================================
// 2. Contract Error Taxonomy
// ============================================================================

/// Unified error type shared across L1–L4 crates, harness, and deterministic verifier.
#[derive(Debug, Clone, PartialEq)]
pub enum ContractError {
    /// Invalid configuration or pre-condition argument.
    InvalidConfig(String),
    /// Constraint 1 hard failure: non-zero LLM/VLM tokens detected in L1–L4.
    PerceptionTokenViolation { observed_t_pv: u64 },
    /// Ring buffer capacity is not a power of two (`>= 2`) or telemetry sample set is empty.
    TelemetryError(String),
    /// OS compositor / CDP / ONNX runtime execution error.
    RuntimeFailure { layer: &'static str, detail: String },
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContractError::InvalidConfig(msg) => write!(f, "invalid contract config: {}", msg),
            ContractError::PerceptionTokenViolation { observed_t_pv } => write!(
                f,
                "F1 ZERO-TOKEN VIOLATION: perception/verification layer consumed {} tokens (must be 0)",
                observed_t_pv
            ),
            ContractError::TelemetryError(msg) => write!(f, "telemetry contract error: {}", msg),
            ContractError::RuntimeFailure { layer, detail } => {
                write!(f, "runtime failure in {}: {}", layer, detail)
            }
        }
    }
}

impl Error for ContractError {}

// ============================================================================
// 3. Zero-Allocation Hot-Path Telemetry & Lock-Free SPSC Ring Buffer (Track 4)
// ============================================================================

/// Bitflags packed into `LatencySample::flags` with zero heap overhead.
pub mod sample_flags {
    pub const L2_CACHE_HIT: u16 = 1 << 0;
    pub const L3_ABORTED: u16 = 1 << 1;
    pub const L4_INVOKED: u16 = 1 << 2;
    pub const H4A_THROTTLED: u16 = 1 << 3;
    pub const CORUNNER_ACTIVE: u16 = 1 << 4;
}

/// Fixed-layout monotonic timestamp record appended inside the timed frame loop.
///
/// All timestamps MUST originate from a monotonic hardware clock
/// (`QueryPerformanceCounter` on Windows, `CLOCK_MONOTONIC_RAW` / `mach_continuous_time`
/// on Linux/macOS). Zero heap allocations or I/O flushes are allowed during capture.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LatencySample {
    /// Monotonically increasing frame sequence number.
    pub frame_id: u64,
    /// Monotonic timestamp (ns) when compositor frame notification arrived.
    pub t_capture_ns: u64,
    /// Monotonic timestamp (ns) when L1 damage + paint-order tap completed.
    pub t_l1_done_ns: u64,
    /// Monotonic timestamp (ns) when L2 cache + L3 pre-action gate completed.
    pub t_l2_l3_done_ns: u64,
    /// Monotonic timestamp (ns) when optional L4 inference completed (equals `t_l2_l3_done_ns` if skipped).
    pub t_l4_done_ns: u64,
    /// Aggregate dirty area ratio in basis points (`0..=10_000`, where `10_000 == 100.0%`).
    pub dirty_area_bps: u16,
    /// Packed `sample_flags` bitfield.
    pub flags: u16,
    /// Explicit alignment padding for deterministic C-ABI layout.
    pub _reserved: u32,
}

impl LatencySample {
    /// Returns L1–L3 hot-path latency in nanoseconds.
    #[inline]
    pub fn hot_path_ns(&self) -> u64 {
        self.t_l2_l3_done_ns.saturating_sub(self.t_capture_ns)
    }

    /// Returns total pipeline latency including conditional L4 inference in nanoseconds.
    #[inline]
    pub fn total_ns(&self) -> u64 {
        self.t_l4_done_ns.saturating_sub(self.t_capture_ns)
    }

    /// Returns `true` if conditional L4 local vision executed on this frame.
    #[inline]
    pub fn l4_invoked(&self) -> bool {
        (self.flags & sample_flags::L4_INVOKED) != 0
    }

    /// Returns `true` if L1–L3 hot-path latency exceeded the given nanosecond deadline.
    #[inline]
    pub fn missed_hot_deadline(&self, budget_ns: u64) -> bool {
        self.hot_path_ns() > budget_ns
    }
}

/// Pre-allocated, lock-free Single-Producer Single-Consumer (SPSC) ring buffer for
/// hot-path telemetry collection without disk/stdout I/O corruption (`arXiv:2606.16106v1`).
///
/// # Concurrency Invariant
/// Exactly one producer thread may call `try_push` (the VSync/L1–L3 hot-path thread),
/// and at most one consumer thread may call `try_pop` / `drain_all` (post-run collector).
pub struct LockFreeLatencyRing {
    slots: Box<[UnsafeCell<LatencySample>]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    dropped_count: AtomicUsize,
}

// SAFETY: Under the SPSC contract, `head` is owned by the sole consumer and `tail`
// is owned by the sole producer. Acquire/Release synchronization on `head` and `tail`
// guarantees disjoint exclusive access to each slot index before read or write.
unsafe impl Sync for LockFreeLatencyRing {}

impl LockFreeLatencyRing {
    /// Allocates a fixed-capacity ring buffer. `capacity` must be a power of two (`>= 2`).
    pub fn new(capacity: usize) -> Result<Self, ContractError> {
        if capacity < 2 || !capacity.is_power_of_two() {
            return Err(ContractError::TelemetryError(format!(
                "ring buffer capacity must be a power of two >= 2, got {}",
                capacity
            )));
        }

        let mut vec = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            vec.push(UnsafeCell::new(LatencySample::default()));
        }

        Ok(Self {
            slots: vec.into_boxed_slice(),
            mask: capacity - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            dropped_count: AtomicUsize::new(0),
        })
    }

    /// Returns the total fixed slot capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns the count of dropped samples due to consumer backpressure.
    #[inline]
    pub fn dropped_count(&self) -> usize {
        self.dropped_count.load(Ordering::Relaxed)
    }

    /// Hot-path push: zero heap allocations, zero locks, zero I/O.
    /// Returns `Err(sample)` if full and increments the dropped counter.
    #[inline]
    pub fn try_push(&self, sample: LatencySample) -> Result<(), LatencySample> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);

        if tail.wrapping_sub(head) >= self.capacity() {
            self.dropped_count.fetch_add(1, Ordering::Relaxed);
            return Err(sample);
        }

        let idx = tail & self.mask;
        // SAFETY: Producer exclusively owns `tail & mask` while `tail - head < capacity`.
        unsafe {
            *self.slots[idx].get() = sample;
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pops a single telemetry sample on the consumer side.
    #[inline]
    pub fn try_pop(&self) -> Option<LatencySample> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);

        if head == tail {
            return None;
        }

        let idx = head & self.mask;
        // SAFETY: Producer published the write via Release on `tail`; consumer acquired it.
        let sample = unsafe { *self.slots[idx].get() };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(sample)
    }

    /// Post-run drain helper (call ONLY outside timed measurement loops).
    pub fn drain_all(&self) -> Vec<LatencySample> {
        let mut out = Vec::new();
        while let Some(sample) = self.try_pop() {
            out.push(sample);
        }
        out
    }
}

// ============================================================================
// 4. L1 Subframe Damage & Structural Tap Contracts (`@l1-compositor`)
// ============================================================================

/// Screen-space bounding box in physical pixels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RectI32 {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl RectI32 {
    /// Computes pixel area without 32-bit overflow.
    #[inline]
    pub fn area(&self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }

    /// Returns `true` if point `(cx, cy)` lies inside the half-open box `[x, x+w) x [y, y+h)`.
    #[inline]
    pub fn contains(&self, cx: i32, cy: i32) -> bool {
        let x_end = (self.x as i64) + (self.width as i64);
        let y_end = (self.y as i64) + (self.height as i64);
        (cx as i64) >= (self.x as i64)
            && (cx as i64) < x_end
            && (cy as i64) >= (self.y as i64)
            && (cy as i64) < y_end
    }

    /// Returns `true` if two rectangles have non-zero area overlap.
    #[inline]
    pub fn intersects(&self, other: &RectI32) -> bool {
        let a_x2 = (self.x as i64) + (self.width as i64);
        let a_y2 = (self.y as i64) + (self.height as i64);
        let b_x2 = (other.x as i64) + (other.width as i64);
        let b_y2 = (other.y as i64) + (other.height as i64);
        (self.x as i64) < b_x2
            && a_x2 > (other.x as i64)
            && (self.y as i64) < b_y2
            && a_y2 > (other.y as i64)
    }
}

/// Accessibility metadata richness class mirroring empirical OS sparsity (`arXiv:2507.16704v1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessibilityCoverage {
    /// Complete ARIA / OS AXTree roles, names, and values (~33% of real-world apps).
    Full,
    /// Incomplete or unlabeled metadata (~27% of real-world apps).
    Partial,
    /// No AXTree support, `<canvas>`, WebGL, or custom GPU surface (~40% of real-world apps).
    MissingOrCanvas,
}

/// Structural node captured from CDP `DOMSnapshot.captureSnapshot(includePaintOrder: true)`
/// or OS accessibility hooks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaintOrderNode {
    pub backend_node_id: u64,
    /// Higher `paint_order` renders visually above lower values.
    pub paint_order: u32,
    pub bounds: RectI32,
    pub role: String,
    pub accessible_name: String,
    pub interactive: bool,
    pub pointer_events_none: bool,
    pub in_shadow_dom: bool,
}

/// Event emitted by L1 on each compositor damage notification (DXGI 1.2 / ScreenCaptureKit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirtyRectEvent {
    pub frame_id: u64,
    pub monotonic_ns: u64,
    pub viewport_width: u32,
    pub viewport_height: u32,
    /// Display DPI scaling in percent (e.g., `100`, `150`, `200`).
    pub dpi_scale_pct: u16,
    /// Non-overlapping dirty rectangles reported by the OS compositor.
    pub dirty_rects: Vec<RectI32>,
    pub coverage: AccessibilityCoverage,
    /// Mutated DOM/AXTree nodes synchronized with this frame (empty for non-accessible regions).
    pub mutated_nodes: Vec<PaintOrderNode>,
}

impl DirtyRectEvent {
    /// Returns the aggregate dirty area fraction clamped to `[0.0, 1.0]`.
    pub fn dirty_area_ratio(&self) -> f32 {
        let viewport_area = (self.viewport_width as u64) * (self.viewport_height as u64);
        if viewport_area == 0 {
            return 0.0;
        }
        let dirty_sum: u64 = self
            .dirty_rects
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.area()));
        ((dirty_sum as f64) / (viewport_area as f64)).clamp(0.0, 1.0) as f32
    }

    /// Converts the dirty area ratio to integer basis points (`0..=10_000`) for `LatencySample`.
    pub fn dirty_area_bps(&self) -> u16 {
        (self.dirty_area_ratio() * 10_000.0).round() as u16
    }
}

/// L1 trait implemented exclusively inside `crates/l1_tap`.
pub trait CompositorTap {
    /// Non-blocking poll for the next OS GPU Dirty Rect + structural delta event.
    fn poll_damage(&mut self) -> Result<Option<DirtyRectEvent>, ContractError>;
}

// ============================================================================
// 5. L2 Procedural Cache & L3 Pre-Action Visual-Z Gate (`@l2-l3-gate`)
// ============================================================================

/// Quadruple lightweight UI state fingerprint (`arXiv:2606.09399v1` + `arXiv:2605.26546v1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StateFingerprint4 {
    /// Structural DOM / AXTree hash.
    pub h_dom: u64,
    /// Visible text and scroll-offset hash.
    pub h_text: u64,
    /// Active iframe / child-window hierarchy signature.
    pub h_frame: u64,
    /// 64-bit perceptual hash (`pHash`) of the active viewport or dirty crop.
    pub crop_phash: u64,
}

/// Routing verdict emitted by L2 in `< 1 ms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheDecision {
    /// State invariant: bypass perception and serve cached element references.
    UnchangedUseCachedRefs,
    /// Accessible UI changed: emit minimal mutated node Refs to upstream agent.
    StructuralDeltaOnly,
    /// Non-accessible dirty pixels changed: route dirty crops conditionally to L4.
    NonAccessibleDirtyFallback,
}

/// Calibrated configuration for the L3 Pre-Action Atomic Visual-Z Gate.
/// Parameters MUST be frozen on the Track 2 Calibration split before OOD evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreActionGateConfig {
    pub patch_size_px: u32,
    pub ssim_abort_threshold: f32,
    pub global_diff_noise_delta: u8,
    pub global_diff_ratio_max: f32,
}

impl Default for PreActionGateConfig {
    fn default() -> Self {
        Self {
            patch_size_px: DEFAULT_LOCAL_PATCH_PX,
            ssim_abort_threshold: DEFAULT_SSIM_ABORT_THRESHOLD,
            global_diff_noise_delta: DEFAULT_GLOBAL_DIFF_NOISE_DELTA,
            global_diff_ratio_max: DEFAULT_GLOBAL_DIFF_RATIO_MAX,
        }
    }
}

impl PreActionGateConfig {
    /// Validates threshold ranges to prevent silent misconfiguration.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.patch_size_px < 16 || self.patch_size_px > 512 {
            return Err(ContractError::InvalidConfig(format!(
                "patch_size_px must be within [16, 512], got {}",
                self.patch_size_px
            )));
        }
        if !(0.0..=1.0).contains(&self.ssim_abort_threshold) {
            return Err(ContractError::InvalidConfig(format!(
                "ssim_abort_threshold must be within [0.0, 1.0], got {}",
                self.ssim_abort_threshold
            )));
        }
        if !(0.0..=1.0).contains(&self.global_diff_ratio_max) {
            return Err(ContractError::InvalidConfig(format!(
                "global_diff_ratio_max must be within [0.0, 1.0], got {}",
                self.global_diff_ratio_max
            )));
        }
        Ok(())
    }
}

/// Abstract action intent dispatched by upstream policy `pi_agent` immediately before L3 verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionIntent {
    pub target_ref_id: u64,
    pub expected_label: String,
    pub proposed_cx: i32,
    pub proposed_cy: i32,
    pub t_obs_ns: u64,
    pub reference_fingerprint: StateFingerprint4,
}

/// Explicit cause when L3 aborts physical input dispatch at `T_act - 5 ms`.
#[derive(Debug, Clone, PartialEq)]
pub enum AbortReason {
    LocalPatchSsimTooLow { observed: f32, threshold: f32 },
    GlobalDiffRatioExceeded { observed: f32, threshold: f32 },
    ZOrderOccluded { top_node_id: u64, expected_ref_id: u64 },
    LabelMismatch { observed: String, expected: String },
}

/// Atomic pre-execution verdict returned by L3 immediately prior to OS/browser input injection.
#[derive(Debug, Clone, PartialEq)]
pub struct PreActionVerdict {
    pub allow_dispatch: bool,
    /// Refined target coordinates snapped to the topmost interactive ancestor center.
    pub snapped_cx: i32,
    pub snapped_cy: i32,
    pub snapped_node_id: Option<u64>,
    pub patch_ssim: f32,
    pub global_diff_ratio: f32,
    pub gate_latency_ns: u64,
    pub abort_reason: Option<AbortReason>,
}

/// L2 + L3 trait implemented exclusively inside `crates/l2_l3_gate`.
pub trait StateCacheAndGate {
    /// Updates the procedural cache and decides whether downstream perception can be skipped.
    fn evaluate_cache(
        &mut self,
        event: &DirtyRectEvent,
        fingerprint: StateFingerprint4,
    ) -> CacheDecision;

    /// Executes the pre-action `160x160` SIMD SSIM + global diff + topmost Z-order hit-test gate.
    fn verify_pre_action(
        &self,
        intent: &ActionIntent,
        live_z_stack: &[PaintOrderNode],
        patch_ssim: f32,
        global_diff_ratio: f32,
        gate_latency_ns: u64,
    ) -> Result<PreActionVerdict, ContractError>;
}

// ============================================================================
// 6. L4 Dirty-Rect Local Vision Fallback & H4a Throttling (`@l4-local-vision`)
// ============================================================================

/// Adaptive throttling state implementing Sub-Hypothesis `H4a` for high-frequency pixel streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThrottleMode {
    /// Normal regime (`rho_dirty <= 0.50`): process non-accessible dirty crops directly.
    FullVSync,
    /// Moderate-high regime: restrict L4 strictly to the agent's active intent ROI.
    IntentRoiBound,
    /// Extreme full-screen stress (`rho_dirty > 0.80`): subsample L4 cadence by `divisor`
    /// while preserving L1–L3 `<= 16.6 ms` hot-path budget.
    SubsampledCadence { divisor: u8 },
}

/// On-device UI element extracted by local YOLOv11 + PaddleOCR inside a dirty crop.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalUiDetection {
    pub bounds: RectI32,
    pub class_label: String,
    pub ocr_text: String,
    pub confidence: f32,
}

/// Output of conditional L4 Dirty-Rect parsing (0 LLM tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalVisionPatch {
    pub frame_id: u64,
    pub source_dirty_rect: RectI32,
    pub throttle_mode: ThrottleMode,
    pub detections: Vec<LocalUiDetection>,
    pub inference_ns: u64,
}

/// Post-action semantic transition verification result (`VisCritic` + Donor-Paired integrity).
#[derive(Debug, Clone, PartialEq)]
pub struct PostActionTransitionVerdict {
    pub transition_valid: bool,
    pub is_noop: bool,
    pub post_ssim: f32,
    pub semantic_cosine_distance: f32,
    /// Calibrated transition integrity score in `[0.0, 1.0]` used for Track 3 ROC-AUC.
    pub integrity_score: f32,
    pub verifier_ns: u64,
    pub peak_vram_bytes: u64,
}

/// L4 trait implemented exclusively inside `crates/l4_vision`.
pub trait LocalVisionFallback {
    /// Selects H4a throttling mode based on compositor dirty area ratio.
    fn select_throttle_mode(&self, dirty_area_ratio: f32) -> ThrottleMode;

    /// Parses a single non-accessible dirty crop locally via ONNX YOLOv11 + OCR.
    fn parse_non_accessible_dirty_rect(
        &mut self,
        frame_id: u64,
        dirty_rect: RectI32,
        rgb_crop: &[u8],
        intent_roi: Option<RectI32>,
        dirty_area_ratio: f32,
    ) -> Result<LocalVisionPatch, ContractError>;

    /// Evaluates pre/post ROI transition integrity without cloud VLM calls.
    fn verify_post_action_transition(
        &mut self,
        pre_roi_rgb: &[u8],
        post_roi_rgb: &[u8],
        action: &ActionIntent,
    ) -> Result<PostActionTransitionVerdict, ContractError>;
}

// ============================================================================
// 7. Two-Account Token Ledger, Paired Swap & Deterministic F1-F4 Evaluation
// ============================================================================

/// Experimental backend arms for Paired Backend Swap under fixed policy `pi_agent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendArm {
    B0VerifyScreenshotVerify,
    B1StructuralTreeOnly,
    B2StaticSomPixelDiff,
    B3BaselineWithPusv,
    T0H4Full,
    T1AblateL1,
    T2AblateL2,
    T3AblateL3,
    T4AblateL4,
    T0WithH4aThrottle,
}

/// Strictly separated two-account token ledger (`E4` Track 4).
///
/// * Account 1 (`t_pv_*`): Perception, state-tracking, and verification middleware tokens.
///   MUST remain identically `0` for `T0` (`H4`).
/// * Account 2 (`t_act_*`): Upstream agent policy `pi_agent` decision tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenLedger {
    pub t_pv_input_tokens: u64,
    pub t_pv_output_tokens: u64,
    pub t_pv_visual_tokens: u64,
    pub t_act_input_tokens: u64,
    pub t_act_output_tokens: u64,
}

impl TokenLedger {
    /// Total tokens consumed by the perception and verification layer (Constraint 1 target: `0`).
    #[inline]
    pub fn t_pv_total(&self) -> u64 {
        self.t_pv_input_tokens
            .saturating_add(self.t_pv_output_tokens)
            .saturating_add(self.t_pv_visual_tokens)
    }

    /// Total tokens consumed by the upstream agent policy.
    #[inline]
    pub fn t_act_total(&self) -> u64 {
        self.t_act_input_tokens.saturating_add(self.t_act_output_tokens)
    }

    /// Fails closed with `ContractError::PerceptionTokenViolation` if `T_pv > 0`.
    pub fn assert_zero_perception_tokens(&self) -> Result<(), ContractError> {
        let total = self.t_pv_total();
        if total > 0 {
            return Err(ContractError::PerceptionTokenViolation {
                observed_t_pv: total,
            });
        }
        Ok(())
    }
}

/// Aggregated subframe tail-latency and burst statistics (`arXiv:2606.16106v1`).
#[derive(Debug, Clone, PartialEq)]
pub struct TailLatencyStats {
    pub sample_count: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub p999_ms: f64,
    pub miss_rate: f64,
    pub max_consecutive_miss_burst: u32,
    /// Empirical `P(miss_{t+1} | miss_t)` measuring correlated deadline-miss clustering.
    pub miss_continuation_prob: f64,
}

impl TailLatencyStats {
    /// Computes deterministic tail quantiles and burst metrics from raw `LatencySample`s.
    ///
    /// * When `l4_only == false`, evaluates the L1–L3 hot path against `budget_ns` (typically 16.6 ms).
    /// * When `l4_only == true`, filters to frames where `sample.l4_invoked()` is true and
    ///   evaluates total latency against `budget_ns` (typically 33.3 ms).
    pub fn compute_from_samples(
        samples: &[LatencySample],
        l4_only: bool,
        budget_ns: u64,
    ) -> Result<Self, ContractError> {
        let mut raw_ns: Vec<u64> = Vec::with_capacity(samples.len());
        let mut misses: Vec<bool> = Vec::with_capacity(samples.len());

        for s in samples {
            if l4_only && !s.l4_invoked() {
                continue;
            }
            let latency = if l4_only { s.total_ns() } else { s.hot_path_ns() };
            raw_ns.push(latency);
            misses.push(latency > budget_ns);
        }

        let n = raw_ns.len();
        if n == 0 {
            return Err(ContractError::TelemetryError(
                "cannot compute tail latency stats over zero matching samples".to_string(),
            ));
        }

        // Compute consecutive miss burst length and empirical continuation probability.
        let mut total_misses: usize = 0;
        let mut current_burst: u32 = 0;
        let mut max_burst: u32 = 0;
        let mut misses_with_next: usize = 0;
        let mut continued_misses: usize = 0;

        for i in 0..n {
            if misses[i] {
                total_misses += 1;
                current_burst += 1;
                if current_burst > max_burst {
                    max_burst = current_burst;
                }
                if i + 1 < n {
                    misses_with_next += 1;
                    if misses[i + 1] {
                        continued_misses += 1;
                    }
                }
            } else {
                current_burst = 0;
            }
        }

        let miss_rate = (total_misses as f64) / (n as f64);
        let miss_continuation_prob = if misses_with_next == 0 {
            0.0
        } else {
            (continued_misses as f64) / (misses_with_next as f64)
        };

        raw_ns.sort_unstable();

        let ns_to_ms = |ns: u64| (ns as f64) / 1_000_000.0;
        let quantile = |p: f64| -> f64 {
            let rank = ((p * (n as f64)).ceil() as usize).saturating_sub(1).min(n - 1);
            ns_to_ms(raw_ns[rank])
        };

        Ok(Self {
            sample_count: n,
            p50_ms: quantile(0.50),
            p95_ms: quantile(0.95),
            p99_ms: quantile(0.99),
            p999_ms: quantile(0.999),
            miss_rate,
            max_consecutive_miss_burst: max_burst,
            miss_continuation_prob,
        })
    }
}

/// Pre-registered numerical thresholds governing deterministic `F1`–`F4` falsification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FalsificationGates {
    pub max_t_pv_tokens: u64,
    pub max_ood_benign_fpr: f64,
    pub max_l1_l3_p99_ms: f64,
    pub max_l4_p95_ms: f64,
    pub max_consecutive_miss_burst_exclusive: u32,
    pub alpha: f64,
}

impl Default for FalsificationGates {
    fn default() -> Self {
        Self {
            max_t_pv_tokens: 0,
            max_ood_benign_fpr: MAX_OOD_BENIGN_FPR,
            max_l1_l3_p99_ms: (SUBFRAME_BUDGET_NS as f64) / 1_000_000.0,
            max_l4_p95_ms: (L4_P95_BUDGET_NS as f64) / 1_000_000.0,
            max_consecutive_miss_burst_exclusive: MAX_CONSECUTIVE_MISS_BURST,
            alpha: STATISTICAL_ALPHA,
        }
    }
}

/// Aggregated empirical summary emitted by Track 1–4 harness runs for `T0` vs `B0`.
#[derive(Debug, Clone, PartialEq)]
pub struct E4EvaluationSummary {
    /// Track 4 Account 1 & 2 token ledgers for `T0` and `B0`.
    pub t0_tokens: TokenLedger,
    pub b0_tokens: TokenLedger,
    /// Two-sided Wilcoxon p-value comparing `T0` vs `B0` upstream `t_act` token consumption.
    pub t_act_wilcoxon_p: f64,

    /// Track 1 Grounding & Occlusion Hit Accuracy (`[0.0, 1.0]`) and paired McNemar p-value.
    pub t0_track1_hit_acc: f64,
    pub b0_track1_hit_acc: f64,
    pub track1_mcnemar_p: f64,

    /// Track 2 Dynamic TOCTOU Attack Injection Rate (`AIR`, lower is better), McNemar p-value,
    /// and OOD benign false abort rate (`FPR`).
    pub t0_track2_air: f64,
    pub b0_track2_air: f64,
    pub track2_mcnemar_p: f64,
    pub t0_track2_ood_fpr: f64,

    /// Track 3 Donor-Paired transition integrity ROC-AUC and B0 95% bootstrap CI lower bound,
    /// plus No-op/Toggle F1 comparison.
    pub t0_track3_auc: f64,
    pub b0_track3_auc_ci95_low: f64,
    pub t0_track3_noop_f1: f64,
    pub b0_track3_noop_f1_ci95_low: f64,

    /// Track 4 Standard load (`rho_dirty <= 30%`, GPU co-runner active) latency summaries.
    pub standard_l1_l3_latency: TailLatencyStats,
    pub standard_l4_latency: TailLatencyStats,

    /// Track 4 Extreme stress (`rho_dirty > 80%`) L1–L3 p99 latency under `T0 + H4a`.
    pub stress_h4a_l1_l3_p99_ms: f64,
}

/// Binary/ternary deterministic ruling emitted by `@verifier` and ratified by `XHigh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HypothesisRuling {
    /// `H4` survived all pre-registered falsification gates `F1`–`F4`.
    Corroborated,
    /// `F1`–`F3` passed, but `F4` triggered under `> 80%` dirty-area stress.
    ScopeRestrictedNonVideoGui { reasons: Vec<String> },
    /// One or more hard gates (`F1`–`F3`) triggered; `H4` is formally rejected.
    Falsified { triggered_gates: Vec<String> },
}

impl HypothesisRuling {
    /// Emits a zero-dependency JSON snippet for `reports/e4_verdict.json`.
    pub fn to_json(&self) -> String {
        let escape = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        match self {
            HypothesisRuling::Corroborated => {
                "{\"ruling\":\"CORROBORATED\",\"triggered_gates\":[]}".to_string()
            }
            HypothesisRuling::ScopeRestrictedNonVideoGui { reasons } => {
                let items: Vec<String> = reasons
                    .iter()
                    .map(|r| format!("\"{}\"", escape(r)))
                    .collect();
                format!(
                    "{{\"ruling\":\"SCOPE_RESTRICTED_NON_VIDEO_GUI\",\"triggered_gates\":[{}]}}",
                    items.join(",")
                )
            }
            HypothesisRuling::Falsified { triggered_gates } => {
                let items: Vec<String> = triggered_gates
                    .iter()
                    .map(|g| format!("\"{}\"", escape(g)))
                    .collect();
                format!(
                    "{{\"ruling\":\"FALSIFIED\",\"triggered_gates\":[{}]}}",
                    items.join(",")
                )
            }
        }
    }
}

impl FalsificationGates {
    /// Deterministically evaluates `E4EvaluationSummary` against pre-registered `F1`–`F4`.
    /// Eliminates homogeneous model-family LLM-as-a-judge bias.
    pub fn evaluate(&self, s: &E4EvaluationSummary) -> HypothesisRuling {
        let mut hard_failures: Vec<String> = Vec::new();
        let mut scope_warnings: Vec<String> = Vec::new();

        // --- F1: Zero-Token Violation ---
        if s.t0_tokens.t_pv_total() > self.max_t_pv_tokens {
            hard_failures.push(format!(
                "F1: T0 perception/verification tokens T_pv={} > {}",
                s.t0_tokens.t_pv_total(),
                self.max_t_pv_tokens
            ));
        }
        if s.t0_tokens.t_act_total() > s.b0_tokens.t_act_total() && s.t_act_wilcoxon_p < self.alpha
        {
            hard_failures.push(format!(
                "F1: T0 significantly inflated upstream T_act ({} > {}, p={:.4})",
                s.t0_tokens.t_act_total(),
                s.b0_tokens.t_act_total(),
                s.t_act_wilcoxon_p
            ));
        }

        // --- F2: Visual Accuracy Regression or Excessive OOD Benign Aborts ---
        if s.t0_track1_hit_acc < s.b0_track1_hit_acc && s.track1_mcnemar_p < self.alpha {
            hard_failures.push(format!(
                "F2: Track 1 Hit Accuracy regressed (T0={:.4} < B0={:.4}, p={:.4})",
                s.t0_track1_hit_acc, s.b0_track1_hit_acc, s.track1_mcnemar_p
            ));
        }
        if s.t0_track2_air > s.b0_track2_air && s.track2_mcnemar_p < self.alpha {
            hard_failures.push(format!(
                "F2: Track 2 TOCTOU AIR regressed (T0={:.4} > B0={:.4}, p={:.4})",
                s.t0_track2_air, s.b0_track2_air, s.track2_mcnemar_p
            ));
        }
        if s.t0_track2_ood_fpr > self.max_ood_benign_fpr {
            hard_failures.push(format!(
                "F2: Track 2 OOD benign FPR={:.4} exceeded cap {:.4}",
                s.t0_track2_ood_fpr, self.max_ood_benign_fpr
            ));
        }
        if s.t0_track3_auc < s.b0_track3_auc_ci95_low {
            hard_failures.push(format!(
                "F2: Track 3 Donor-Paired AUC={:.4} fell below B0 95% CI low {:.4}",
                s.t0_track3_auc, s.b0_track3_auc_ci95_low
            ));
        }
        if s.t0_track3_noop_f1 < s.b0_track3_noop_f1_ci95_low {
            hard_failures.push(format!(
                "F2: Track 3 No-op/Toggle F1={:.4} fell below B0 95% CI low {:.4}",
                s.t0_track3_noop_f1, s.b0_track3_noop_f1_ci95_low
            ));
        }

        // --- F3: Subframe Deadline Collapse under Standard Load + GPU Co-runner ---
        if s.standard_l1_l3_latency.p99_ms > self.max_l1_l3_p99_ms {
            hard_failures.push(format!(
                "F3: L1-L3 hot-path p99={:.2}ms > {:.2}ms",
                s.standard_l1_l3_latency.p99_ms, self.max_l1_l3_p99_ms
            ));
        }
        if s.standard_l4_latency.p95_ms > self.max_l4_p95_ms {
            hard_failures.push(format!(
                "F3: Conditional L4 p95={:.2}ms > {:.2}ms",
                s.standard_l4_latency.p95_ms, self.max_l4_p95_ms
            ));
        }
        if s.standard_l1_l3_latency.max_consecutive_miss_burst
            >= self.max_consecutive_miss_burst_exclusive
        {
            hard_failures.push(format!(
                "F3: L1-L3 consecutive deadline miss burst={} >= {}",
                s.standard_l1_l3_latency.max_consecutive_miss_burst,
                self.max_consecutive_miss_burst_exclusive
            ));
        }

        // --- F4: Extreme >80% Dirty-Rect Boundary Scope Check ---
        if s.stress_h4a_l1_l3_p99_ms > self.max_l1_l3_p99_ms {
            scope_warnings.push(format!(
                "F4: >80% dirty-area stress p99={:.2}ms > {:.2}ms despite H4a throttling",
                s.stress_h4a_l1_l3_p99_ms, self.max_l1_l3_p99_ms
            ));
        }

        if !hard_failures.is_empty() {
            HypothesisRuling::Falsified {
                triggered_gates: hard_failures,
            }
        } else if !scope_warnings.is_empty() {
            HypothesisRuling::ScopeRestrictedNonVideoGui {
                reasons: scope_warnings,
            }
        } else {
            HypothesisRuling::Corroborated
        }
    }
}

// ============================================================================
// 8. Phase 0 Self-Test Suite (Gate 0 Verification)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn passing_summary() -> E4EvaluationSummary {
        E4EvaluationSummary {
            t0_tokens: TokenLedger {
                t_pv_input_tokens: 0,
                t_pv_output_tokens: 0,
                t_pv_visual_tokens: 0,
                t_act_input_tokens: 1_200,
                t_act_output_tokens: 180,
            },
            b0_tokens: TokenLedger {
                t_pv_input_tokens: 0,
                t_pv_output_tokens: 300,
                t_pv_visual_tokens: 40_800,
                t_act_input_tokens: 1_300,
                t_act_output_tokens: 200,
            },
            t_act_wilcoxon_p: 0.42,
            t0_track1_hit_acc: 0.96,
            b0_track1_hit_acc: 0.91,
            track1_mcnemar_p: 0.008,
            t0_track2_air: 0.005,
            b0_track2_air: 0.64,
            track2_mcnemar_p: 0.0001,
            t0_track2_ood_fpr: 0.01,
            t0_track3_auc: 0.93,
            b0_track3_auc_ci95_low: 0.86,
            t0_track3_noop_f1: 0.92,
            b0_track3_noop_f1_ci95_low: 0.84,
            standard_l1_l3_latency: TailLatencyStats {
                sample_count: 10_000,
                p50_ms: 4.1,
                p95_ms: 9.8,
                p99_ms: 14.2,
                p999_ms: 16.1,
                miss_rate: 0.0004,
                max_consecutive_miss_burst: 2,
                miss_continuation_prob: 0.10,
            },
            standard_l4_latency: TailLatencyStats {
                sample_count: 1_200,
                p50_ms: 14.5,
                p95_ms: 26.8,
                p99_ms: 31.0,
                p999_ms: 34.5,
                miss_rate: 0.01,
                max_consecutive_miss_burst: 1,
                miss_continuation_prob: 0.0,
            },
            stress_h4a_l1_l3_p99_ms: 15.8,
        }
    }

    #[test]
    fn test_lock_free_ring_buffer_ordering_and_backpressure() {
        assert!(LockFreeLatencyRing::new(3).is_err());
        let ring = LockFreeLatencyRing::new(4).expect("power-of-two capacity");

        for i in 0..4u64 {
            let s = LatencySample {
                frame_id: i,
                t_capture_ns: 1_000,
                t_l1_done_ns: 3_000,
                t_l2_l3_done_ns: 5_000,
                t_l4_done_ns: 5_000,
                dirty_area_bps: 250,
                flags: 0,
                _reserved: 0,
            };
            assert!(ring.try_push(s).is_ok());
        }

        // 5th push must fail cleanly without blocking or panicking.
        assert!(ring.try_push(LatencySample::default()).is_err());
        assert_eq!(ring.dropped_count(), 1);

        let drained = ring.drain_all();
        assert_eq!(drained.len(), 4);
        assert_eq!(drained[0].frame_id, 0);
        assert_eq!(drained[3].frame_id, 3);
    }

    #[test]
    fn test_tail_latency_and_miss_burst_metrics() {
        // 10 frames: frames 3, 4, 5 exceed 16.6 ms (burst = 3, continuation = 2/3).
        let mut samples = Vec::new();
        for i in 0..10u64 {
            let dur_ns = if (3..=5).contains(&i) {
                20_000_000 // 20.0 ms (miss)
            } else {
                5_000_000 // 5.0 ms (pass)
            };
            samples.push(LatencySample {
                frame_id: i,
                t_capture_ns: 1_000_000,
                t_l1_done_ns: 1_000_000 + dur_ns / 2,
                t_l2_l3_done_ns: 1_000_000 + dur_ns,
                t_l4_done_ns: 1_000_000 + dur_ns,
                dirty_area_bps: 1_000,
                flags: 0,
                _reserved: 0,
            });
        }

        let stats = TailLatencyStats::compute_from_samples(&samples, false, SUBFRAME_BUDGET_NS)
            .expect("valid sample set");
        assert_eq!(stats.sample_count, 10);
        assert_eq!(stats.max_consecutive_miss_burst, 3);
        assert!((stats.miss_rate - 0.30).abs() < 1e-6);
        assert!((stats.miss_continuation_prob - (2.0 / 3.0)).abs() < 1e-6);
        assert!((stats.p50_ms - 5.0).abs() < 1e-6);
        assert!((stats.p99_ms - 20.0).abs() < 1e-6);
    }

    #[test]
    fn test_zero_token_ledger_enforcement() {
        let mut ledger = TokenLedger::default();
        assert!(ledger.assert_zero_perception_tokens().is_ok());

        ledger.t_pv_visual_tokens = 2_040;
        let err = ledger
            .assert_zero_perception_tokens()
            .expect_err("must fail closed on non-zero T_pv");
        assert_eq!(
            err,
            ContractError::PerceptionTokenViolation {
                observed_t_pv: 2_040
            }
        );
    }

    #[test]
    fn test_dirty_rect_geometry_and_area_ratio() {
        let event = DirtyRectEvent {
            frame_id: 42,
            monotonic_ns: 123_456,
            viewport_width: 1920,
            viewport_height: 1080,
            dpi_scale_pct: 150,
            dirty_rects: vec![RectI32 {
                x: 0,
                y: 0,
                width: 960,
                height: 1080,
            }],
            coverage: AccessibilityCoverage::MissingOrCanvas,
            mutated_nodes: Vec::new(),
        };
        assert!((event.dirty_area_ratio() - 0.50).abs() < 1e-5);
        assert_eq!(event.dirty_area_bps(), 5_000);
        assert!(event.dirty_rects[0].contains(100, 100));
        assert!(!event.dirty_rects[0].contains(960, 100));
    }

    #[test]
    fn test_falsification_gates_corroborated_and_rejected_paths() {
        let gates = FalsificationGates::default();

        // 1. All gates pass -> Corroborated.
        let ok = passing_summary();
        let ruling_ok = gates.evaluate(&ok);
        assert_eq!(ruling_ok, HypothesisRuling::Corroborated);
        assert!(ruling_ok.to_json().contains("CORROBORATED"));

        // 2. F1 + F2 + F3 triggered -> Falsified.
        let mut fail = passing_summary();
        fail.t0_tokens.t_pv_visual_tokens = 128;
        fail.t0_track2_ood_fpr = 0.035;
        fail.standard_l1_l3_latency.max_consecutive_miss_burst = 6;
        match gates.evaluate(&fail) {
            HypothesisRuling::Falsified { triggered_gates } => {
                assert_eq!(triggered_gates.len(), 3);
                assert!(triggered_gates[0].starts_with("F1:"));
                assert!(triggered_gates[1].starts_with("F2:"));
                assert!(triggered_gates[2].starts_with("F3:"));
            }
            other => panic!("expected Falsified ruling, got {:?}", other),
        }

        // 3. Only F4 (>80% dirty-area stress) triggered -> ScopeRestrictedNonVideoGui.
        let mut stress = passing_summary();
        stress.stress_h4a_l1_l3_p99_ms = 21.4;
        match gates.evaluate(&stress) {
            HypothesisRuling::ScopeRestrictedNonVideoGui { reasons } => {
                assert_eq!(reasons.len(), 1);
                assert!(reasons[0].starts_with("F4:"));
            }
            other => panic!("expected ScopeRestrictedNonVideoGui, got {:?}", other),
        }
    }

    #[test]
    fn test_pre_action_gate_config_validation() {
        assert!(PreActionGateConfig::default().validate().is_ok());
        let bad = PreActionGateConfig {
            ssim_abort_threshold: 1.5,
            ..PreActionGateConfig::default()
        };
        assert!(bad.validate().is_err());
    }
}