//! Post-Action Transition Verifier (`VisCritic` + No-op SSIM detector).
//!
//! Compares pre-action and post-action ROI RGB crops in a lightweight Siamese
//! latent feature space (`semantic_cosine_distance`) augmented with a high-SSIM
//! no-op detector (`post_ssim > 0.98`), emitting a calibrated `integrity_score`
//! in `[0.0, 1.0]` with zero cloud VLM tokens (`T_pv == 0`).

use std::time::Instant;

use contracts::{ActionIntent, ContractError, PostActionTransitionVerdict};

use crate::onnx_session::OnnxVisionSession;

/// Computes grayscale luminance SSIM between two equal-length RGB24 buffers.
///
/// Uses standard luminance weights (`0.299 R + 0.587 G + 0.114 B`) on `[0, 255]`
/// with `C1 = (0.01 * 255)^2` and `C2 = (0.03 * 255)^2`.
pub fn compute_rgb_ssim(pre_rgb: &[u8], post_rgb: &[u8]) -> Result<f32, ContractError> {
    if pre_rgb.is_empty() || post_rgb.is_empty() {
        return Err(ContractError::InvalidConfig(
            "pre_roi_rgb and post_roi_rgb must be non-empty".to_string(),
        ));
    }
    if pre_rgb.len() != post_rgb.len() {
        return Err(ContractError::InvalidConfig(format!(
            "pre/post ROI buffer length mismatch: {} vs {}",
            pre_rgb.len(),
            post_rgb.len()
        )));
    }
    if pre_rgb.len() % 3 != 0 {
        return Err(ContractError::InvalidConfig(format!(
            "RGB24 buffer length must be divisible by 3, got {}",
            pre_rgb.len()
        )));
    }

    let n = (pre_rgb.len() / 3) as f64;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_x2 = 0.0f64;
    let mut sum_y2 = 0.0f64;
    let mut sum_xy = 0.0f64;

    for (a, b) in pre_rgb.chunks_exact(3).zip(post_rgb.chunks_exact(3)) {
        let lx = 0.299 * (a[0] as f64) + 0.587 * (a[1] as f64) + 0.114 * (a[2] as f64);
        let ly = 0.299 * (b[0] as f64) + 0.587 * (b[1] as f64) + 0.114 * (b[2] as f64);
        sum_x += lx;
        sum_y += ly;
        sum_x2 += lx * lx;
        sum_y2 += ly * ly;
        sum_xy += lx * ly;
    }

    let mu_x = sum_x / n;
    let mu_y = sum_y / n;
    let var_x = (sum_x2 / n - mu_x * mu_x).max(0.0);
    let var_y = (sum_y2 / n - mu_y * mu_y).max(0.0);
    let cov_xy = sum_xy / n - mu_x * mu_y;

    const C1: f64 = 6.5025; // (0.01 * 255)^2
    const C2: f64 = 58.5225; // (0.03 * 255)^2

    let num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov_xy + C2);
    let den = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);

    if den <= 0.0 {
        return Ok(1.0);
    }
    Ok((num / den).clamp(0.0, 1.0) as f32)
}

/// Computes cosine distance `1.0 - cosine_similarity(a, b)` clamped to `[0.0, 2.0]`.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 {
        return 0.0;
    }
    let sim = (dot / denom).clamp(-1.0, 1.0);
    (1.0 - sim).clamp(0.0, 2.0) as f32
}

/// Infers a balanced `(width, height)` pair from a flat pixel count when
/// explicit dimensions are not passed in [`contracts::LocalVisionFallback::verify_post_action_transition`].
pub(crate) fn infer_roi_dimensions(pixel_count: usize) -> (u32, u32) {
    let root = (pixel_count as f64).sqrt() as usize;
    for h in (1..=root).rev() {
        if pixel_count % h == 0 {
            let w = pixel_count / h;
            return (w as u32, h as u32);
        }
    }
    (pixel_count as u32, 1)
}

/// Executes Siamese latent feature comparison + SSIM > threshold no-op detection.
pub(crate) fn verify_transition<S: OnnxVisionSession>(
    session: &mut S,
    pre_roi_rgb: &[u8],
    post_roi_rgb: &[u8],
    _action: &ActionIntent,
    noop_ssim_threshold: f32,
    min_transition_integrity: f32,
) -> Result<PostActionTransitionVerdict, ContractError> {
    let t0 = Instant::now();

    let post_ssim = compute_rgb_ssim(pre_roi_rgb, post_roi_rgb)?;
    let pixel_count = pre_roi_rgb.len() / 3;
    let (w, h) = infer_roi_dimensions(pixel_count);

    let pre_emb = session.embed_patch(pre_roi_rgb, w, h)?;
    let post_emb = session.embed_patch(post_roi_rgb, w, h)?;
    let semantic_cosine_distance = cosine_distance(&pre_emb, &post_emb);

    let is_noop = post_ssim > noop_ssim_threshold;

    // Calibrated [0.0, 1.0] transition integrity score:
    // Combine latent semantic distance and visual change (1 - SSIM).
    let raw_signal =
        (0.70 * (semantic_cosine_distance * 4.0).min(1.0)) + (0.30 * ((1.0 - post_ssim) * 4.0).min(1.0));
    let integrity_score = if is_noop {
        (raw_signal * 0.15).clamp(0.0, 1.0)
    } else {
        raw_signal.clamp(0.0, 1.0)
    };

    let transition_valid = !is_noop && integrity_score >= min_transition_integrity;
    let verifier_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;

    Ok(PostActionTransitionVerdict {
        transition_valid,
        is_noop,
        post_ssim,
        semantic_cosine_distance,
        integrity_score,
        verifier_ns,
        peak_vram_bytes: session.peak_vram_bytes(),
    })
}
