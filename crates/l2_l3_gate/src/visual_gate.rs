use contracts::ContractError;

/// Standard Wang et al. (2004) SSIM dynamic-range stability constants for 8-bit luma (`L = 255`).
const SSIM_C1: f64 = (0.01_f64 * 255.0) * (0.01_f64 * 255.0);
const SSIM_C2: f64 = (0.03_f64 * 255.0) * (0.03_f64 * 255.0);

/// Computes the patch bounding box `[x0, x1) x [y0, y1)` of size `patch_size_px` centered
/// around `(cx, cy)`, clamped to `[0, width) x [0, height)`.
#[inline]
pub fn clamped_patch_bounds(
    width: u32,
    height: u32,
    cx: i32,
    cy: i32,
    patch_size_px: u32,
) -> (usize, usize, usize, usize) {
    let w = width as i64;
    let h = height as i64;
    let p = patch_size_px as i64;
    let half = p / 2;

    let x0 = if w <= p {
        0
    } else {
        (cx as i64 - half).clamp(0, w - p)
    } as usize;
    let y0 = if h <= p {
        0
    } else {
        (cy as i64 - half).clamp(0, h - p)
    } as usize;

    let x1 = (x0 + patch_size_px as usize).min(width as usize);
    let y1 = (y0 + patch_size_px as usize).min(height as usize);
    (x0, y0, x1, y1)
}

/// Computes local SSIM on a `patch_size_px x patch_size_px` window around `(cx, cy)`
/// using 8-way unrolled `u64` accumulation for SIMD auto-vectorization and zero heap overhead.
pub fn compute_local_patch_ssim(
    ref_luma: &[u8],
    live_luma: &[u8],
    width: u32,
    height: u32,
    cx: i32,
    cy: i32,
    patch_size_px: u32,
) -> Result<f32, ContractError> {
    if width == 0 || height == 0 {
        return Err(ContractError::InvalidConfig(
            "frame width and height must be > 0".to_string(),
        ));
    }
    if patch_size_px == 0 {
        return Err(ContractError::InvalidConfig(
            "patch_size_px must be > 0".to_string(),
        ));
    }
    let expected_len = (width as usize).saturating_mul(height as usize);
    if ref_luma.len() < expected_len || live_luma.len() < expected_len {
        return Err(ContractError::InvalidConfig(format!(
            "luma buffer length ({}, {}) smaller than width*height ({})",
            ref_luma.len(),
            live_luma.len(),
            expected_len
        )));
    }

    let (x0, y0, x1, y1) = clamped_patch_bounds(width, height, cx, cy, patch_size_px);
    if x1 <= x0 || y1 <= y0 {
        return Ok(0.0);
    }

    let stride = width as usize;
    let patch_w = x1 - x0;
    let patch_h = y1 - y0;
    let n = (patch_w * patch_h) as f64;

    let mut sum_x = 0u64;
    let mut sum_y = 0u64;
    let mut sum_xx = 0u64;
    let mut sum_yy = 0u64;
    let mut sum_xy = 0u64;

    for y in y0..y1 {
        let row_start = y * stride + x0;
        let r_row = &ref_luma[row_start..row_start + patch_w];
        let l_row = &live_luma[row_start..row_start + patch_w];

        let mut r_chunks = r_row.chunks_exact(8);
        let mut l_chunks = l_row.chunks_exact(8);

        for (rc, lc) in (&mut r_chunks).zip(&mut l_chunks) {
            for k in 0..8 {
                let x = rc[k] as u64;
                let yv = lc[k] as u64;
                sum_x += x;
                sum_y += yv;
                sum_xx += x * x;
                sum_yy += yv * yv;
                sum_xy += x * yv;
            }
        }

        for (&rx, &ly) in r_chunks.remainder().iter().zip(l_chunks.remainder()) {
            let x = rx as u64;
            let yv = ly as u64;
            sum_x += x;
            sum_y += yv;
            sum_xx += x * x;
            sum_yy += yv * yv;
            sum_xy += x * yv;
        }
    }

    let mu_x = (sum_x as f64) / n;
    let mu_y = (sum_y as f64) / n;
    let var_x = ((sum_xx as f64) / n - mu_x * mu_x).max(0.0);
    let var_y = ((sum_yy as f64) / n - mu_y * mu_y).max(0.0);
    let cov_xy = (sum_xy as f64) / n - mu_x * mu_y;

    let num = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov_xy + SSIM_C2);
    let den = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2);

    if den <= 0.0 {
        return Ok(1.0);
    }

    Ok((num / den).clamp(-1.0, 1.0) as f32)
}

/// Computes the global grayscale diff ratio: fraction of pixels where
/// `|ref_luma[i] - live_luma[i]| > noise_delta`.
pub fn compute_global_diff_ratio(
    ref_luma: &[u8],
    live_luma: &[u8],
    noise_delta: u8,
) -> Result<f32, ContractError> {
    if ref_luma.len() != live_luma.len() {
        return Err(ContractError::InvalidConfig(format!(
            "ref_luma len ({}) != live_luma len ({})",
            ref_luma.len(),
            live_luma.len()
        )));
    }
    if ref_luma.is_empty() {
        return Ok(0.0);
    }

    let mut changed = 0u64;
    let mut r_chunks = ref_luma.chunks_exact(8);
    let mut l_chunks = live_luma.chunks_exact(8);

    for (rc, lc) in (&mut r_chunks).zip(&mut l_chunks) {
        let mut c = 0u64;
        for k in 0..8 {
            c += (rc[k].abs_diff(lc[k]) > noise_delta) as u64;
        }
        changed += c;
    }

    for (&rx, &ly) in r_chunks.remainder().iter().zip(l_chunks.remainder()) {
        changed += (rx.abs_diff(ly) > noise_delta) as u64;
    }

    Ok(((changed as f64) / (ref_luma.len() as f64)) as f32)
}

/// Computes the target-centric perimeter ring grayscale diff ratio: fraction of pixels
/// in the ring surrounding the `inner_patch_px x inner_patch_px` target patch (expanded by
/// `ring_margin_px` on each side) where `|ref_luma[i] - live_luma[i]| > noise_delta`.
///
/// Unlike full-screen `compute_global_diff_ratio`, this ignores unrelated background window
/// churn (clocks, notifications, other monitors/windows) while still detecting modals or
/// overlays encroaching around the target.
pub fn compute_perimeter_ring_diff_ratio(
    ref_luma: &[u8],
    live_luma: &[u8],
    width: u32,
    height: u32,
    cx: i32,
    cy: i32,
    inner_patch_px: u32,
    ring_margin_px: u32,
    noise_delta: u8,
) -> Result<f32, ContractError> {
    if width == 0 || height == 0 {
        return Err(ContractError::InvalidConfig(
            "frame width and height must be > 0".to_string(),
        ));
    }
    let expected_len = (width as usize).saturating_mul(height as usize);
    if ref_luma.len() < expected_len || live_luma.len() < expected_len {
        return Err(ContractError::InvalidConfig(format!(
            "luma buffer length ({}, {}) smaller than width*height ({})",
            ref_luma.len(),
            live_luma.len(),
            expected_len
        )));
    }
    if ring_margin_px == 0 {
        return Ok(0.0);
    }

    let (ix0, iy0, ix1, iy1) = clamped_patch_bounds(width, height, cx, cy, inner_patch_px);
    let outer_px = inner_patch_px.saturating_add(ring_margin_px.saturating_mul(2));
    let (ox0, oy0, ox1, oy1) = clamped_patch_bounds(width, height, cx, cy, outer_px);

    let stride = width as usize;
    let mut changed = 0u64;
    let mut total = 0u64;

    for y in oy0..oy1 {
        let row_off = y * stride;
        let in_inner_y = y >= iy0 && y < iy1;
        for x in ox0..ox1 {
            if in_inner_y && x >= ix0 && x < ix1 {
                continue;
            }
            let idx = row_off + x;
            total += 1;
            changed += (ref_luma[idx].abs_diff(live_luma[idx]) > noise_delta) as u64;
        }
    }

    if total == 0 {
        return Ok(0.0);
    }
    Ok(((changed as f64) / (total as f64)) as f32)
}
