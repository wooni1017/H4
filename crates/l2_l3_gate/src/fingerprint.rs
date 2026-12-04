use contracts::{PaintOrderNode, RectI32, StateFingerprint4};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv_write_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv_write_u64(hash: u64, val: u64) -> u64 {
    fnv_write_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv_write_u32(hash: u64, val: u32) -> u64 {
    fnv_write_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv_write_i32(hash: u64, val: i32) -> u64 {
    fnv_write_bytes(hash, &val.to_le_bytes())
}

/// Computes `h_dom`: structural DOM / AXTree hash over `PaintOrderNode` topology.
pub fn compute_h_dom(nodes: &[PaintOrderNode]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv_write_u64(h, nodes.len() as u64);
    for node in nodes {
        h = fnv_write_u64(h, node.backend_node_id);
        h = fnv_write_u32(h, node.paint_order);
        h = fnv_write_i32(h, node.bounds.x);
        h = fnv_write_i32(h, node.bounds.y);
        h = fnv_write_u32(h, node.bounds.width);
        h = fnv_write_u32(h, node.bounds.height);
        h = fnv_write_u64(h, node.role.len() as u64);
        h = fnv_write_bytes(h, node.role.as_bytes());
        let flags = (node.interactive as u8)
            | ((node.pointer_events_none as u8) << 1)
            | ((node.in_shadow_dom as u8) << 2);
        h = fnv_write_bytes(h, &[flags]);
    }
    h
}

/// Computes `h_text`: visible text and scroll-offset hash.
pub fn compute_h_text(nodes: &[PaintOrderNode], scroll_x: i32, scroll_y: i32) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv_write_i32(h, scroll_x);
    h = fnv_write_i32(h, scroll_y);
    h = fnv_write_u64(h, nodes.len() as u64);
    for node in nodes {
        h = fnv_write_u64(h, node.backend_node_id);
        h = fnv_write_u64(h, node.accessible_name.len() as u64);
        h = fnv_write_bytes(h, node.accessible_name.as_bytes());
    }
    h
}

/// Computes `h_frame`: active iframe / child-window hierarchy signature.
pub fn compute_h_frame(frame_hierarchy: &[&str]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv_write_u64(h, frame_hierarchy.len() as u64);
    for frame_id in frame_hierarchy {
        h = fnv_write_u64(h, frame_id.len() as u64);
        h = fnv_write_bytes(h, frame_id.as_bytes());
    }
    h
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) of the specified crop (or full frame if `None`)
/// from an 8-bit grayscale luma buffer (`width * height`).
///
/// Uses a zero-heap-allocation 32x32 box-downsampled separable 2D DCT and thresholds the
/// top-left 8x8 low-frequency coefficients against their mean.
pub fn compute_crop_phash(
    luma: &[u8],
    width: u32,
    height: u32,
    crop: Option<RectI32>,
) -> u64 {
    if width == 0 || height == 0 || luma.len() < (width as usize).saturating_mul(height as usize) {
        return 0;
    }

    let (rx, ry, rw, rh) = match crop {
        Some(r) => {
            let x0 = (r.x as i64).clamp(0, width as i64) as usize;
            let y0 = (r.y as i64).clamp(0, height as i64) as usize;
            let x1 = ((r.x as i64) + (r.width as i64))
                .max(0)
                .min(width as i64) as usize;
            let y1 = ((r.y as i64) + (r.height as i64))
                .max(0)
                .min(height as i64) as usize;
            if x1 <= x0 || y1 <= y0 {
                return 0;
            }
            (x0, y0, x1 - x0, y1 - y0)
        }
        None => (0, 0, width as usize, height as usize),
    };

    const N: usize = 32;
    const K: usize = 8;
    let stride = width as usize;

    // 1. Downsample crop to 32x32 grayscale via nearest/box sampling on stack.
    let mut grid = [0.0f32; N * N];
    for gy in 0..N {
        let sy0 = ry + (gy * rh) / N;
        let sy1 = (ry + ((gy + 1) * rh) / N).max(sy0 + 1).min(ry + rh);
        for gx in 0..N {
            let sx0 = rx + (gx * rw) / N;
            let sx1 = (rx + ((gx + 1) * rw) / N).max(sx0 + 1).min(rx + rw);
            let mut sum = 0u32;
            let mut cnt = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * stride;
                for sx in sx0..sx1 {
                    sum += luma[row_off + sx] as u32;
                    cnt += 1;
                }
            }
            grid[gy * N + gx] = (sum as f32) / (cnt.max(1) as f32);
        }
    }

    // 2. Separable 2D DCT-II: first 8 horizontal frequencies for all 32 rows.
    let mut row_dct = [0.0f32; N * K];
    let scale = core::f32::consts::PI / (N as f32);
    for y in 0..N {
        let row = &grid[y * N..(y + 1) * N];
        for u in 0..K {
            let mut acc = 0.0f32;
            let u_f = u as f32;
            for x in 0..N {
                let angle = ((x as f32) + 0.5) * u_f * scale;
                acc += row[x] * angle.cos();
            }
            row_dct[y * K + u] = acc;
        }
    }

    // 3. Vertical DCT-II for top-left 8x8 frequencies.
    let mut dct_8x8 = [0.0f32; K * K];
    for v in 0..K {
        let v_f = v as f32;
        for u in 0..K {
            let mut acc = 0.0f32;
            for y in 0..N {
                let angle = ((y as f32) + 0.5) * v_f * scale;
                acc += row_dct[y * K + u] * angle.cos();
            }
            dct_8x8[v * K + u] = acc;
        }
    }

    // 4. Threshold 64 coefficients against mean of AC coefficients (excluding DC [0,0]).
    let mut ac_sum = 0.0f32;
    for idx in 1..(K * K) {
        ac_sum += dct_8x8[idx];
    }
    let ac_mean = ac_sum / ((K * K - 1) as f32);

    let mut phash = 0u64;
    for idx in 0..(K * K) {
        if dct_8x8[idx] > ac_mean {
            phash |= 1u64 << idx;
        }
    }
    phash
}

/// Computes the complete 4-part `StateFingerprint4` for L2 procedural state caching.
pub fn compute_fingerprint4(
    nodes: &[PaintOrderNode],
    scroll_x: i32,
    scroll_y: i32,
    frame_hierarchy: &[&str],
    luma: &[u8],
    width: u32,
    height: u32,
    crop: Option<RectI32>,
) -> StateFingerprint4 {
    StateFingerprint4 {
        h_dom: compute_h_dom(nodes),
        h_text: compute_h_text(nodes, scroll_x, scroll_y),
        h_frame: compute_h_frame(frame_hierarchy),
        crop_phash: compute_crop_phash(luma, width, height, crop),
    }
}
