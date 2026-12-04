//! On-device ONNX Runtime session abstraction for L4 Local Vision Fallback.
//!
//! Supports local YOLOv11 UI element detection, PaddleOCR text recognition,
//! and lightweight Siamese latent patch embedding without any cloud VLM calls
//! (`T_pv == 0`). Includes [`DeterministicLocalOnnxSession`] for CI and
//! offline execution without external model downloads.

use std::path::PathBuf;

use contracts::{ContractError, RectI32};

/// Configured local ONNX model paths for the L4 on-device vision pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxModelPaths {
    /// Local path to the YOLOv11 UI element detector ONNX model.
    pub yolo_v11_ui_path: PathBuf,
    /// Local path to the PaddleOCR ONNX recognition model.
    pub paddle_ocr_path: PathBuf,
    /// Optional local path to the Siamese transition verifier ONNX model.
    pub siamese_embedder_path: Option<PathBuf>,
}

impl Default for OnnxModelPaths {
    fn default() -> Self {
        Self {
            yolo_v11_ui_path: PathBuf::from("models/yolov11_ui_detector.onnx"),
            paddle_ocr_path: PathBuf::from("models/paddleocr_rec.onnx"),
            siamese_embedder_path: Some(PathBuf::from("models/siamese_patch_embedder.onnx")),
        }
    }
}

/// Raw bounding-box detection emitted by the local YOLOv11 UI detector.
#[derive(Debug, Clone, PartialEq)]
pub struct RawYoloDetection {
    /// Bounding box in crop-local pixel coordinates `[0, crop_w) x [0, crop_h)`.
    pub local_bounds: RectI32,
    /// Predicted UI element class (e.g., `"button"`, `"input"`, `"canvas_widget"`).
    pub class_label: String,
    /// Detector confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Trait abstracting an on-device ONNX Runtime session for L4 inference.
///
/// Production deployments can wrap `ort::Session` with DirectML/CoreML/CUDA
/// execution providers, while CI uses [`DeterministicLocalOnnxSession`].
pub trait OnnxVisionSession {
    /// Returns the configured local ONNX model paths.
    fn model_paths(&self) -> &OnnxModelPaths;

    /// Runs local YOLOv11 UI element detection strictly over `rgb_crop`.
    fn detect_ui_elements(
        &mut self,
        rgb_crop: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<RawYoloDetection>, ContractError>;

    /// Runs local PaddleOCR over a detected sub-region inside `rgb_crop`.
    fn recognize_ocr(
        &mut self,
        rgb_crop: &[u8],
        crop_width: u32,
        crop_height: u32,
        local_box: RectI32,
    ) -> Result<String, ContractError>;

    /// Extracts an L2-normalized latent feature embedding for an RGB ROI patch.
    fn embed_patch(
        &mut self,
        rgb_crop: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, ContractError>;

    /// Returns the peak device/arena memory observed in bytes.
    fn peak_vram_bytes(&self) -> u64;
}

/// Deterministic, zero-download local ONNX session for CI and fallback execution.
///
/// Performs lightweight pixel-domain UI region detection, deterministic OCR
/// stubbing/signature extraction, and 64-D spatial-gradient latent patch embedding
/// in microseconds without network access or cloud VLM calls.
#[derive(Debug, Clone)]
pub struct DeterministicLocalOnnxSession {
    paths: OnnxModelPaths,
    mock_detections: Option<Vec<RawYoloDetection>>,
    mock_ocr_label: Option<String>,
    peak_vram_bytes: u64,
    base_model_vram_bytes: u64,
}

impl DeterministicLocalOnnxSession {
    /// CI-ONLY SIMULATED VRAM FORMULA: never used by [`crate::OnnxRuntimeSession`] or
    /// `--mode real-hardware`. Simulated footprint (~24 MiB) for offline unit tests.
    pub const DEFAULT_BASE_VRAM_BYTES: u64 = 24 * 1024 * 1024;

    /// Creates a new deterministic local session with the given ONNX model paths.
    pub fn new(paths: OnnxModelPaths) -> Self {
        Self {
            paths,
            mock_detections: None,
            mock_ocr_label: None,
            peak_vram_bytes: Self::DEFAULT_BASE_VRAM_BYTES,
            base_model_vram_bytes: Self::DEFAULT_BASE_VRAM_BYTES,
        }
    }

    /// Configures deterministic mock detections for controlled CI unit tests.
    pub fn with_mock_detections(mut self, detections: Vec<RawYoloDetection>) -> Self {
        self.mock_detections = Some(detections);
        self
    }

    /// Configures a deterministic mock OCR string for controlled CI unit tests.
    pub fn with_mock_ocr_label(mut self, label: impl Into<String>) -> Self {
        self.mock_ocr_label = Some(label.into());
        self
    }

    fn record_tensor_vram(&mut self, rgb_len: usize) {
        // Estimate activation tensor overhead (RGB -> FP16 NCHW + intermediate feature maps).
        let activation_bytes = (rgb_len as u64).saturating_mul(16);
        let total = self.base_model_vram_bytes.saturating_add(activation_bytes);
        if total > self.peak_vram_bytes {
            self.peak_vram_bytes = total;
        }
    }
}

impl Default for DeterministicLocalOnnxSession {
    fn default() -> Self {
        Self::new(OnnxModelPaths::default())
    }
}

/// Validates that `rgb` has exact byte length `width * height * 3` and non-zero dimensions.
pub(crate) fn validate_rgb_buffer(
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<(), ContractError> {
    if width == 0 || height == 0 {
        return Err(ContractError::InvalidConfig(format!(
            "RGB crop dimensions must be non-zero, got {}x{}",
            width, height
        )));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            ContractError::InvalidConfig("RGB crop dimensions overflow usize".to_string())
        })?;
    if rgb.len() != expected {
        return Err(ContractError::InvalidConfig(format!(
            "RGB buffer length mismatch: expected {} bytes for {}x{}, got {}",
            expected,
            width,
            height,
            rgb.len()
        )));
    }
    Ok(())
}

impl OnnxVisionSession for DeterministicLocalOnnxSession {
    fn model_paths(&self) -> &OnnxModelPaths {
        &self.paths
    }

    fn detect_ui_elements(
        &mut self,
        rgb_crop: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<RawYoloDetection>, ContractError> {
        validate_rgb_buffer(rgb_crop, width, height)?;
        self.record_tensor_vram(rgb_crop.len());

        if let Some(ref mock) = self.mock_detections {
            return Ok(mock
                .iter()
                .filter(|d| {
                    d.local_bounds.width > 0
                        && d.local_bounds.height > 0
                        && d.local_bounds.x >= 0
                        && d.local_bounds.y >= 0
                        && (d.local_bounds.x as u32).saturating_add(d.local_bounds.width) <= width
                        && (d.local_bounds.y as u32).saturating_add(d.local_bounds.height)
                            <= height
                })
                .cloned()
                .collect());
        }

        // Fast deterministic coarse-grid contrast/edge detector for synthetic/real crops.
        // Divides the crop into a 4x4 grid and emits a detection for any cell with
        // significant luminance variance (e.g., UI controls rendered on a canvas).
        let cols = 4u32.min(width);
        let rows = 4u32.min(height);
        let cell_w = (width / cols).max(1);
        let cell_h = (height / rows).max(1);
        let stride = (width as usize) * 3;
        let mut detections = Vec::new();

        for r in 0..rows {
            for c in 0..cols {
                let x0 = c * cell_w;
                let y0 = r * cell_h;
                let x1 = if c + 1 == cols { width } else { x0 + cell_w };
                let y1 = if r + 1 == rows { height } else { y0 + cell_h };

                let mut min_luma = 255u8;
                let mut max_luma = 0u8;
                let mut count = 0u32;

                // Sample every 2nd pixel for speed.
                let mut y = y0;
                while y < y1 {
                    let row_off = (y as usize) * stride;
                    let mut x = x0;
                    while x < x1 {
                        let idx = row_off + (x as usize) * 3;
                        let r_px = rgb_crop[idx] as u32;
                        let g_px = rgb_crop[idx + 1] as u32;
                        let b_px = rgb_crop[idx + 2] as u32;
                        let luma = ((r_px * 77 + g_px * 150 + b_px * 29) >> 8) as u8;
                        if luma < min_luma {
                            min_luma = luma;
                        }
                        if luma > max_luma {
                            max_luma = luma;
                        }
                        count += 1;
                        x += 2;
                    }
                    y += 2;
                }

                let contrast = max_luma.saturating_sub(min_luma);
                if count > 0 && contrast >= 32 {
                    let confidence = (0.55 + (contrast as f32 / 255.0) * 0.40).min(0.95);
                    detections.push(RawYoloDetection {
                        local_bounds: RectI32 {
                            x: x0 as i32,
                            y: y0 as i32,
                            width: x1 - x0,
                            height: y1 - y0,
                        },
                        class_label: "canvas_control".to_string(),
                        confidence,
                    });
                }
            }
        }

        Ok(detections)
    }

    fn recognize_ocr(
        &mut self,
        rgb_crop: &[u8],
        crop_width: u32,
        crop_height: u32,
        local_box: RectI32,
    ) -> Result<String, ContractError> {
        validate_rgb_buffer(rgb_crop, crop_width, crop_height)?;
        if let Some(ref label) = self.mock_ocr_label {
            return Ok(label.clone());
        }

        let x0 = local_box.x.max(0) as u32;
        let y0 = local_box.y.max(0) as u32;
        let x1 = x0.saturating_add(local_box.width).min(crop_width);
        let y1 = y0.saturating_add(local_box.height).min(crop_height);
        if x0 >= x1 || y0 >= y1 {
            return Ok(String::new());
        }

        // Compute mean RGB inside the detected box to produce a deterministic tag.
        let stride = (crop_width as usize) * 3;
        let mut sum_luma: u64 = 0;
        let mut samples: u64 = 0;
        let mut y = y0;
        while y < y1 {
            let row_off = (y as usize) * stride;
            let mut x = x0;
            while x < x1 {
                let idx = row_off + (x as usize) * 3;
                let luma = (rgb_crop[idx] as u64 * 77
                    + rgb_crop[idx + 1] as u64 * 150
                    + rgb_crop[idx + 2] as u64 * 29)
                    >> 8;
                sum_luma += luma;
                samples += 1;
                x += 2;
            }
            y += 2;
        }
        let mean_luma = if samples > 0 { sum_luma / samples } else { 0 };
        Ok(format!("ui_region_{}x{}_l{}", x1 - x0, y1 - y0, mean_luma))
    }

    fn embed_patch(
        &mut self,
        rgb_crop: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, ContractError> {
        validate_rgb_buffer(rgb_crop, width, height)?;
        self.record_tensor_vram(rgb_crop.len());
        Ok(compute_latent_patch_embedding(rgb_crop, width, height))
    }

    fn peak_vram_bytes(&self) -> u64 {
        self.peak_vram_bytes
    }
}

/// Computes a 64-dimensional L2-normalized latent feature vector over an RGB24 patch:
/// - 48 dims: 4x4 spatial grid mean R, G, B normalized to `[0.0, 1.0]`
/// - 16 dims: 4x4 spatial grid horizontal/vertical luminance gradient energy
pub(crate) fn compute_latent_patch_embedding(rgb: &[u8], width: u32, height: u32) -> Vec<f32> {
    let mut feat = vec![0.0f32; 64];
    let w = width as usize;
    let h = height as usize;
    let stride = w * 3;

    for gy in 0..4usize {
        let y0 = (gy * h) / 4;
        let y1 = (((gy + 1) * h) / 4).max(y0 + 1).min(h);
        for gx in 0..4usize {
            let x0 = (gx * w) / 4;
            let x1 = (((gx + 1) * w) / 4).max(x0 + 1).min(w);

            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut grad_sum = 0.0f32;
            let mut count = 0.0f32;

            for y in y0..y1 {
                let row = y * stride;
                for x in x0..x1 {
                    let idx = row + x * 3;
                    let r = rgb[idx] as f32 / 255.0;
                    let g = rgb[idx + 1] as f32 / 255.0;
                    let b = rgb[idx + 2] as f32 / 255.0;
                    sum_r += r;
                    sum_g += g;
                    sum_b += b;

                    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                    let right_luma = if x + 1 < w {
                        let ridx = row + (x + 1) * 3;
                        0.299 * (rgb[ridx] as f32 / 255.0)
                            + 0.587 * (rgb[ridx + 1] as f32 / 255.0)
                            + 0.114 * (rgb[ridx + 2] as f32 / 255.0)
                    } else {
                        luma
                    };
                    let down_luma = if y + 1 < h {
                        let didx = (y + 1) * stride + x * 3;
                        0.299 * (rgb[didx] as f32 / 255.0)
                            + 0.587 * (rgb[didx + 1] as f32 / 255.0)
                            + 0.114 * (rgb[didx + 2] as f32 / 255.0)
                    } else {
                        luma
                    };
                    grad_sum += (luma - right_luma).abs() + (luma - down_luma).abs();
                    count += 1.0;
                }
            }

            let cell_idx = gy * 4 + gx;
            if count > 0.0 {
                feat[cell_idx * 3] = sum_r / count;
                feat[cell_idx * 3 + 1] = sum_g / count;
                feat[cell_idx * 3 + 2] = sum_b / count;
                feat[48 + cell_idx] = grad_sum / count;
            }
        }
    }

    // L2 normalize so cosine distance is well-defined in [0.0, 1.0] for non-negative features.
    let norm_sq: f32 = feat.iter().map(|v| v * v).sum();
    if norm_sq > 1e-12 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        for v in &mut feat {
            *v *= inv_norm;
        }
    }
    feat
}
