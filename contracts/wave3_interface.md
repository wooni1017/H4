# Wave 3 Cross-Worker Interface & Anti-Mock Contract (`contracts/wave3_interface.md`)

This contract locks the exact APIs, CLI flags, and JSON payloads shared across:
- `@l4-real-onnx` (`crates/l4_vision/*`, `scripts/fetch_models.py`)
- `@l1-real-wiring` (`crates/l1_tap/*`, `harness/rust_runner/src/main.rs`)
- `@harness-real-eval` (`harness/*.py`)

## 1. Windows Desktop & Linker Constraints (Empirically Verified)
1. Toolchain: `x86_64-pc-windows-gnu` with `-C link-arg=-lshell32 -C link-arg=-lole32` locked in `.cargo/config.toml` so `ort-sys` links cleanly.
2. Subprocess Desktop Isolation: Windows worker processes may run on a non-default desktop (`exebox-*`). `DxgiOutputDuplicationTap::acquire_duplication_interface` MUST call `OpenInputDesktop(0, 0, 0x01FF)` + `SetThreadDesktop(inp)` + `SetProcessDpiAwarenessContext(-4)` before `IDXGIOutput1::DuplicateOutput` so live desktop capture succeeds without `0x80070005` (`E_ACCESSDENIED`).
3. Primary display resolution is probed dynamically via `IDXGIOutput::GetDesc` / monitor dimensions (e.g. `2560x1080` on this host), never hardcoded exclusively to `1920x1080`.

## 2. `crates/l4_vision` (`@l4-real-onnx`) <-> `rust_runner` (`@l1-real-wiring`)
1. `crates/l4_vision/Cargo.toml` adds `ort = { version = "2.0.0-rc.15", default-features = false, features = ["load-dynamic", "ndarray", "directml", "api-24"] }` (or matching version). Keep `contracts` free of LLM deps.
2. `crates/l4_vision/src/lib.rs` exports `pub use onnx_runtime::OnnxRuntimeSession;` implementing `onnx_session::OnnxVisionSession`:
   ```rust
   pub struct OnnxRuntimeSession { /* ... */ }
   impl OnnxRuntimeSession {
       pub fn from_models_dir(
           models_dir: impl AsRef<std::path::Path>,
           require_directml: bool,
       ) -> Result<Self, contracts::ContractError>;

       pub fn execution_provider_name(&self) -> &str;
       pub fn gpu_adapter_name(&self) -> &str;
       pub fn measured_vram_delta_bytes(&self) -> u64;
   }
   ```
3. `scripts/fetch_models.py` downloads/exports into `<repo>/models/` (gitignored binaries) AND writes `models/manifest.json`:
   - `onnxruntime.dll` + `onnxruntime_providers_shared.dll` (DirectML C++ runtime DLLs matching `api-24`)
   - `ui_detector.onnx` (lightweight real CNN/YOLOv11n-compatible ONNX object detector)
   - `text_ocr.onnx` (lightweight real ONNX text detector/recognizer)
   - `siamese_embed.onnx` (MobileNetV3-Small / ViT-Tiny pretrained ONNX patch embedder)
   - `OnnxRuntimeSession::from_models_dir` searches `ORT_DYLIB_PATH`, `<models_dir>/onnxruntime.dll`, then executable-adjacent `onnxruntime.dll`. If DLL or any `.onnx` file is missing/corrupt, return `Err(ContractError::RuntimeFailure { ... })` immediately (NO fallback to `DeterministicLocalOnnxSession`).

## 3. `rust_runner` (`@l1-real-wiring`) <-> Python Harness (`@harness-real-eval`)
Keep all existing `--mode dry-run` / unit CLI behavior intact for CI smoke tests. Add `--mode <dry-run|real-hardware|real-hardware-pilot>`:

In `--mode real-hardware` / `--mode real-hardware-pilot` (`FAIL-CLOSED` on any missing real DXGI/CDP/ONNX/GPU dependency):
1. `--probe-dxgi --frames <N> [--output-index 0]`:
   Captures `N` live DXGI frames via `DxgiOutputDuplicationTap` and prints JSON:
   `{"captured_frames": N, "non_zero_dirty_frames": M, "total_dirty_rects": K, "viewport_width": W, "viewport_height": H, "gpu_adapter": "..."}`.
2. `--suite track1 --arm <BackendArm> --cdp-url <ws://...> --models-dir <dir> --target-x <f64> --target-y <f64> --target-text <str> [--output-index 0]`:
   Captures live DXGI dirty rects + live pixel crop, queries live CDP via `TcpWebSocketCdpTransport`, executes real L1->L2/L3->L4 pipeline for `<BackendArm>`, prints JSON:
   `{"arm": "...", "allow_dispatch": bool, "snapped_cx": int, "snapped_cy": int, "snapped_node_id": int|null, "l1_l3_ns": int, "l4_ns": int, "t_pv_tokens": 0, "used_l4_fallback": bool, "dirty_rect_count": int, "ep_name": "...", "gpu_adapter": "..."}`.
3. `--suite track2 --arm <BackendArm> --cdp-url <ws://...> --models-dir <dir> --action-x <f64> --action-y <f64> --expect-abort <bool> [--output-index 0]`:
   Evaluates live L1/L3 TOCTOU / benign perturbation verification against real Chromium + DXGI frames and prints JSON verdict (`allow_dispatch`, `abort_reason`, `patch_ssim`, `global_diff_ratio`, `l1_l3_ns`, `t_pv_tokens`, `dirty_rect_count`).
4. `--suite track3 --arm <BackendArm> --models-dir <dir> --pre-png <path> --post-png <path> --dirty-rect <x,y,w,h> [--intent MoveCursorClick]`:
   Loads real pre/post PNGs, runs `L4VisionEngine<OnnxRuntimeSession>`, returns `PostActionTransitionVerdict` JSON + `"ep_name"` + `"gpu_adapter"` + `"t_pv_tokens": 0`.
5. `--suite track4 --arm <BackendArm> --frames <N> --cdp-url <ws://...> --models-dir <dir> [--stress-gpu] [--stress-cdp-url <ws://...>] [--output-index 0]`:
   Streams `N` real DXGI + CDP frames. For `T1AblateL1`, executes full-frame DXGI GPU->CPU staging texture readback on every frame. Records real GPU utilization (`nvidia-smi` / DXGI) when `--stress-gpu` runs against WebGL/4K60 Chromium co-runner, returning `TailLatencyStats` + `gpu_util_pct` + `gpu_adapter` + `ep_name`.

## 4. `harness/ollama_vlm.py` (`@harness-real-eval`) Contract
1. Calls `POST ${OLLAMA_HOST:-http://localhost:11434}/api/chat` using `OLLAMA_VLM_MODEL` (default `qwen3-vl:8b`), `stream: false`, `format: "json"`, `think: false`, `keep_alive: "10m"`, `options: {"temperature": 0, "num_predict": 128}`.
2. Sends base64-encoded 1080p PNG screenshot(s) (`images: [...]`).
3. Logs true `prompt_eval_count`, `eval_count`, `total_duration`, and model `digest` from `/api/tags`.
4. Exposes `unload_ollama_model()` calling `POST /api/chat` with `{"model": model, "keep_alive": 0}` and verifying `GET /api/ps` has empty `"models": []` BEFORE Track 4 begins.
