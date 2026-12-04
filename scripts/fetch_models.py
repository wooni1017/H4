#!/usr/bin/env python3
"""
Fetch and verify real ONNX Runtime DirectML binaries and pretrained ONNX models
for L4 Local Vision (`crates/l4_vision`).

Outputs into `<repo>/models/`:
  - `onnxruntime.dll` + `onnxruntime_providers_shared.dll` (NuGet Microsoft.ML.OnnxRuntime.DirectML 1.24.4)
  - `ui_detector.onnx` (pretrained torchvision SSDLite320-MobileNetV3-Large, decoded boxes + probs)
  - `text_ocr.onnx` (pretrained PaddleOCR PP-OCRv4 recognition ONNX from SWHL/RapidOCR)
  - `siamese_embed.onnx` (pretrained torchvision MobileNetV3-Small L2-normalized 576-D embedder)
  - `manifest.json` (SHA-256 checksums, input/output tensor specs, opset, provenance)
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

ORT_DML_NUGET_URL = (
    "https://api.nuget.org/v3-flatcontainer/"
    "microsoft.ml.onnxruntime.directml/1.24.4/"
    "microsoft.ml.onnxruntime.directml.1.24.4.nupkg"
)
DIRECTML_NUGET_URL = (
    "https://api.nuget.org/v3-flatcontainer/"
    "microsoft.ai.directml/1.15.4/"
    "microsoft.ai.directml.1.15.4.nupkg"
)
PPOCR_DET_URL = (
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/"
    "PP-OCRv4/ch_PP-OCRv4_det_infer.onnx"
)
PPOCR_REC_URL = (
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/"
    "PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx"
)
PPOCR_KEYS_URL = (
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/"
    "ppocr/utils/ppocr_keys_v1.txt"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_bytes(url: str, desc: str) -> bytes:
    print(f"[fetch_models] Downloading {desc} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "h4-ui-fabric/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    print(f"[fetch_models] Downloaded {len(data):,} bytes for {desc}")
    return data


def fetch_ort_directml_dlls(models_dir: Path) -> Dict[str, str]:
    extracted: Dict[str, str] = {}
    ort_dll_names = ["onnxruntime.dll", "onnxruntime_providers_shared.dll"]
    if all((models_dir / name).exists() for name in ort_dll_names):
        print("[fetch_models] ORT DirectML DLLs already present in models/, skipping NuGet download.")
        for name in ort_dll_names:
            extracted[name] = sha256_file(models_dir / name)
    else:
        nupkg_bytes = download_bytes(ORT_DML_NUGET_URL, "Microsoft.ML.OnnxRuntime.DirectML 1.24.4")
        with zipfile.ZipFile(io.BytesIO(nupkg_bytes)) as zf:
            for name in ort_dll_names:
                member = f"runtimes/win-x64/native/{name}"
                if member not in zf.namelist():
                    raise RuntimeError(f"Missing {member} inside NuGet package")
                out_path = models_dir / name
                out_path.write_bytes(zf.read(member))
                extracted[name] = sha256_file(out_path)
                print(f"[fetch_models] Extracted {out_path} ({out_path.stat().st_size:,} bytes)")

    dml_path = models_dir / "DirectML.dll"
    if dml_path.exists():
        print("[fetch_models] DirectML.dll already present in models/, skipping NuGet download.")
        extracted["DirectML.dll"] = sha256_file(dml_path)
    else:
        dml_bytes = download_bytes(DIRECTML_NUGET_URL, "Microsoft.AI.DirectML 1.15.4")
        with zipfile.ZipFile(io.BytesIO(dml_bytes)) as zf:
            member = "bin/x64-win/DirectML.dll"
            if member not in zf.namelist():
                raise RuntimeError(f"Missing {member} inside Microsoft.AI.DirectML package")
            dml_path.write_bytes(zf.read(member))
            extracted["DirectML.dll"] = sha256_file(dml_path)
            print(f"[fetch_models] Extracted {dml_path} ({dml_path.stat().st_size:,} bytes)")
    return extracted


def export_ui_detector(models_dir: Path) -> Path:
    out_path = models_dir / "ui_detector.onnx"
    if out_path.exists():
        print(f"[fetch_models] {out_path.name} already exists, skipping export.")
        return out_path

    import torch
    import torch.nn.functional as F
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    print("[fetch_models] Exporting pretrained SSDLite320-MobileNetV3-Large -> ui_detector.onnx ...")
    det = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT).eval()

    dummy = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        # Precompute fixed 320x320 anchor boxes for SSDLite320
        from torchvision.models.detection.image_list import ImageList

        img_list = ImageList(dummy, [(320, 320)])
        feats = list(det.backbone(dummy).values())
        anchors = det.anchor_generator(img_list, feats)[0].detach()  # (3234, 4)

    class SsdLiteDecodedWrapper(torch.nn.Module):
        def __init__(self, detector: torch.nn.Module, anchor_boxes: torch.Tensor) -> None:
            super().__init__()
            self.backbone = detector.backbone
            self.head = detector.head
            self.register_buffer("anchors", anchor_boxes)
            # Standard torchvision BoxCoder weights (10.0, 10.0, 5.0, 5.0)
            self.wx, self.wy, self.ww, self.wh = 10.0, 10.0, 5.0, 5.0

        def forward(self, image: torch.Tensor):
            feats = list(self.backbone(image).values())
            head_out = self.head(feats)
            rel_boxes = head_out["bbox_regression"]  # (B, N, 4)
            cls_logits = head_out["cls_logits"]  # (B, N, 91)

            widths = self.anchors[:, 2] - self.anchors[:, 0]
            heights = self.anchors[:, 3] - self.anchors[:, 1]
            ctr_x = self.anchors[:, 0] + 0.5 * widths
            ctr_y = self.anchors[:, 1] + 0.5 * heights

            dx = rel_boxes[..., 0] / self.wx
            dy = rel_boxes[..., 1] / self.wy
            dw = torch.clamp(rel_boxes[..., 2] / self.ww, max=4.135)
            dh = torch.clamp(rel_boxes[..., 3] / self.wh, max=4.135)

            pred_ctr_x = dx * widths.unsqueeze(0) + ctr_x.unsqueeze(0)
            pred_ctr_y = dy * heights.unsqueeze(0) + ctr_y.unsqueeze(0)
            pred_w = torch.exp(dw) * widths.unsqueeze(0)
            pred_h = torch.exp(dh) * heights.unsqueeze(0)

            x1 = torch.clamp(pred_ctr_x - 0.5 * pred_w, 0.0, 320.0)
            y1 = torch.clamp(pred_ctr_y - 0.5 * pred_h, 0.0, 320.0)
            x2 = torch.clamp(pred_ctr_x + 0.5 * pred_w, 0.0, 320.0)
            y2 = torch.clamp(pred_ctr_y + 0.5 * pred_h, 0.0, 320.0)
            boxes = torch.stack([x1, y1, x2, y2], dim=-1)
            scores = F.softmax(cls_logits, dim=-1)
            return boxes, scores

    wrapper = SsdLiteDecodedWrapper(det, anchors).eval()
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        opset_version=17,
        input_names=["image"],
        output_names=["boxes", "scores"],
        do_constant_folding=True,
    )
    print(f"[fetch_models] Exported {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def fetch_text_det(models_dir: Path) -> Path:
    out_path = models_dir / "text_det.onnx"
    if out_path.exists():
        print(f"[fetch_models] {out_path.name} already exists, skipping download.")
        return out_path

    data = download_bytes(PPOCR_DET_URL, "PaddleOCR PP-OCRv4 det (DBNet) ONNX")
    out_path.write_bytes(data)
    print(f"[fetch_models] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def fetch_text_ocr(models_dir: Path) -> Path:
    out_path = models_dir / "text_ocr.onnx"
    if out_path.exists():
        print(f"[fetch_models] {out_path.name} already exists, skipping download.")
        return out_path

    data = download_bytes(PPOCR_REC_URL, "PaddleOCR PP-OCRv4 rec ONNX")
    out_path.write_bytes(data)
    print(f"[fetch_models] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def fetch_ocr_vocab(models_dir: Path) -> Path:
    out_path = models_dir / "ppocr_keys_v1.txt"
    if out_path.exists():
        print(f"[fetch_models] {out_path.name} already exists, skipping download.")
        return out_path

    data = download_bytes(PPOCR_KEYS_URL, "PaddleOCR PP-OCRv4 character dictionary")
    out_path.write_bytes(data)
    print(f"[fetch_models] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def export_siamese_embed(models_dir: Path) -> Path:
    out_path = models_dir / "siamese_embed.onnx"
    if out_path.exists():
        print(f"[fetch_models] {out_path.name} already exists, skipping export.")
        return out_path

    import torch
    import torch.nn.functional as F
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    print("[fetch_models] Exporting pretrained MobileNetV3-Small embedder -> siamese_embed.onnx ...")
    backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).eval()

    class MobileNetV3Embedder(torch.nn.Module):
        def __init__(self, net: torch.nn.Module) -> None:
            super().__init__()
            self.features = net.features
            self.avgpool = net.avgpool

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            x = self.features(image)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return F.normalize(x, p=2.0, dim=1)

    embedder = MobileNetV3Embedder(backbone).eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        embedder,
        dummy,
        str(out_path),
        opset_version=17,
        input_names=["image"],
        output_names=["embedding"],
        do_constant_folding=True,
    )
    print(f"[fetch_models] Exported {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def inspect_and_smoke_test(model_path: Path, dummy_shape: List[int]) -> Dict[str, Any]:
    import numpy as np
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(model_path))
    opset = max((imp.version for imp in onnx_model.opset_import), default=0)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs_meta = [
        {"name": inp.name, "shape": inp.shape, "type": inp.type} for inp in sess.get_inputs()
    ]
    outputs_meta = [
        {"name": out.name, "shape": out.shape, "type": out.type} for out in sess.get_outputs()
    ]

    inp_name = sess.get_inputs()[0].name
    x = np.random.default_rng(42).uniform(0.0, 1.0, size=dummy_shape).astype(np.float32)
    outputs = sess.run(None, {inp_name: x})
    out_shapes = [list(o.shape) for o in outputs]
    print(
        f"[smoke] {model_path.name}: opset={opset}, in={inp_name}{dummy_shape} -> out_shapes={out_shapes}"
    )

    return {
        "file": model_path.name,
        "sha256": sha256_file(model_path),
        "size_bytes": model_path.stat().st_size,
        "opset": opset,
        "inputs": inputs_meta,
        "outputs": outputs_meta,
        "smoke_output_shapes": out_shapes,
    }


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    dll_checksums = fetch_ort_directml_dlls(MODELS_DIR)
    ui_det_path = export_ui_detector(MODELS_DIR)
    text_det_path = fetch_text_det(MODELS_DIR)
    ocr_path = fetch_text_ocr(MODELS_DIR)
    vocab_path = fetch_ocr_vocab(MODELS_DIR)
    siamese_path = export_siamese_embed(MODELS_DIR)

    ui_meta = inspect_and_smoke_test(ui_det_path, [1, 3, 320, 320])
    ui_meta["provenance"] = (
        "torchvision.models.detection.ssdlite320_mobilenet_v3_large "
        "(SSDLite320_MobileNet_V3_Large_Weights.DEFAULT, COCO pretrained; "
        "drop-in replaceable with YOLOv8/v11 UI ONNX)"
    )

    text_det_meta = inspect_and_smoke_test(text_det_path, [1, 3, 320, 320])
    text_det_meta["provenance"] = PPOCR_DET_URL

    ocr_meta = inspect_and_smoke_test(ocr_path, [1, 3, 48, 320])
    ocr_meta["provenance"] = PPOCR_REC_URL

    siamese_meta = inspect_and_smoke_test(siamese_path, [1, 3, 224, 224])
    siamese_meta["provenance"] = (
        "torchvision.models.mobilenet_v3_small "
        "(MobileNet_V3_Small_Weights.DEFAULT, ImageNet1K pretrained)"
    )

    manifest = {
        "schema_version": "1.1",
        "ort_directml_nuget": ORT_DML_NUGET_URL,
        "dlls": dll_checksums,
        "ocr_vocab": {
            "file": vocab_path.name,
            "sha256": sha256_file(vocab_path),
            "size_bytes": vocab_path.stat().st_size,
            "provenance": PPOCR_KEYS_URL,
        },
        "models": {
            "ui_detector": ui_meta,
            "text_det": text_det_meta,
            "text_ocr": ocr_meta,
            "siamese_embed": siamese_meta,
        },
    }
    manifest_path = MODELS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[fetch_models] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
