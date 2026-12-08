"""Tier-1 gatekeeper: tiny depthwise-separable ConvNet for hit-vs-noise screening.

Pipeline of this CLI:
  1. train on ``train.h5`` (PyTorch)
  2. export FP32 ONNX with a dynamic batch axis
  3. ONNX Runtime static INT8 quantization (QDQ) calibrated on training frames
  4. fit a softmax temperature on ``val_id`` using the INT8 model's logits
     (post-quantization calibration) and save it to ``tier1_calib.json``

CLI:
    python -m models.tier1_gatekeeper --data data/h5 --out artifacts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn

from data.generate_hdf5_stream import load_h5
from models.common import export_onnx, preprocess, train_classifier


def ds_block(cin: int, cout: int) -> nn.Sequential:
    """Depthwise 3x3 (stride 2) + pointwise 1x1, each with BN + ReLU."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=2, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class Tier1Gatekeeper(nn.Module):
    """128x128 -> avgpool/2 -> 3 depthwise-separable blocks -> GAP -> 2 logits (~6.8k params)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(ds_block(16, 32), ds_block(32, 48), ds_block(48, 64))
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(dim=(2, 3)))


class FrameCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed frames to the ORT calibrator in mini-batches."""

    def __init__(self, x: np.ndarray, batch_size: int = 32):
        self._it = iter([{"frames": x[i : i + batch_size]} for i in range(0, len(x), batch_size)])

    def get_next(self):
        return next(self._it, None)


def onnx_logits(path: Path | str, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(["logits"], {"frames": x[i : i + batch_size]})[0] for i in range(0, len(x), batch_size)])


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Grid-search the softmax temperature that minimises NLL (1-D, so a grid is exact enough)."""
    best_t, best_nll = 1.0, np.inf
    for t in np.exp(np.linspace(np.log(0.25), np.log(8.0), 400)):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(z)), labels] - np.log(np.exp(z).sum(1))).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def quantize_int8(fp32_path: Path, int8_path: Path, calib_x: np.ndarray) -> Path:
    prep = fp32_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=True)
    quantize_static(
        str(prep), str(int8_path), FrameCalibrationReader(calib_x),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
    )
    prep.unlink(missing_ok=True)
    return int8_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/h5"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--calib-frames", type=int, default=512)
    a = ap.parse_args(argv)

    frames, labels, _ = load_h5(a.data / "train.h5")
    x = preprocess(frames)
    print(f"Training Tier-1 on {len(x)} frames (hit rate {labels.mean():.3f})")
    model = train_classifier(Tier1Gatekeeper(), x, labels, epochs=a.epochs, lr=3e-3)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "tier1.pt")

    fp32 = export_onnx(model, a.out / "tier1_fp32.onnx", ["logits"])
    # Calibrate on a class-mixed subset so hit activations set the quantization ranges too.
    rng = np.random.default_rng(0)
    calib_idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), a.calib_frames // 2) for c in (0, 1)])
    int8 = quantize_int8(fp32, a.out / "tier1_int8.onnx", x[calib_idx])

    vf, vl, _ = load_h5(a.data / "val_id.h5")
    vx = preprocess(vf)
    l32, l8 = onnx_logits(fp32, vx), onnx_logits(int8, vx)
    temp = fit_temperature(l8, vl)
    calib = {"temperature": temp, "val_acc_fp32": float((l32.argmax(1) == vl).mean()), "val_acc_int8": float((l8.argmax(1) == vl).mean())}
    (a.out / "tier1_calib.json").write_text(json.dumps(calib, indent=2))
    print(f"Saved {fp32}, {int8}; {calib}")


if __name__ == "__main__":
    main()
