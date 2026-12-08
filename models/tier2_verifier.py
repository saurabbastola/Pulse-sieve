"""Tier-2 verifier: ResNet-18-topology classifier (structural hit vs noise/artifact).

Uses the standard ResNet-18 layout ([2,2,2,2] BasicBlocks) with a
configurable base width (default 32, i.e. half the ImageNet width) and a
single-channel stem. The penultimate (global-average-pooled) features are
exposed two ways:
  * a PyTorch forward hook (``attach_embedding_hook``) for in-framework analysis;
  * a second ONNX output ``embedding`` so the streaming pipeline and the
    notebook can read embeddings straight from ONNX Runtime.

CLI:
    python -m models.tier2_verifier --data data/h5 --out artifacts [--fp16]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from data.generate_hdf5_stream import load_h5
from models.common import export_onnx, predict_logits, preprocess, train_classifier


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(out)) + self.down(x))


class Tier2Verifier(nn.Module):
    def __init__(self, width: int = 32, num_classes: int = 2):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.stem = nn.Sequential(nn.Conv2d(1, w[0], 7, 2, 3, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            layers += [BasicBlock(cin, c, 1 if i == 0 else 2), BasicBlock(c, c, 1)]
            cin = c
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        self.embedding_dim = cin

    def features(self, x):
        return self.pool(self.layers(self.stem(x))).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))


class WithEmbedding(nn.Module):
    """Export wrapper: returns (logits, penultimate embedding)."""

    def __init__(self, m: Tier2Verifier):
        super().__init__()
        self.m = m

    def forward(self, x):
        e = self.m.features(x)
        return self.m.fc(e), e


def attach_embedding_hook(model: Tier2Verifier) -> dict:
    """Register a forward hook on the pooling layer; after each forward pass
    ``store['embedding']`` holds the [N, D] penultimate features."""
    store: dict = {}
    model.pool.register_forward_hook(lambda _m, _i, out: store.__setitem__("embedding", out.flatten(1).detach()))
    return store


def to_fp16(fp32_path: Path, out_path: Path) -> Path:
    from onnxruntime.transformers.float16 import convert_float_to_float16
    onnx.save(convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True), str(out_path))
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/h5"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--fp16", action="store_true", help="also write tier2_fp16.onnx (FP16 weights, FP32 I/O)")
    a = ap.parse_args(argv)

    frames, labels, _ = load_h5(a.data / "train.h5")
    x = preprocess(frames)
    print(f"Training Tier-2 (ResNet-18 topology, width {a.width}) on {len(x)} frames")
    model = train_classifier(Tier2Verifier(a.width), x, labels, epochs=a.epochs, lr=2e-3)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "tier2.pt")

    path = export_onnx(WithEmbedding(model), a.out / "tier2_fp32.onnx", ["logits", "embedding"])

    # Self-check: hook embeddings, PyTorch logits and ONNX outputs must agree.
    vf, vl, _ = load_h5(a.data / "val_id.h5")
    vx = preprocess(vf[:64])
    store = attach_embedding_hook(model)
    pt_logits = predict_logits(model, vx)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ox_logits, ox_emb = sess.run(None, {"frames": vx})
    assert np.allclose(pt_logits, ox_logits, atol=1e-3), "ONNX logits diverge from PyTorch"
    assert np.allclose(store["embedding"].numpy(), ox_emb, atol=1e-3), "hook embedding diverges from ONNX"

    full = preprocess(vf)
    acc = (np.concatenate([sess.run(["logits"], {"frames": full[i:i + 256]})[0] for i in range(0, len(full), 256)]).argmax(1) == vl).mean()
    print(f"Saved {path} (val_id acc {acc:.4f}, embedding dim {model.embedding_dim})")
    if a.fp16:
        print(f"Saved {to_fp16(path, a.out / 'tier2_fp16.onnx')}")


if __name__ == "__main__":
    main()
