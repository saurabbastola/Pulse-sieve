"""Shared preprocessing, training and ONNX-export helpers for both tiers."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def preprocess(frames: np.ndarray) -> np.ndarray:
    """Raw detector counts [N,H,W] -> normalised float32 [N,1,H,W].

    log1p compresses hot pixels; per-frame standardisation removes additive
    baseline offsets and (in log space) multiplicative gain drift. The
    streaming router calls this exact function, so train/serve stay in sync.
    """
    x = np.log1p(np.maximum(frames, 0.0, dtype=np.float32))
    x -= x.mean(axis=(1, 2), keepdims=True)
    x /= x.std(axis=(1, 2), keepdims=True) + 1e-6
    return x[:, None].astype(np.float32, copy=False)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def train_classifier(model, x: np.ndarray, y: np.ndarray, epochs: int, batch_size: int = 64, lr: float = 2e-3, seed: int = 0):
    """Plain cross-entropy training with flip/rot90 augmentation. Returns model on CPU in eval mode."""
    torch.manual_seed(seed)
    dev = device()
    model = model.to(dev)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(x) + batch_size - 1) // batch_size))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        t0, tot, correct = time.time(), 0.0, 0
        for i in range(0, len(x), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = xt[idx].to(dev), yt[idx].to(dev)
            xb = torch.rot90(xb, int(torch.randint(4, ())), dims=(2, 3))
            if torch.rand(()) < 0.5:
                xb = xb.flip(3)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
        print(f"  epoch {ep + 1}/{epochs}  loss {tot / len(x):.4f}  acc {correct / len(x):.4f}  ({time.time() - t0:.1f}s)")
    return model.cpu().eval()


@torch.no_grad()
def predict_logits(model, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i : i + batch_size])).numpy() for i in range(0, len(x), batch_size)])


def export_onnx(model, path: Path, output_names: list[str], example_batch: int = 2) -> Path:
    """Export with a dynamic batch axis on the input (outputs follow)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(example_batch, 1, 128, 128)
    torch.onnx.export(
        model.eval(), (example,), str(path),
        input_names=["frames"], output_names=output_names,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=4096)},),
        dynamo=True, external_data=False, verbose=False,
    )
    return path
