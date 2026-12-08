"""Synthetic high-rate detector frame generator.

Produces 128x128 float32 frames that mimic a photon-counting area detector:
Poisson shot noise on a flat background, Gaussian read noise, gain, dead
pixels and occasional hot pixels, plus a minority of frames carrying
structural "events".

Frame kinds (stored per frame in the ``kind`` dataset):
    0 EMPTY        background only                        label 0
    1 RING         single ring                            label 1
    2 PEAKS        cluster of Gaussian peaks               label 1
    3 MULTI_RING   concentric multi-ring (held out)        label 1
    4 STREAK       streaked artifact only (held out)       label 0

Regimes:
    train / val_id : 85% EMPTY, 15% RING|PEAKS
    test_drift     : same mix, signal amplitude x0.6 (40% lower SNR) and
                     slow baseline/gain drift across the stream
    test_ood       : 80% EMPTY, 12% MULTI_RING (half overlaid with a streak),
                     8% STREAK-only artifacts

CLI:
    python -m data.generate_hdf5_stream --out data/h5 --n-train 6000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

H = W = 128
EMPTY, RING, PEAKS, MULTI_RING, STREAK = range(5)
KIND_NAMES = ["empty", "ring", "peaks", "multi_ring", "streak"]
HIT_KINDS = {RING, PEAKS, MULTI_RING}

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)

# Nominal detector parameters (photons / pixel / frame).
BACKGROUND = 2.0
READ_NOISE = 0.5
DEAD_PIXEL_FRAC = 0.002


def _ring(rng, amp, r=None, cx=None, cy=None):
    cx = rng.uniform(44, 84) if cx is None else cx
    cy = rng.uniform(44, 84) if cy is None else cy
    r = rng.uniform(15, 45) if r is None else r
    w = rng.uniform(1.2, 2.5)
    d = np.hypot(_xx - cx, _yy - cy)
    return amp * np.exp(-0.5 * ((d - r) / w) ** 2)


def _peaks(rng, amp):
    out = np.zeros((H, W), np.float32)
    cx, cy = rng.uniform(30, 98, size=2)
    for _ in range(rng.integers(3, 9)):
        px, py = cx + rng.normal(0, 12), cy + rng.normal(0, 12)
        s = rng.uniform(1.5, 3.0)
        out += amp * rng.uniform(1.0, 2.0) * np.exp(-((_xx - px) ** 2 + (_yy - py) ** 2) / (2 * s * s))
    return out


def _multi_ring(rng, amp):
    cx, cy = rng.uniform(54, 74, size=2)
    r0 = rng.uniform(10, 18)
    step = rng.uniform(9, 14)
    return sum(_ring(rng, amp * rng.uniform(0.7, 1.0), r0 + k * step, cx, cy) for k in range(rng.integers(3, 5)))


def _streak(rng, amp):
    """Bright line segment with a soft profile (e.g. a fast-moving track or readout smear)."""
    x0, y0 = rng.uniform(0, W, 2)
    theta = rng.uniform(0, np.pi)
    length = rng.uniform(60, 140)
    ux, uy = np.cos(theta), np.sin(theta)
    t = np.clip((_xx - x0) * ux + (_yy - y0) * uy, -length / 2, length / 2)
    d = np.hypot(_xx - (x0 + t * ux), _yy - (y0 + t * uy))
    return 1.5 * amp * np.exp(-0.5 * (d / rng.uniform(0.8, 1.6)) ** 2)


def render_frame(rng, kind: int, snr_scale: float = 1.0, gain: float = 1.0, offset: float = 0.0) -> np.ndarray:
    """Render one frame. ``snr_scale`` multiplies signal amplitude only."""
    amp = rng.uniform(1.5, 5.0) * snr_scale
    signal = np.zeros((H, W), np.float32)
    if kind == RING:
        signal = _ring(rng, amp)
    elif kind == PEAKS:
        signal = _peaks(rng, amp)
    elif kind == MULTI_RING:
        signal = _multi_ring(rng, amp)
        if rng.random() < 0.5:
            signal = signal + _streak(rng, amp)
    elif kind == STREAK:
        signal = _streak(rng, amp)
    counts = rng.poisson(BACKGROUND + signal).astype(np.float32)
    frame = gain * counts + offset + rng.normal(0, READ_NOISE, (H, W)).astype(np.float32)
    frame[rng.random((H, W)) < DEAD_PIXEL_FRAC] = 0.0
    if rng.random() < 0.1:  # a few hot pixels: a cheap artifact the classifier must learn to ignore
        n = rng.integers(1, 6)
        frame[rng.integers(0, H, n), rng.integers(0, W, n)] += rng.uniform(30, 80, n)
    return frame.astype(np.float32)


def _kinds_for(regime: str, n: int, rng) -> np.ndarray:
    if regime in ("train", "val_id", "test_drift"):
        return rng.choice([EMPTY, RING, PEAKS], size=n, p=[0.85, 0.075, 0.075])
    if regime == "test_ood":
        return rng.choice([EMPTY, MULTI_RING, STREAK], size=n, p=[0.80, 0.12, 0.08])
    raise ValueError(f"unknown regime {regime!r}")


def make_split(regime: str, n: int, seed: int = 0, snr_scale: float | None = None):
    """Return (frames[n,128,128] float32, labels[n] int64, kinds[n] int64).

    ``snr_scale`` overrides the regime default (used by the SNR sweep).
    """
    rng = np.random.default_rng(seed)
    kinds = _kinds_for(regime, n, rng)
    drift = regime == "test_drift"
    scale = snr_scale if snr_scale is not None else (0.6 if drift else 1.0)
    frames = np.empty((n, H, W), np.float32)
    for i, k in enumerate(kinds):
        # Drift: gain wanders +-15% and baseline offset ramps up over the stream.
        gain = 1.0 + 0.15 * np.sin(2 * np.pi * i / max(n, 1)) if drift else 1.0
        offset = 3.0 * i / max(n, 1) if drift else 0.0
        frames[i] = render_frame(rng, int(k), scale, gain, offset)
    labels = np.isin(kinds, list(HIT_KINDS)).astype(np.int64)
    return frames, labels, kinds.astype(np.int64)


def write_h5(path: Path, frames, labels, kinds, regime: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("frames", data=frames, chunks=(1, H, W), compression="lzf")
        f.create_dataset("labels", data=labels)
        f.create_dataset("kinds", data=kinds)
        f.attrs["regime"] = regime
        f.attrs["kind_names"] = KIND_NAMES


def load_h5(path: Path | str):
    with h5py.File(path, "r") as f:
        return f["frames"][:], f["labels"][:], f["kinds"][:]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/h5"))
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=1500, help="frames per evaluation split")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    sizes = {"train": a.n_train, "val_id": a.n_eval, "test_drift": a.n_eval, "test_ood": a.n_eval}
    for i, (regime, n) in enumerate(sizes.items()):
        frames, labels, kinds = make_split(regime, n, seed=a.seed * 100 + i)
        write_h5(a.out / f"{regime}.h5", frames, labels, kinds, regime)
        counts = {KIND_NAMES[k]: int((kinds == k).sum()) for k in np.unique(kinds)}
        print(f"{regime:>10}: {n} frames, hit rate {labels.mean():.3f}, {counts}")


if __name__ == "__main__":
    main()
