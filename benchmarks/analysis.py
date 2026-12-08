"""Offline evaluation: calibration (ECE / reliability), embedding UMAP, SNR sweep.

Every function here is used by ``notebooks/generalization_and_viz.ipynb``; the
CLI regenerates all figures headlessly:

    python -m benchmarks.analysis --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.generate_hdf5_stream import KIND_NAMES, load_h5, make_split
from models.common import preprocess
from pipeline.router_batcher import DROPPED, SAVED, TIER2, make_session, softmax, tier1_route

# Reference categorical slots 1-3 (validated all-pairs for CVD), recessive inks.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ROUTE_STYLE = {DROPPED: ("Dropped", C1), TIER2: ("Routed to Tier-2", C2), SAVED: ("Saved by Tier-1", C3)}

plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
})


# --------------------------------------------------------------------------- core
def run_onnx(path: str, x: np.ndarray, outputs=("logits",), batch_size: int = 128):
    sess = make_session(str(path))
    res = [sess.run(list(outputs), {"frames": x[i : i + batch_size]}) for i in range(0, len(x), batch_size)]
    return [np.concatenate([r[k] for r in res]) for k in range(len(outputs))]


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15):
    """Top-label Expected Calibration Error. ``probs`` is [N, C].
    Returns (ece, bin_confidence, bin_accuracy, bin_count)."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    acc = np.bincount(idx, correct, n_bins) / np.maximum(cnt, 1)
    cf = np.bincount(idx, conf, n_bins) / np.maximum(cnt, 1)
    return float((cnt / len(conf) * np.abs(acc - cf)).sum()), cf, acc, cnt


def cascade(x, labels, art: Path, entropy_threshold: float):
    """Run the exact live routing rule offline. Returns dict of per-frame arrays."""
    T = json.loads((art / "tier1_calib.json").read_text())["temperature"]
    (l1,) = run_onnx(art / "tier1_int8.onnx", x)
    route, p_hit, h = tier1_route(l1, T, entropy_threshold)
    l2, emb = run_onnx(art / "tier2_fp32.onnx", x, ("logits", "embedding"))
    t2_hit = l2.argmax(1) == 1
    saved = (route == SAVED) | ((route == TIER2) & t2_hit)
    static_saved = p_hit >= 0.5  # single-threshold Tier-1 filter baseline
    return dict(route=route, p_hit=p_hit, entropy=h, saved=saved, static_saved=static_saved, embedding=emb, labels=labels)


def recall_and_reduction(saved, labels):
    return float(saved[labels == 1].mean()), float(100 * (1 - saved.mean()))


# --------------------------------------------------------------------------- figures
def reliability_figure(art: Path, data: Path, out: Path, split: str = "test_drift"):
    """Reliability diagrams for Tier-1 FP32 vs INT8 vs INT8 + temperature."""
    frames, labels, _ = load_h5(data / f"{split}.h5")
    x = preprocess(frames)
    T = json.loads((art / "tier1_calib.json").read_text())["temperature"]
    (l32,) = run_onnx(art / "tier1_fp32.onnx", x)
    (l8,) = run_onnx(art / "tier1_int8.onnx", x)
    variants = {"FP32": softmax(l32), "INT8": softmax(l8), f"INT8 + temp. scaling (T={T:.2f})": softmax(l8, T)}
    fig, (ax, axc) = plt.subplots(2, 1, figsize=(5.4, 5.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
    stats = {}
    for i, ((name, p), c, mk) in enumerate(zip(variants.items(), (C1, C2, C3), ("o", "s", "^"))):
        e, cf, acc, cnt = ece(p, labels, n_bins=10)
        m = cnt > 0
        ax.plot(cf[m], acc[m], marker=mk, ms=8, color=c, label=f"{name}  ECE={e:.4f}")
        axc.bar(np.linspace(0.05, 0.95, 10)[m] + (i - 1) * 0.028, cnt[m], width=0.026, color=c)
        stats[name] = {"ece": e, "accuracy": float((p.argmax(1) == labels).mean())}
    ax.set(ylabel="Empirical accuracy", xlim=(0.45, 1.01), ylim=(0.0, 1.02), title=f"Tier-1 reliability on {split}")
    ax.legend(loc="lower right", fontsize=8)
    axc.set(yscale="log", xlabel="Confidence (top-label, 10 bins)", ylabel="Frames / bin")
    fig.tight_layout()
    fig.savefig(out / f"reliability_{split}.png", dpi=150)
    plt.close(fig)
    return stats


def umap_figure(art: Path, data: Path, out: Path, entropy_threshold: float, per_split: int = 600, seed: int = 0):
    """UMAP of Tier-2 embeddings, coloured by routing decision; OOD frames as hollow markers."""
    import umap

    rng = np.random.default_rng(seed)
    xs, ls, ks, split_ids = [], [], [], []
    for s_i, split in enumerate(["val_id", "test_drift", "test_ood"]):
        f, l, k = load_h5(data / f"{split}.h5")
        # Keep every event/artifact frame and subsample background so the minority classes are visible.
        idx = np.concatenate([np.flatnonzero(k != 0), rng.choice(np.flatnonzero(k == 0), per_split // 2, replace=False)])
        xs.append(preprocess(f[idx])), ls.append(l[idx]), ks.append(k[idx]), split_ids.append(np.full(len(idx), s_i))
    x, labels, kinds, split_id = map(np.concatenate, (xs, ls, ks, split_ids))
    c = cascade(x, labels, art, entropy_threshold)
    xy = umap.UMAP(n_neighbors=30, min_dist=0.15, random_state=seed).fit_transform(c["embedding"])

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ood = split_id == 2
    for r, (name, col) in ROUTE_STYLE.items():
        m = c["route"] == r
        ax.scatter(*xy[m & ~ood].T, s=9, color=col, alpha=0.55, lw=0, label=f"{name} (ID/drift)")
        ax.scatter(*xy[m & ood].T, s=28, facecolors="none", edgecolors=col, lw=1.2, label=f"{name} (OOD)")
    ax.set(xlabel="UMAP-1", ylabel="UMAP-2", title="Tier-2 penultimate embeddings by routing decision")
    ax.legend(fontsize=7, markerscale=1.4, loc="best")
    fig.tight_layout()
    fig.savefig(out / "umap_routing.png", dpi=150)
    plt.close(fig)

    # Per-kind routing table: where does each structural class land?
    table = {}
    for k in np.unique(kinds):
        m = kinds == k
        table[KIND_NAMES[k]] = {ROUTE_STYLE[r][0]: float((c["route"][m] == r).mean()) for r in ROUTE_STYLE} | {
            "final_saved": float(c["saved"][m].mean()), "mean_entropy_bits": float(c["entropy"][m].mean()), "n": int(m.sum())}
    return table


def snr_sweep(art: Path, out: Path, entropy_threshold: float, scales=(1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2), n: int = 1500, seed: int = 99):
    rows = []
    for s in scales:
        f, l, _ = make_split("val_id", n, seed=seed, snr_scale=s)
        c = cascade(preprocess(f), l, art, entropy_threshold)
        ra, sa = recall_and_reduction(c["saved"], l)
        rs, ss = recall_and_reduction(c["static_saved"], l)
        rows.append({"snr_scale": s, "adaptive_recall": ra, "adaptive_reduction_pct": sa, "static_recall": rs,
                     "static_reduction_pct": ss, "tier2_routed_pct": float(100 * (c["route"] == TIER2).mean())})
    sc = [r["snr_scale"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, ylabel in ((axes[0], "recall", "Event recall"), (axes[1], "reduction_pct", "Storage reduction (%)")):
        ax.plot(sc, [r[f"adaptive_{key}"] for r in rows], marker="o", ms=8, color=C1, label="Adaptive two-tier router")
        ax.plot(sc, [r[f"static_{key}"] for r in rows], marker="s", ms=8, color=C2, label="Static single-threshold filter")
        ax.set(xlabel="Signal amplitude scale (1.0 = nominal SNR)", ylabel=ylabel)
        ax.invert_xaxis()
    axes[0].legend(loc="lower left")
    fig.suptitle("SNR degradation sweep")
    fig.tight_layout()
    fig.savefig(out / "snr_sweep.png", dpi=150)
    plt.close(fig)
    return rows


def split_summary(art: Path, data: Path, entropy_threshold: float):
    res = {}
    for split in ["val_id", "test_drift", "test_ood"]:
        f, l, _ = load_h5(data / f"{split}.h5")
        c = cascade(preprocess(f), l, art, entropy_threshold)
        r, red = recall_and_reduction(c["saved"], l)
        rs, reds = recall_and_reduction(c["static_saved"], l)
        res[split] = {"adaptive_recall": r, "adaptive_reduction_pct": red, "static_recall": rs, "static_reduction_pct": reds,
                      "route_pct": {ROUTE_STYLE[k][0]: float(100 * (c["route"] == k).mean()) for k in ROUTE_STYLE}}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/h5"))
    ap.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--entropy-threshold", type=float, default=0.5)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "calibration": {s: reliability_figure(a.artifacts, a.data, a.out, s) for s in ("val_id", "test_drift")},
        "splits": split_summary(a.artifacts, a.data, a.entropy_threshold),
        "routing_by_kind": umap_figure(a.artifacts, a.data, a.out, a.entropy_threshold),
        "snr_sweep": snr_sweep(a.artifacts, a.out, a.entropy_threshold),
    }
    (a.out / "analysis.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
