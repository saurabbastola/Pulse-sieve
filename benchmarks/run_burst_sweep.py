"""Automated load test: Throughput vs p99 tail latency for three serving modes.

For every (mode, load profile) pair this launches the real router and producer
CLIs as separate processes over ZeroMQ and collects ``summary.json``:

  modes     tier2_only (batch=1) | static (Tier-1 + Tier-2, no dynamic batching)
            | adaptive (full cascade + dynamic micro-batching)
  profiles  steady rates (default 200..2000 FPS) and a burst profile
            (400 FPS baseline with 5x = 2000 FPS bursts)

CLI:
    python -m benchmarks.run_burst_sweep --duration 4 --out results/burst
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.analysis import C1, C2, C3, INK2  # shared palette + rcParams

MODES = {"tier2_only": ("Tier-2 only (batch=1)", C1, "o"),
         "static": ("Static Tier-1 + Tier-2 (no batching)", C2, "s"),
         "adaptive": ("Adaptive cascade + micro-batching", C3, "^")}


def run_one(mode: str, rate: float, burst: bool, a, run_dir: Path, port: int) -> dict:
    endpoint = f"tcp://127.0.0.1:{port}"
    router = subprocess.Popen([sys.executable, "-m", "pipeline.router_batcher", "--mode", mode, "--endpoint", endpoint,
                               "--entropy-threshold", str(a.entropy_threshold), "--out", str(run_dir)], stdout=subprocess.DEVNULL)
    prod = [sys.executable, "-m", "pipeline.producer", "--h5", *a.h5, "--endpoint", endpoint, "--rate", str(rate),
            "--duration", str(a.duration), "--warmup", "2.0"]
    if burst:
        prod += ["--burst-every", "1.0", "--burst-len", "0.25", "--burst-mult", "5"]
    subprocess.run(prod, check=True, stdout=subprocess.DEVNULL)
    if router.wait(timeout=600) != 0:
        raise RuntimeError(f"router failed for {mode} @ {rate}")
    s = json.loads((run_dir / "summary.json").read_text())
    return {"mode": mode, "offered_fps": rate, "burst": burst, "throughput_fps": s["throughput_fps"], **s["latency_ms"],
            "event_recall": s["event_recall"], "storage_reduction_pct": s["storage_reduction_pct"], "tier2_mean_batch": s["tier2_mean_batch"]}


def plot(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for mode, (label, col, mk) in MODES.items():
        steady = sorted((r for r in rows if r["mode"] == mode and not r["burst"]), key=lambda r: r["offered_fps"])
        ax.plot([r["throughput_fps"] for r in steady], [r["p99"] for r in steady], marker=mk, ms=8, color=col, label=label)
        for r in (r for r in rows if r["mode"] == mode and r["burst"]):
            ax.scatter(r["throughput_fps"], r["p99"], marker="*", s=220, color=col, edgecolors="white", linewidths=1.5, zorder=5)
    ax.scatter([], [], marker="*", s=160, color=INK2, label="400 FPS + 5x bursts (2,000 FPS)")
    ax.set(yscale="log", xlabel="Achieved throughput (FPS)", ylabel="p99 end-to-end latency (ms, log)",
           title="Throughput vs p99 tail latency (steady sweep + burst profile)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "throughput_vs_p99.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", nargs="+", default=["data/h5/test_drift.h5", "data/h5/test_ood.h5"])
    ap.add_argument("--rates", type=float, nargs="+", default=[200, 400, 800, 1200, 1600, 2000])
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--duration", type=float, default=4.0, help="seconds per run")
    ap.add_argument("--entropy-threshold", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("results/burst"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    rows, port = [], 5600
    jobs = [(m, r, False) for m in a.modes for r in a.rates] + [(m, 400.0, True) for m in a.modes]
    for mode, rate, burst in jobs:
        port += 1  # fresh port per run avoids TIME_WAIT rebinding issues
        tag = f"{mode}_{int(rate)}{'_burst' if burst else ''}"
        row = run_one(mode, rate, burst, a, a.out / "runs" / tag, port)
        rows.append(row)
        print(f"{tag:>24}: {row['throughput_fps']:7.0f} FPS  p50 {row['p50']:8.2f}  p99 {row['p99']:8.2f} ms  "
              f"recall {row['event_recall']:.3f}  reduction {row['storage_reduction_pct']:.1f}%", flush=True)
    (a.out / "burst_sweep.json").write_text(json.dumps(rows, indent=2))
    plot(rows, a.out)


if __name__ == "__main__":
    main()
