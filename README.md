# pulse-sieve: Adaptive Two-Tier Edge Inference & Data Reduction for High-Rate Scientific Imaging

## Abstract & Motivation
Modern high-speed scientific cameras, automated sky-survey telescopes and electron microscopes can capture thousands of frames per second, which adds up to terabytes of raw imagery per session. In practice most of these frames contain only empty background or stochastic shot noise, and only a small fraction capture transient structural events. Storing every raw frame creates severe disk I/O bottlenecks. Running a high-capacity neural network synchronously on every frame breaks real-time latency budgets during acquisition bursts.

Out of curiosity about how far real-time edge filtering can push storage efficiency without losing sensitivity to rare events, I built **pulse-sieve**. It is an asynchronous two-tier inference cascade that combines **INT8 post-training quantization**, **entropy-based uncertainty routing** and **dynamic micro-batching**, running on ZeroMQ and ONNX Runtime.

## Questions explored
1. **Throughput vs. tail latency.** How does an INT8 edge gatekeeper paired with an `asyncio` dynamic micro-batcher behave on p99 latency when frame rates spike 5x?
2. **Calibration under quantization.** Does static INT8 quantization distort predictive confidence (ECE) on noisy 2D frames?
3. **OOD generalization.** When SNR drifts or unseen structures appear, does the uncertainty router escalate ambiguous frames to the verifier instead of silently discarding them?

## Architecture
```text
[HDF5 Stream Producer] ──(ZeroMQ PUSH/PULL)──▶ [Tier-1 Gatekeeper: INT8 ONNX]
                                                      │
                       ┌──────────────────────────────┼──────────────────────────────┐
                       ▼ confident noise              ▼ entropy > threshold           ▼ confident hit
                 [Drop Frame]               [Async Dynamic Micro-Batcher]            │
                                            (max_batch=16 | max_wait=5ms)            │
                                                      ▼                              │
                                            [Tier-2 Verifier: ONNX] ─────────────────┴──▶ [Filtered HDF5 Sink]
```

| Path | Role |
|---|---|
| `data/generate_hdf5_stream.py` | Synthetic 128×128 float32 detector frames (Poisson shot noise, read noise, dead/hot pixels) for 4 regimes → HDF5 |
| `models/tier1_gatekeeper.py` | 6.8k-param depthwise-separable ConvNet → FP32 ONNX (dynamic batch) → `quantize_static` INT8 (QDQ, per-channel) with a calibration reader → post-quantization temperature fit |
| `models/tier2_verifier.py` | ResNet-18 topology (half width, 2.8M params) with a penultimate-embedding forward hook; ONNX exposes `logits` + `embedding`; optional FP16 export |
| `models/common.py` | Shared preprocessing (log1p + per-frame standardization, which also cancels gain/offset drift), training loop, ONNX export |
| `pipeline/producer.py` | Pre-loads frames into RAM; PUSHes at a steady rate with optional 5x bursts; `perf_counter_ns` stamps at the *scheduled* acquisition time, so queueing delay caused by back-pressure is still counted |
| `pipeline/router_batcher.py` | `asyncio` PULL consumer with three modes: `adaptive`, `static`, `tier2_only` |
| `pipeline/metrics.py` | p50/p95/p99 latency, throughput, storage reduction |
| `benchmarks/analysis.py` | ECE and reliability diagrams, UMAP of embeddings, SNR sweep, per-split summaries |
| `benchmarks/run_burst_sweep.py` | Launches the real producer and router processes for every mode × load profile; plots throughput vs. p99 |
| `notebooks/generalization_and_viz.ipynb` | Calls `benchmarks/analysis.py` and displays every figure |

### Data regimes
| Split | Content |
|---|---|
| `train`, `val_id` | 85% background; 15% single rings or Gaussian peak clusters |
| `test_drift` | Same mix, with signal amplitude ×0.6 (40% lower SNR), ±15% gain wander and a ramping baseline offset |
| `test_ood` | 80% background; 12% concentric multi-rings (half overlaid with a streak), labelled as events; 8% streak-only artifacts, labelled as non-events. Neither class appears in training. |

## Quickstart
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m data.generate_hdf5_stream                  # ~650 MB of HDF5 in data/h5/
python -m models.tier1_gatekeeper                    # train, export, INT8-quantize, temperature-calibrate
python -m models.tier2_verifier --fp16               # train, export FP32 (+FP16) with embedding output
python -m benchmarks.analysis                        # calibration, UMAP, SNR sweep -> results/
python -m benchmarks.run_burst_sweep                 # ~3 min load test -> results/burst/
jupyter nbconvert --execute --to notebook --inplace notebooks/generalization_and_viz.ipynb
pytest -q tests
```

Run the live pipeline by hand in two terminals:
```bash
python -m pipeline.router_batcher --mode adaptive --out runs/demo
python -m pipeline.producer --h5 data/h5/test_ood.h5 --rate 400 --burst-every 2 --burst-len 0.5 --burst-mult 5 --duration 10
```

## Measured results
These numbers come from one run on an Apple-silicon laptop (CPU ONNX Runtime) with an entropy threshold of 0.5 bits. They come from synthetic data and a single seed, so treat them as indicative rather than definitive.

**Recall and storage reduction (offline, exact live routing rule)**

| Split | Adaptive recall | Static (Tier-1 only) recall | Adaptive reduction | Routed to Tier-2 |
|---|---|---|---|---|
| `val_id` | 98.5% | 98.0% | 86.9% | 0.3% |
| `test_drift` | **90.9%** | 86.7% | 85.4% | 2.2% |
| `test_ood` | 99.3% | 100.0% | 81.6% | 1.3% |

Storage reduction is capped by the event fraction: only about 13–19% of frames per split are real events, so roughly 81–87% is the most that can be removed without losing events. The OOD reduction is lower than the others because about 90% of the streak-only artifacts are kept (see below).

**SNR sweep.** The adaptive router has higher recall than the static threshold at every SNR level: 97.1% vs 93.8% at 0.8×, 81.0% vs 75.2% at 0.5× and 70.7% vs 59.9% at 0.4×. It gives up about 0.5–1.7 points of storage reduction to do so.

**Calibration (Tier-1, top-label ECE).** On `val_id`: FP32 0.0029, INT8 0.0032, INT8 + temperature scaling 0.0018. On `test_drift`: 0.0120, 0.0125 and 0.0140. INT8 changes ECE by less than 0.001. The temperature fitted on in-distribution data (T=0.85) slightly *worsens* ECE under drift. Every value is below 0.03.

**Burst load test (live, ZeroMQ, 4 s per run, `test_drift` + `test_ood` stream)**

| Profile | Tier-2 only, batch=1 (p99) | Static cascade (p99) | Adaptive + micro-batching (p99) |
|---|---|---|---|
| 400 FPS steady | 1.7 ms | 1.3 ms | 6.5 ms |
| 2,000 FPS steady | 4,425 ms (saturates at ~950 FPS) | 2.1 ms | 6.6 ms |
| 400 FPS + 5x bursts | 261 ms | 6.4 ms | 6.6 ms |

![throughput vs p99](results/burst/throughput_vs_p99.png)

### What I found out
- **The cascade is what delivers burst resilience.** Single-stage Tier-2 saturates at about 950 FPS. Under 5x bursts, both cascade modes cut p99 by about 97% (261 ms → ~6.5 ms).
- **Dynamic micro-batching does not help at this routing rate. It costs about 5 ms of p99.** Only about 1.5% of frames are uncertain, so batches average 1.1–1.2 frames, and each uncertain frame waits out `max_wait_ms`. Batching pays off when Tier-2 load is high: a lower entropy threshold, a more expensive verifier, or a slower device. Try `--max-wait-ms 0` or a lower `--entropy-threshold` to explore this.
- **OOD multi-rings are *not* sent to the uncertainty zone.** Tier-1 confidently saves 99% of them. In the UMAP they sit inside the "event" manifold rather than along the routing boundary. Streak-only artifacts have higher Tier-1 entropy (13% are routed), but Tier-2 never saw that class and keeps about 90% of them. The router errs toward keeping data, not discarding it, but it does not identify novel artifacts.

![UMAP](results/umap_routing.png)
![SNR sweep](results/snr_sweep.png)

## Design notes
- **Latency accounting.** Latency is decision time minus scheduled acquisition time, both from `time.perf_counter_ns()`, a system-wide monotonic clock on macOS and Linux. Because the producer stamps the scheduled time instead of the actual send time, coordinated omission cannot hide overload.
- **Mode definitions.** `static` runs Tier-1 and Tier-2 strictly frame by frame. `adaptive` batches Tier-1 opportunistically over whatever is already buffered, and runs Tier-2 batches in a worker thread so receiving never blocks.
- **Calibration.** Quantization uses 512 class-balanced training frames.
