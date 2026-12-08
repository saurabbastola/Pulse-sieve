"""Asynchronous two-tier router with a dynamic micro-batcher for Tier-2.

Modes
  adaptive    Tier-1 INT8 on opportunistic batches of whatever has arrived;
              confident noise -> drop, confident hit -> save,
              uncertain (entropy > threshold) -> asyncio.Queue -> micro-batcher
              (flush at ``max_batch`` frames or ``max_wait_ms``) -> Tier-2 in a
              worker thread, so receiving and Tier-1 never stall on Tier-2.
  static      Same routing, but strictly frame-by-frame: Tier-1 batch=1 and
              uncertain frames run Tier-2 inline at batch=1 (no dynamic batching).
  tier2_only  Every frame goes through Tier-2 at batch=1 (single-stage baseline).

Outputs in ``--out``: ``saved.h5`` (kept frames + ids), ``frames.csv``
(per-frame route/decision/latency) and ``summary.json`` (metrics + recall).

CLI:
    python -m pipeline.router_batcher --mode adaptive --out runs/demo
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path

import h5py
import numpy as np
import onnxruntime as ort
import zmq
import zmq.asyncio

from models.common import preprocess
from pipeline.metrics import PipelineMetrics

DROPPED, TIER2, SAVED = 0, 1, 2
ROUTE_NAMES = {DROPPED: "dropped", TIER2: "tier2", SAVED: "saved"}
FRAME_SHAPE = (128, 128)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Entropy in bits of a Bernoulli(p); 1.0 = maximally uncertain."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def tier1_route(logits: np.ndarray, temperature: float, entropy_threshold: float):
    """Routing rule shared by the live router and the offline analysis.
    Returns (route[N] in {DROPPED, TIER2, SAVED}, p_hit[N], entropy[N])."""
    p_hit = softmax(logits, temperature)[:, 1]
    h = binary_entropy(p_hit)
    route = np.where(h > entropy_threshold, TIER2, np.where(p_hit >= 0.5, SAVED, DROPPED))
    return route, p_hit, h


def make_session(path: str, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


class H5Sink:
    """Append-only HDF5 writer for kept frames."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = h5py.File(path, "w")
        self.frames = self.f.create_dataset("frames", (0, *FRAME_SHAPE), np.float32, maxshape=(None, *FRAME_SHAPE), chunks=(1, *FRAME_SHAPE))
        self.ids = self.f.create_dataset("ids", (0,), np.int64, maxshape=(None,))

    def append(self, frames: np.ndarray, ids: list[int]) -> None:
        if not len(ids):
            return
        n = self.ids.shape[0]
        self.frames.resize(n + len(ids), axis=0)
        self.ids.resize(n + len(ids), axis=0)
        self.frames[n:] = frames
        self.ids[n:] = ids

    def close(self):
        self.f.close()


class Router:
    def __init__(self, a):
        self.a = a
        self.mode = a.mode
        self.temperature = json.loads(Path(a.calib).read_text())["temperature"] if self.mode != "tier2_only" else 1.0
        self.t1 = make_session(a.tier1, threads=1) if self.mode != "tier2_only" else None
        self.t2 = make_session(a.tier2)
        self.sink = H5Sink(a.out / "saved.h5")
        self.metrics = PipelineMetrics()
        self.rows: list[tuple] = []  # id, label, kind, route, saved, latency_ns, batch_size
        self.queue: asyncio.Queue = asyncio.Queue()
        self.t2_batches: list[int] = []

    # --- bookkeeping ---------------------------------------------------------
    def _finish(self, hdrs, frames, route: int, keep: np.ndarray, batch_size: int) -> None:
        now = time.perf_counter_ns()
        self.sink.append(frames[keep], [h["id"] for h, k in zip(hdrs, keep) if k])
        for h, k in zip(hdrs, keep):
            self.metrics.record(h["t_ns"], ROUTE_NAMES[route] if route != TIER2 else ("tier2_saved" if k else "tier2_dropped"),
                                frames[0].nbytes, bool(k), now)
            self.rows.append((h["id"], h["label"], h["kind"], route, int(k), now - h["t_ns"], batch_size))

    def _tier2(self, x: np.ndarray) -> np.ndarray:
        return self.t2.run(["logits"], {"frames": x})[0].argmax(1) == 1

    # --- per-mode handlers ---------------------------------------------------
    def handle_sequential(self, hdrs, frames) -> None:
        """static / tier2_only: one frame at a time, everything inline."""
        x = preprocess(frames)
        if self.mode == "tier2_only":
            self._finish(hdrs, frames, TIER2, self._tier2(x), 1)
            return
        route = tier1_route(self.t1.run(["logits"], {"frames": x})[0], self.temperature, self.a.entropy_threshold)[0][0]
        if route == TIER2:
            self._finish(hdrs, frames, TIER2, self._tier2(x), 1)
        else:
            self._finish(hdrs, frames, route, np.array([route == SAVED]), 1)

    def handle_adaptive(self, hdrs, frames) -> None:
        routes = tier1_route(self.t1.run(["logits"], {"frames": preprocess(frames)})[0], self.temperature, self.a.entropy_threshold)[0]
        for r in (DROPPED, SAVED):
            m = routes == r
            if m.any():
                self._finish([h for h, k in zip(hdrs, m) if k], frames[m], r, np.full(m.sum(), r == SAVED), len(frames))
        for i in np.flatnonzero(routes == TIER2):
            self.queue.put_nowait((hdrs[i], frames[i]))

    async def micro_batcher(self) -> None:
        """Flush to Tier-2 when ``max_batch`` frames are waiting or ``max_wait_ms``
        has elapsed since the first frame of the batch was taken."""
        loop = asyncio.get_running_loop()
        stop = False
        while not stop:
            item = await self.queue.get()
            if item is None:
                break
            batch = [item]
            deadline = loop.time() + self.a.max_wait_ms / 1e3
            while len(batch) < self.a.max_batch:
                try:
                    async with asyncio.timeout(max(deadline - loop.time(), 0)):
                        item = await self.queue.get()
                except TimeoutError:
                    break
                if item is None:
                    stop = True
                    break
                batch.append(item)
            hdrs = [b[0] for b in batch]
            frames = np.stack([b[1] for b in batch])
            keep = await asyncio.to_thread(self._tier2, preprocess(frames))
            self.t2_batches.append(len(batch))
            self._finish(hdrs, frames, TIER2, keep, len(batch))

    # --- main loop ------------------------------------------------------------
    async def run(self) -> dict:
        ctx = zmq.asyncio.Context()
        sock = ctx.socket(zmq.PULL)
        sock.setsockopt(zmq.RCVHWM, 2000)
        sock.connect(self.a.endpoint)
        batcher = asyncio.create_task(self.micro_batcher()) if self.mode == "adaptive" else None
        done = False
        while not done:
            msgs = [await sock.recv_multipart()]
            if self.mode == "adaptive":  # opportunistic Tier-1 batch: take whatever is already buffered
                while len(msgs) < self.a.tier1_max_batch and sock.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    msgs.append(await sock.recv_multipart())
            hdrs = [json.loads(m[0]) for m in msgs]
            done = any(h.get("end") for h in hdrs)
            keep = [i for i, h in enumerate(hdrs) if not h.get("end")]
            if not keep:
                continue
            hdrs = [hdrs[i] for i in keep]
            frames = np.stack([np.frombuffer(msgs[i][1], np.float32).reshape(FRAME_SHAPE) for i in keep])
            (self.handle_adaptive if self.mode == "adaptive" else self.handle_sequential)(hdrs, frames)
            await asyncio.sleep(0)  # let the micro-batcher run between receives
        if batcher:
            await self.queue.put(None)
            await batcher
        sock.close()
        ctx.term()
        self.sink.close()
        return self.report()

    def report(self) -> dict:
        s = self.metrics.summary()
        rows = np.array(self.rows, dtype=np.int64).reshape(-1, 7)
        hits = rows[:, 1] == 1
        s.update(mode=self.mode, entropy_threshold=self.a.entropy_threshold,
                 event_recall=float(rows[hits, 4].mean()) if hits.any() else None,
                 tier2_mean_batch=float(np.mean(self.t2_batches)) if self.t2_batches else None)
        out = self.a.out
        with open(out / "frames.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "label", "kind", "route", "saved", "latency_ns", "batch_size"])
            w.writerows(rows.tolist())
        (out / "summary.json").write_text(json.dumps(s, indent=2, default=float))
        return s


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["adaptive", "static", "tier2_only"], default="adaptive")
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--tier1", default="artifacts/tier1_int8.onnx")
    ap.add_argument("--tier2", default="artifacts/tier2_fp32.onnx")
    ap.add_argument("--calib", default="artifacts/tier1_calib.json")
    ap.add_argument("--entropy-threshold", type=float, default=0.5, help="bits; above -> route to Tier-2")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--max-wait-ms", type=float, default=5.0)
    ap.add_argument("--tier1-max-batch", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("runs/latest"))
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(asyncio.run(Router(a).run()), indent=2, default=float))


if __name__ == "__main__":
    main()
