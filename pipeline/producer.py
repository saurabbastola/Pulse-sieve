"""Detector stream emulator: replays HDF5 frames over a ZeroMQ PUSH socket.

Frames are pre-loaded into RAM, then sent at a target rate with optional 5x
burst windows. Each message is multipart: [header JSON, raw float32 bytes].

Timestamps are the *scheduled acquisition time* (t0 + cumulative period) from
``time.perf_counter_ns()``, not the moment ``send`` returns. If the consumer
applies back-pressure the queueing delay is therefore still charged to latency
(avoids coordinated omission).

CLI:
    python -m pipeline.producer --h5 data/h5/test_ood.h5 --rate 400 \
        --burst-every 2.0 --burst-len 0.5 --burst-mult 5 --duration 10
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import zmq

from data.generate_hdf5_stream import load_h5

END = b'{"end": true}'


def rate_at(t_s: float, rate: float, burst_every: float, burst_len: float, burst_mult: float) -> float:
    """Instantaneous frame rate: ``rate`` baseline, ``rate*burst_mult`` during the
    first ``burst_len`` seconds of every ``burst_every``-second window."""
    if burst_every > 0 and (t_s % burst_every) < burst_len:
        return rate * burst_mult
    return rate


def stream(sock, frames, labels, kinds, rate, duration, burst_every=0.0, burst_len=0.0, burst_mult=5.0) -> int:
    n = len(frames)
    t0 = time.perf_counter_ns()
    t_sched = t0
    i = 0
    while t_sched - t0 < duration * 1e9:
        while time.perf_counter_ns() < t_sched:  # busy-wait: sleep() granularity is too coarse for 2 kHz
            pass
        j = i % n
        hdr = {"id": i, "t_ns": t_sched, "label": int(labels[j]), "kind": int(kinds[j])}
        sock.send_multipart([json.dumps(hdr).encode(), frames[j]], copy=False)
        i += 1
        t_sched += int(1e9 / rate_at((t_sched - t0) / 1e9, rate, burst_every, burst_len, burst_mult))
    sock.send_multipart([END, b""])
    return i


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", nargs="+", default=["data/h5/test_ood.h5"], help="one or more HDF5 files (concatenated, shuffled)")
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--rate", type=float, default=400.0, help="steady-state frames per second")
    ap.add_argument("--duration", type=float, default=10.0, help="seconds")
    ap.add_argument("--burst-every", type=float, default=0.0, help="burst period in s (0 = no bursts)")
    ap.add_argument("--burst-len", type=float, default=0.5)
    ap.add_argument("--burst-mult", type=float, default=5.0)
    ap.add_argument("--warmup", type=float, default=1.0, help="seconds to wait for the consumer to connect")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    parts = [load_h5(p) for p in a.h5]
    frames, labels, kinds = (np.concatenate(x) for x in zip(*parts))
    perm = np.random.default_rng(a.seed).permutation(len(frames))
    frames = np.ascontiguousarray(frames[perm])
    labels, kinds = labels[perm], kinds[perm]

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.SNDHWM, 2000)
    sock.bind(a.endpoint)
    time.sleep(a.warmup)
    sent = stream(sock, list(frames), labels, kinds, a.rate, a.duration, a.burst_every, a.burst_len, a.burst_mult)
    print(json.dumps({"sent": sent, "duration_s": a.duration}))
    sock.close(linger=-1)  # flush everything, including END
    ctx.term()


if __name__ == "__main__":
    main()
