"""Fast unit checks for the pure-logic pieces (no trained models needed)."""
import numpy as np

from benchmarks.analysis import ece
from data.generate_hdf5_stream import MULTI_RING, STREAK, make_split
from models.common import preprocess
from pipeline.metrics import PipelineMetrics
from pipeline.producer import rate_at
from pipeline.router_batcher import DROPPED, SAVED, TIER2, binary_entropy, tier1_route


def test_splits_shapes_and_labels():
    f, l, k = make_split("test_ood", 200, seed=1)
    assert f.shape == (200, 128, 128) and f.dtype == np.float32
    assert set(np.unique(k)) <= {0, MULTI_RING, STREAK}
    assert (l == (k == MULTI_RING)).all()  # streak-only frames are artifacts, not events
    x = preprocess(f[:4])
    assert x.shape == (4, 1, 128, 128)
    assert np.allclose(x.mean(axis=(1, 2, 3)), 0, atol=1e-4)


def test_routing_rule():
    logits = np.array([[5.0, -5.0], [0.0, 0.1], [-5.0, 5.0]])
    route, p, h = tier1_route(logits, temperature=1.0, entropy_threshold=0.5)
    assert route.tolist() == [DROPPED, TIER2, SAVED]
    assert binary_entropy(np.array([0.5]))[0] == 1.0


def test_ece_zero_for_perfect_calibration():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]] * 50)
    labels = np.array([0, 1] * 50)
    assert ece(probs, labels)[0] == 0.0
    assert abs(ece(np.full((100, 2), 0.5) + [0, 1e-9], np.zeros(100, int))[0] - 0.5) < 1e-6


def test_metrics_percentiles_and_reduction():
    m = PipelineMetrics()
    for i in range(100):
        m.record(0, "dropped" if i < 90 else "saved", 10, saved=i >= 90, now_ns=(i + 1) * 1_000_000)
    s = m.summary()
    assert s["storage_reduction_pct"] == 90.0
    assert abs(s["latency_ms"]["p50"] - 50.5) < 1e-9


def test_burst_schedule():
    assert rate_at(0.1, 400, 1.0, 0.25, 5) == 2000
    assert rate_at(0.5, 400, 1.0, 0.25, 5) == 400
    assert rate_at(0.1, 400, 0.0, 0.25, 5) == 400
