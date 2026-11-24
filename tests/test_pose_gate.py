"""Task 2: precision gate (§4.5a) — P95 ≤ 25 mm, hit ≥ 90%, n ≥ 100.

The test body IS the gate: it samples ≥100 random desktop poses, runs the
side-render → pose_from_rgb chain, and asserts the thresholds. scripts/pose_gate.py
must produce a matching outputs/pose_gate.json for the eval harness.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = ROOT / "scripts" / "pose_gate.py"
GATE_JSON = ROOT / "outputs" / "pose_gate.json"

P95_MAX_MM = 25.0
HIT_MIN = 0.90
N_MIN = 100


def _load_gate_module():
    if not GATE_SCRIPT.is_file():
        pytest.fail(f"missing {GATE_SCRIPT}")
    spec = importlib.util.spec_from_file_location("pose_gate", GATE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_100_frames():
    """Random desktop poses (±5 cm, yaw random): P95≤25 mm and hit≥0.90."""
    mod = _load_gate_module()
    assert hasattr(mod, "run_gate"), "pose_gate.run_gate missing"

    result = mod.run_gate(n=100, seed=0)
    assert set(result) >= {"p95_mm", "hit_rate", "n", "pass"}

    n = int(result["n"])
    hit_rate = float(result["hit_rate"])
    p95_mm = float(result["p95_mm"])
    passed = bool(result["pass"])

    assert n >= N_MIN, f"n={n} < {N_MIN}"
    assert hit_rate >= HIT_MIN, f"hit_rate={hit_rate:.3f} < {HIT_MIN}"
    assert p95_mm <= P95_MAX_MM, f"p95={p95_mm:.2f} mm > {P95_MAX_MM}"
    assert passed is True, (
        f"gate pass flag false: p95={p95_mm:.2f} hit={hit_rate:.3f} n={n}"
    )


def test_gate_json_schema_when_present():
    """If outputs/pose_gate.json exists, it must match the contract."""
    if not GATE_JSON.is_file():
        pytest.skip("outputs/pose_gate.json not written yet")
    data = json.loads(GATE_JSON.read_text(encoding="utf-8"))
    assert set(data) == {"p95_mm", "hit_rate", "n", "pass"}
    assert isinstance(data["pass"], bool)
    assert data["n"] >= 1
    assert 0.0 <= data["hit_rate"] <= 1.0
    assert data["p95_mm"] >= 0.0
