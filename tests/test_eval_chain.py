"""Task 6: closed-loop eval chain (spec §4.5).

Three tests per brief:
  1. test_gate_blocks_eval         — tampered/missing outputs/pose_gate.json
                                      -> eval_dodeca_sim.main() exits non-zero
                                      BEFORE any policy load / rollout
                                      (spec 反目标3 + Review Focus 3)
  2. test_single_step_chain_stub   — zero-action stub policy, 1 trial ->
                                      results.json with success/pose_hit/
                                      pose_err_mean_mm; pose comes from the
                                      1600x1200 side render, never the
                                      640x480 policy frames (Review Focus 5)
  3. test_forced_drop_visible_zero — tag_pose_from_rgb forced to visible=0 ->
                                      trial completes, pose_hit=false, no crash
                                      (Review Focus 2)

No VLM is ever loaded: the policy is a stub with reset/select_action only.
Tests write to tmp_path — outputs/ stays pristine except the gate file,
which is hijacked and restored in a finally block.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "eval_dodeca_sim.py"
GATE_JSON = ROOT / "outputs" / "pose_gate.json"


def _load_module():
    if not SCRIPT.is_file():
        pytest.fail(f"missing {SCRIPT}")
    spec = importlib.util.spec_from_file_location("eval_dodeca_sim", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StubPolicy:
    """Zero-action policy: reset()/select_action() only, no VLM load.

    Records every batch it receives so the test can assert the pose key
    reached the policy.
    """

    def __init__(self):
        self.batches = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def select_action(self, batch):
        self.batches.append(batch)
        return np.zeros(6, dtype=np.float32)


def _install_side_spy(mod, monkeypatch):
    """Spy render_side: record (cam, w, h), keep the real 1600x1200 render."""
    calls = []
    real = mod.render_side

    def spy(model, data, cam_name, width=1600, height=1200):
        calls.append((cam_name, width, height))
        return real(model, data, cam_name, width=width, height=height)

    monkeypatch.setattr(mod, "render_side", spy)
    return calls


def _install_pose_spy(mod, monkeypatch):
    """Spy pose_from_rgb: record every input shape, keep real detection."""
    shapes = []
    real = mod.tag_pose_from_rgb

    def spy(rgb, K, tag_id):
        shapes.append(tuple(rgb.shape))
        return real(rgb, K, tag_id)

    monkeypatch.setattr(mod, "tag_pose_from_rgb", spy)
    return shapes


def _assert_side_chain(side_calls, pose_shapes):
    """Detection input is the side render — and only the side render."""
    assert len(side_calls) >= 1, "render_side never called"
    assert all(
        name == "overhead_cam" and w == 1600 and h == 1200
        for name, w, h in side_calls
    ), f"side render calls wrong: {side_calls}"
    assert len(pose_shapes) >= 1, "tag_pose_from_rgb never called"
    assert len(pose_shapes) == len(side_calls), (
        "every side render must feed exactly one tag_pose_from_rgb call"
    )
    assert all(s == (1200, 1600, 3) for s in pose_shapes), (
        f"detection got non-side shapes: {pose_shapes}"
    )
    assert (480, 640, 3) not in pose_shapes, (
        "policy frame shape reached tag_pose_from_rgb"
    )


def _assert_batch_pose(stub):
    """Pose flowed into the policy batch as observation.pose (B=1, 4)."""
    assert stub.resets >= 1, "runner.reset() never called"
    assert stub.batches, "policy.select_action never called"
    batch0 = stub.batches[0]
    assert "observation.pose" in batch0, "pose key missing from batch"
    assert tuple(batch0["observation.pose"].shape) == (1, 10), (
        f"pose batch shape {tuple(batch0['observation.pose'].shape)}"
    )


def _assert_results_schema(out_dir, payload):
    """results.json schema (brief Step 1.2)."""
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results["mode"] == "pose_correct"
    assert results["summary"]["trials"] == 1
    trial = results["trial_results"][0]
    assert isinstance(trial["success"], bool)
    assert isinstance(trial["pose_hit"], bool)
    assert trial["pose_err_mean_mm"] is None or isinstance(
        trial["pose_err_mean_mm"], (float, int)
    )
    assert payload["summary"]["trials"] == 1


def test_gate_blocks_eval(monkeypatch, tmp_path):
    """Gate pass:false or missing -> main() non-zero, before load_policy/run_eval."""
    mod = _load_module()

    # Fail-fast sentinels: if the gate check is skipped, these blow up the test.
    monkeypatch.setattr(
        mod, "load_policy",
        lambda *a, **k: pytest.fail("load_policy called before gate check"),
    )
    monkeypatch.setattr(
        mod, "run_eval",
        lambda *a, **k: pytest.fail("run_eval called before gate check"),
    )

    argv = [
        "--trials", "1", "--pose", "--ckpt", "unused",
        "--out", str(tmp_path),
    ]
    original = GATE_JSON.read_bytes() if GATE_JSON.is_file() else None
    try:
        # Case 1: gate present but failed.
        GATE_JSON.parent.mkdir(parents=True, exist_ok=True)
        GATE_JSON.write_text(
            json.dumps(
                {"p95_mm": 99.0, "hit_rate": 0.0, "n": 100, "pass": False}
            ),
            encoding="utf-8",
        )
        rc = mod.main(argv)
        assert rc != 0, "failed gate must exit non-zero"

        # Case 2: gate json missing entirely.
        GATE_JSON.unlink()
        rc = mod.main(argv)
        assert rc != 0, "missing gate must exit non-zero"
    finally:
        if original is not None:
            GATE_JSON.write_bytes(original)
        else:
            GATE_JSON.unlink(missing_ok=True)


def test_single_step_chain_stub(monkeypatch, tmp_path):
    """Stub policy, 1 trial: side render -> pose_from_rgb -> batch -> action."""
    mod = _load_module()
    stub = _StubPolicy()
    side_calls = _install_side_spy(mod, monkeypatch)
    pose_shapes = _install_pose_spy(mod, monkeypatch)

    out_dir = tmp_path / "pose"
    payload = mod.run_eval(
        stub,
        pose_feed="correct",
        domain="clean",
        trials=1,
        out_dir=out_dir,
        max_steps=3,
        seed_base=0,
        device="cpu",
        task="pick up the dodecahedron",
    )

    _assert_side_chain(side_calls, pose_shapes)
    _assert_batch_pose(stub)
    _assert_results_schema(out_dir, payload)


def test_forced_drop_visible_zero(monkeypatch, tmp_path):
    """tag_pose_from_rgb forced to all-zero (visible=0): trial completes, pose_hit=false."""
    mod = _load_module()
    stub = _StubPolicy()
    monkeypatch.setattr(
        mod, "tag_pose_from_rgb",
        lambda *a, **k: np.zeros(10, dtype=np.float64),
    )

    out_dir = tmp_path / "pose"
    mod.run_eval(  # no exception == chain survives the drop
        stub,
        pose_feed="correct",
        domain="clean",
        trials=1,
        out_dir=out_dir,
        max_steps=2,
        seed_base=0,
        device="cpu",
        task="pick up the dodecahedron",
    )

    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    trial = results["trial_results"][0]
    assert trial["pose_hit"] is False, "zero-visibility must record pose_hit=false"
    assert trial["pose_err_mean_mm"] is None, "no hits -> no pose error"
    assert isinstance(trial["success"], bool)


def test_ckpt_pose_compat_guard(tmp_path):
    """final-review Important 1: mode/ckpt mis-pairing exits non-zero.

    check_ckpt_pose_compat must reject --pose against a baseline config and
    --no-pose against a pose config (both direct config.json and the
    pretrained_model/ layout, incl. JSON-string input_features), pass the
    matching pairs, and exit non-zero when no config.json can be found.
    """
    mod = _load_module()

    base = tmp_path / "baseline"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"input_features": ["observation.state",
                                       "observation.images.camera1"]}),
        encoding="utf-8",
    )

    pose = tmp_path / "pose"          # pretrained_model/ layout
    (pose / "pretrained_model").mkdir(parents=True)
    (pose / "pretrained_model" / "config.json").write_text(
        json.dumps({
            "input_features": '["observation.state", "observation.pose"]'
        }),
        encoding="utf-8",
    )

    missing = tmp_path / "no_config_here"

    # matching pairs pass (return None)
    assert mod.check_ckpt_pose_compat(base, want_pose=False) is None
    assert mod.check_ckpt_pose_compat(pose, want_pose=True) is None

    # mismatches exit non-zero
    with pytest.raises(SystemExit) as exc:
        mod.check_ckpt_pose_compat(base, want_pose=True)
    assert exc.value.code != 0
    with pytest.raises(SystemExit) as exc:
        mod.check_ckpt_pose_compat(pose, want_pose=False)
    assert exc.value.code != 0

    # no config.json anywhere -> non-zero
    with pytest.raises(SystemExit) as exc:
        mod.check_ckpt_pose_compat(missing, want_pose=False)
    assert exc.value.code != 0
