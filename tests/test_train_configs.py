"""Task 5: dual train configs — drift guard, pose feature injection, smoke asserts.

`test_pose_yaml_declares_feature` replays the exact injection path lerobot_train
uses (`extract_path_fields_from_config` -> `PreTrainedConfig.from_pretrained`
with flattened yaml policy overrides), so it fails when the yaml cannot express
`observation.pose` and passes only when the resolved SmolVLAConfig carries it.

`test_smoke_checkpoint_has_pose_norm` asserts on real smoke output and
skip-with-reason until the pose smoke has run (Task 5 Step 4).
"""
import json
from pathlib import Path

import pytest
import yaml

import lerobot.policies.smolvla.configuration_smolvla  # registers the "smolvla" choice
from lerobot.configs.parser import extract_path_fields_from_config, get_path_arg, get_yaml_overrides
from lerobot.configs.policies import PreTrainedConfig

ROOT = Path(__file__).resolve().parents[1]
BASELINE_YAML = ROOT / "configs" / "dodeca_sim_baseline.yaml"
POSE_YAML = ROOT / "configs" / "dodeca_sim_pose.yaml"
POSE_SMOKE_RUN = ROOT / "outputs" / "train" / "dodeca_sim_smoke_pose"

# Brief Step 1: everything except dataset.repo_id / output_dir / the pose switch must be equal.
ALLOWED_DIFFS = {"dataset.repo_id", "output_dir", "policy.input_features"}


def _load(path: Path) -> dict:
    assert path.is_file(), f"missing train config: {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _diff_paths(a: dict, b: dict, prefix: str = "") -> set[str]:
    """Dotted paths where the two yaml documents differ (missing key counts as a diff)."""
    diffs: set[str] = set()
    if isinstance(a, dict) and isinstance(b, dict):
        for key in set(a) | set(b):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in a or key not in b:
                diffs.add(path)
            else:
                diffs |= _diff_paths(a[key], b[key], path)
    elif a != b:
        diffs.add(prefix)
    return diffs


def resolve_policy_config(yaml_path: Path) -> PreTrainedConfig:
    """Resolve the policy section the same way lerobot_train does.

    `extract_path_fields_from_config` pops `policy.path` and flattens the rest of
    the `policy` block into CLI-style overrides; `PreTrainedConfig.from_pretrained`
    then merges them over the base checkpoint's config.json.
    """
    if not (ROOT / "checkpoints" / "smolvla_base").is_dir():
        pytest.skip("checkpoints/smolvla_base not present (CI has no weights)")
    cleaned = extract_path_fields_from_config(str(yaml_path), ["policy", "reward_model"])
    overrides = get_yaml_overrides("policy")
    return PreTrainedConfig.from_pretrained(get_path_arg("policy"), cli_overrides=overrides)


def test_differs_only_by_pose():
    baseline = _load(BASELINE_YAML)
    pose = _load(POSE_YAML)
    diffs = _diff_paths(baseline, pose)
    unexpected = diffs - ALLOWED_DIFFS
    assert not unexpected, f"train configs drifted beyond the pose switch: {sorted(unexpected)}"
    # Both are real-run configs (smoke overrides steps/output_dir on the CLI).
    assert baseline["steps"] == 15000, baseline["steps"]
    assert pose["steps"] == 15000, pose["steps"]
    # The comparison is only valid when both runs train on the same data.
    assert baseline["dataset"]["repo_id"] == pose["dataset"]["repo_id"]


def test_pose_yaml_declares_feature():
    pose_cfg = resolve_policy_config(POSE_YAML)
    feat = pose_cfg.input_features.get("observation.pose")
    assert feat is not None, "pose yaml did not inject observation.pose into input_features"
    assert list(feat.shape) == [10], feat.shape
    # Baseline stays stock: no pose feature -> prepare_pose returns None.
    baseline_cfg = resolve_policy_config(BASELINE_YAML)
    assert "observation.pose" not in baseline_cfg.input_features


def test_pose_yaml_keeps_base_features():
    """The JSON input_features override must MERGE, not replace, base features.

    A replace would silently drop observation.state/cameras from the trained
    config — catastrophic and easy to miss, so pin the merge semantics here.
    """
    pose_cfg = resolve_policy_config(POSE_YAML)
    for key in (
        "observation.state",
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    ):
        assert key in pose_cfg.input_features, f"{key} lost by the pose yaml override"
    assert "observation.pose" in pose_cfg.input_features


def test_resolved_configs_load_vlm_weights():
    """Both runs must init from the pretrained VLM, not a scratch expert.

    `load_vlm_weights` is not declared in either yaml; it comes from
    `checkpoints/smolvla_base/config.json` (`load_vlm_weights: true`) via the
    policy-path resolution. If a future base config dropped or flipped the
    field, both Step-5 runs would silently train from a non-VLM init — pin it
    on the resolved configs the training loop actually uses.
    """
    for yaml_path in (BASELINE_YAML, POSE_YAML):
        cfg = resolve_policy_config(yaml_path)
        assert cfg.load_vlm_weights is True, (
            f"{yaml_path.name}: load_vlm_weights={cfg.load_vlm_weights!r} "
            "(expected True from checkpoints/smolvla_base/config.json)"
        )


def test_lerobot_train_wires_pose_augmentation():
    """The site-packages lerobot_train patch must gate the augmentation on the
    declared pose feature (its .venv location means a venv recreation silently
    drops it — this test fails loudly when that happens)."""
    import lerobot.scripts.lerobot_train as lt

    src = Path(lt.__file__).read_text(encoding="utf-8")
    assert "_wrap_pose_augmented_dataset" in src, "lerobot_train.py lost the pose augmentation wrap"
    assert '"observation.pose" in' in src, "lerobot_train.py lost the pose-declaration gate"


def test_smoke_checkpoint_has_pose_norm():
    ckpts = sorted((POSE_SMOKE_RUN / "checkpoints").glob("*/pretrained_model"))
    if not ckpts:
        pytest.skip(
            f"pose smoke not run yet (expected {POSE_SMOKE_RUN}/checkpoints/*/pretrained_model) "
            "- run Task 5 Step 4 smoke first"
        )
    pretrained = ckpts[-1]

    # Saved policy config carries the feature (controller's assertion point).
    policy_cfg = json.loads((pretrained / "config.json").read_text(encoding="utf-8"))
    assert "observation.pose" in policy_cfg["input_features"]
    assert list(policy_cfg["input_features"]["observation.pose"]["shape"]) == [10]

    # Saved preprocessor has a normalizer entry for pose (brief Step 1 / Step 4).
    pre = json.loads((pretrained / "policy_preprocessor.json").read_text(encoding="utf-8"))
    normalizers = [s for s in pre["steps"] if s.get("registry_name") == "normalizer_processor"]
    assert normalizers, f"no normalizer_processor step in {pretrained / 'policy_preprocessor.json'}"
    feats = normalizers[0]["config"]["features"]
    assert "observation.pose" in feats, sorted(feats)
    assert list(feats["observation.pose"]["shape"]) == [10]
