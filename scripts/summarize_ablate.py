"""Aggregate the robustness-profile matrix (clean/hard x pose feeds).

Reads eval_ablate/<mode>/results.json plus the two clean anchors from
eval_r1+eval_r2 (baseline & pose_correct, 100 trials each) and prints a
markdown table: success rate, stage reach, drop-err p50, pose hit rate.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def row(label: str, payloads: list[dict]) -> str:
    n = sum(p["trials"] for p in payloads)
    succ = sum(round(p["summary"]["success_rate"] * p["trials"])
               for p in payloads)
    stages: dict[str, int] = {}
    drops = []
    hits = []
    for p in payloads:
        for k, v in p["summary"]["stage_counts"].items():
            stages[k] = stages.get(k, 0) + v
        for r in p["trial_results"]:
            if "drop_err_mm" in r:
                drops.append(r["drop_err_mm"])
        h = p["summary"]["pose_hit_rate"]
        if h is not None:
            hits.append(h * p["trials"])
    import statistics
    drop_p50 = statistics.median(drops) if drops else None
    hit = (sum(hits) / n) if hits else None
    place = stages.get("place", 0)
    return (
        f"| {label} | {succ}/{n} | {succ / n:.1%} | {place / n:.1%} "
        f"| {'—' if drop_p50 is None else f'{drop_p50:.0f}mm'} | {('—' if hit is None else f'{hit:.0%}')} |"
    )


def main() -> None:
    anchors = [
        ("baseline clean (anchor)", [
            load(ROOT / "outputs/eval_r1/baseline/results.json"),
            load(ROOT / "outputs/eval_r2/baseline/results.json"),
        ]),
        ("full correct clean (anchor)", [
            load(ROOT / "outputs/eval_r1/pose/results.json"),
            load(ROOT / "outputs/eval_r2/pose/results.json"),
        ]),
        ("E1 full zero clean", [
            load(ROOT / "outputs/eval_ablate/pose_zero/results.json"),
        ]),
        ("E2 full box clean", [
            load(ROOT / "outputs/eval_ablate/pose_box/results.json"),
        ]),
        ("E3 baseline hard", [
            load(ROOT / "outputs/eval_ablate/baseline_hard/results.json"),
        ]),
        ("E4 full correct hard", [
            load(ROOT / "outputs/eval_ablate/pose_correct_hard/results.json"),
        ]),
        ("E5 full zero hard", [
            load(ROOT / "outputs/eval_ablate/pose_zero_hard/results.json"),
        ]),
    ]
    print("| cell | success | rate | reach-place | drop p50 | hit |")
    print("|---|---|---|---|---|---|")
    for label, ps in anchors:
        ps = [p for p in ps if p is not None]
        if not ps:
            print(f"| {label} | MISSING | | | | |")
            continue
        print(row(label, ps))


if __name__ == "__main__":
    main()
