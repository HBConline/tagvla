"""Build the 250-episode data-efficiency subset (spec main line).

Random 250 of 1000 episodes (seed=42), physical split via lerobot's
split_dataset (re-encodes video files), then recompute numeric stats so
normalization never sees held-out episodes.
"""
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import split_dataset, recompute_stats

ROOT = "data/dodeca_pickplace_sim_20261127"
OUT = "data/eff250"

ds = LeRobotDataset(repo_id="local/dodeca_pickplace_sim_20261127", root=ROOT)
rng = np.random.default_rng(42)
eps = sorted(int(i) for i in rng.choice(ds.meta.total_episodes, 250, replace=False))
print(f"subset: {len(eps)} episodes, first10={eps[:10]}", flush=True)

res = split_dataset(ds, {"train": eps}, output_dir=OUT)
sub = res["train"]
print(f"split done: {sub.num_episodes} eps, {len(sub)} frames", flush=True)

sub = recompute_stats(sub)
print("stats recomputed", flush=True)
print(f"SUBSET DONE -> {OUT}/train", flush=True)
