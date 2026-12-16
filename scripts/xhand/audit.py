"""Independently verify train statistics, feature isolation and update counters."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from common import DATA, FPS, NAME, RAW, RGB, ROOT, STATE, manifest
from lerobot.datasets.compute_stats import aggregate_feature_stats, get_feature_stats


def audit_data() -> dict:
    rows = manifest()
    counts = {}
    for split in ("train", "val", "test"):
        meta = DATA / split / "meta"
        wanted = [r for r in rows if r["split"] == split]
        if json.loads((meta / "seeds.json").read_text()) != wanted:
            raise ValueError("Unexpected episode order")
        info = json.loads((meta / "info.json").read_text())
        expected = {
            RGB,
            STATE,
            "action",
            "timestamp",
            "episode_index",
            "frame_index",
            "index",
            "task_index",
        }
        n = sum(r["frames"] for r in wanted)
        if (
            set(info["features"]) != expected
            or info["fps"] != FPS
            or info["total_frames"] != n
            or info["total_episodes"] != len(wanted)
        ):
            raise ValueError("Metadata mismatch")
        counts[split] = {"episodes": len(wanted), "frames": n}
    stats = json.loads((DATA / "train/meta/stats.json").read_text())
    actions = {"train": [], "val": []}
    parts = {STATE: [], "action": []}
    for r in rows:
        split = r["split"]
        if split == "test":
            continue
        with h5py.File(RAW / f"{NAME}_seed{r['seed']}_xhand.hdf5") as f:
            g = f["traj_0"]
            n = r["frames"]
            if np.flatnonzero(g["success"][:])[0] + 1 != n:
                raise ValueError("Wrong cutoff")
            a = g["actions"][:n]
            actions[split].append(a)
            if split == "train":
                q = np.hstack([g[f"obs/agent/{s}_qpos"][:n] for s in ("left", "right")])
                for key, x in ((STATE, q), ("action", a)):
                    parts[key].append(get_feature_stats(x, axis=0, keepdims=False))
    for key, items in parts.items():
        ref = aggregate_feature_stats(items)
        for k in ("mean", "std"):
            np.testing.assert_allclose(stats[key][k], ref[k], atol=1e-7)
    for key in (STATE, "action", RGB):
        std = np.array(stats[key]["std"])
        if not np.all(np.isfinite(std) & (std > 0)):
            raise ValueError(f"Invalid std for {key}")
    distances = []
    for x in actions["val"]:
        for y in actions["train"]:
            n = min(len(x), len(y))
            distances.append(float(np.abs(x[:n] - y[:n]).mean()))
    if min(distances) == 0:
        raise ValueError("Identical command prefix")
    return {
        "counts": counts,
        "train_stats_verified": True,
        "min_train_val_prefix_mae": min(distances),
    }


def audit_training(path: Path) -> dict:
    checkpoint = path / "step_10000"
    state = torch.load(checkpoint / "resume.pt", map_location="cpu", weights_only=True)
    opt = state["optimizer"]
    counts = {int(v["step"]) for v in opt["state"].values()}
    params = [i for group in opt["param_groups"] for i in group["params"]]
    config = json.loads((checkpoint / "config.json").read_text())
    initial = [g["initial_lr"] for g in opt["param_groups"]]
    if (
        len(params) != len(set(params))
        or set(params) != set(opt["state"])
        or initial != [config["optimizer_lr"], config["optimizer_lr_backbone"]]
    ):
        raise ValueError("Optimizer groups or learning rates do not match")
    if (
        state["step"] != 10000
        or counts != {10000}
        or state["scheduler"]["last_epoch"] != 10000
    ):
        raise ValueError("Incomplete updates")
    if (checkpoint / "stats.json").read_bytes() != (
        DATA / "train/meta/stats.json"
    ).read_bytes():
        raise ValueError("Unexpected normalizer")
    return {
        "optimizer_steps": state["step"],
        "updated_tensors": len(opt["state"]),
        "initial_lrs": initial,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--run", type=Path, help="Audit a separate 10k training run")
    args = parser.parse_args()
    out = ROOT / "outputs/p2" / NAME
    if args.run:
        print(audit_training(args.run))
        raise SystemExit
    out.mkdir(parents=True, exist_ok=True)
    result = audit_data()
    if args.training:
        result.update(
            audit_training(ROOT / "outputs/p1" if NAME == "Handover" else out)
        )
    print(result)
    (out / "audit.json").write_text(json.dumps(result, indent=2))
