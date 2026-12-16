"""Separate query-aligned errors on recorded observations from synchronous rollout deviations."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from common import DATA, NAME, RGB, ROOT, SLUG, STATE, manifest
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from policy import load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("label")
    args = parser.parse_args()
    meta = json.loads((args.rollout / "summary.json").read_text())
    seeds = {r["seed"] for r in meta["results"]}
    split = "train" if seeds == {0} else "val"
    rows = [r for r in manifest() if r["split"] == split]
    if not seeds <= {r["seed"] for r in rows}:
        raise ValueError("Development scenes only")
    ds = LeRobotDataset(f"local/{SLUG}-{split}", root=DATA / split)
    model, pre, post = load(args.model)
    k = meta["execute"]
    start = 0
    results = []
    for r in rows:
        seed = r["seed"]
        n = r["frames"]
        if seed in seeds:
            obs = [ds[start + i] for i in range(0, n, k)]
            pred = (
                post(
                    model.predict_action_chunk(
                        pre(
                            {
                                key: torch.stack([o[key] for o in obs])
                                for key in (STATE, RGB)
                            }
                        )
                    )
                )[:, :k]
                .reshape(-1, 38)[:n]
                .cpu()
                .numpy()
            )
            with np.load(args.rollout / f"seed_{seed}.npz") as tr:
                raw = tr["raw_prediction"]
            import h5py
            from common import RAW

            with h5py.File(RAW / f"{NAME}_seed{seed}_xhand.hdf5") as f:
                target = f["traj_0/actions"][:n]
            edges = (
                [0, 350, 600, 720, n]
                if NAME == "LaptopCleanup"
                else [0, 400, 650, 950, n - 10, n]
            )
            for a, b in itertools.pairwise(edges):
                b = min(b, len(raw))
                if b <= a:
                    continue
                results.append(
                    {
                        "seed": seed,
                        "start": a,
                        "stop": b,
                        "recorded": float(np.abs(pred[a:b] - target[a:b]).mean()),
                        "deployed": float(np.abs(raw[a:b] - target[a:b]).mean()),
                    }
                )
        start += n
    out = ROOT / "outputs/p25" / NAME / "analysis" / args.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "errors.json").write_text(json.dumps(results, indent=2))
    for i in sorted({r["start"] for r in results}):
        print(
            i,
            [
                round(float(np.mean([r[key] for r in results if r["start"] == i])), 5)
                for key in ("recorded", "deployed")
            ],
        )


if __name__ == "__main__":
    main()
