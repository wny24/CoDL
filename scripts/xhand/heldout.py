"""Measure open-loop action errors using recorded validation observations."""

import argparse
import json
from pathlib import Path

import torch
from common import DATA, RGB, SLUG, STATE
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from policy import load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    path = parser.parse_args().checkpoint
    model, pre, post = load(path)
    rows = json.loads((DATA / "val/meta/seeds.json").read_text())
    ds = LeRobotDataset(f"local/{SLUG}-val", root=DATA / "val")
    predictions = []
    targets = []
    for batch in torch.utils.data.DataLoader(ds, batch_size=32, num_workers=3):
        pred = model.predict_action_chunk(pre({k: batch[k] for k in (STATE, RGB)}))
        predictions.append(post(pred))
        targets.append(batch["action"])
    pred = torch.cat(predictions)
    actions = torch.cat(targets)
    results = []
    start = 0
    for row in rows:
        n = row["frames"]
        stop = start + n
        error = (pred[start:stop, 0] - actions[start:stop]).abs().reshape(n, 2, 19)
        # Compare a full execution window only where the labels exist.
        k = model.config.n_action_steps
        label = actions[start:stop].unfold(0, k, 1).transpose(1, 2)
        chunk_error = (pred[start : stop - k + 1, :k] - label).abs()
        results.append(
            {
                "seed": row["seed"],
                "first_mae_rad": error.mean().item(),
                "arm_mae_rad": error[:, :, :7].mean().item(),
                "hand_mae_rad": error[:, :, 7:].mean().item(),
                "window_mae_rad": chunk_error.mean().item(),
            }
        )
        start = stop
    if start != len(actions):
        raise ValueError("Unexpected episode boundaries")
    print(results)
    (path / "teacher_forced.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
