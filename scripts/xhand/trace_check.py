"""Check deployed inference against the official chunk API on a training-seed control."""

import argparse
from pathlib import Path

import numpy as np
import torch
from common import DATA, RGB, SLUG, STATE
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from policy import load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "trace", type=Path, help="Default-schedule rollout for training seed 0"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    ds = LeRobotDataset(f"local/{SLUG}-train", root=DATA / "train")
    trace = np.load(args.trace)
    model, pre, post = load(args.checkpoint)
    start = ds[0]
    np.testing.assert_array_equal(start[STATE].numpy(), trace["qpos"][0])
    k = model.config.n_action_steps
    reference = np.stack([ds[i]["action"].numpy() for i in range(k)])
    batch = pre(
        {
            RGB: start[RGB][None],
            STATE: start[STATE][None],
            "action": torch.tensor(reference)[None],
        }
    )
    np.testing.assert_allclose(
        post(batch["action"]).cpu().numpy()[0], reference, atol=1e-6
    )
    chunk = (
        post(model.predict_action_chunk({key: batch[key] for key in (RGB, STATE)}))
        .cpu()
        .numpy()[0, :k]
    )
    sent = trace["raw_prediction"][:k]
    delta = np.abs(chunk - sent)
    print(
        "first chunk deployment max error",
        delta.max(),
        "demonstration MAE",
        np.abs(reference - sent).mean(),
    )
    np.testing.assert_allclose(chunk, sent, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    main()
