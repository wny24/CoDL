"""Create independent image-backed LeRobot datasets and verify every saved frame."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import DATA, FPS, RGB, SLUG, STATE, TASK, H, W, manifest
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def convert(split):
    rows = [r for r in manifest() if r["split"] == split]
    root = DATA / split
    repo = f"local/{SLUG}-{split}"
    features = {
        RGB: {
            "dtype": "image",
            "shape": (H, W, 3),
            "names": ["height", "width", "channels"],
        },
        STATE: {"dtype": "float32", "shape": (38,), "names": None},
        "action": {"dtype": "float32", "shape": (38,), "names": None},
    }
    ds = LeRobotDataset.create(
        repo,
        FPS,
        root=root,
        features=features,
        use_videos=False,
        robot_type="xarm7_xhand",
        image_writer_threads=4,
    )
    for r in rows:
        with np.load(DATA / f"{r['seed']}.npz") as src:
            for rgb, q, a in zip(src["rgb"], src["qpos"], src["action"], strict=True):
                ds.add_frame({RGB: rgb, STATE: q, "action": a, "task": TASK})
        ds.save_episode()
        print(split, r, flush=True)
    ds.finalize()
    ds.stop_image_writer()
    (root / "meta/seeds.json").write_text(json.dumps(rows, indent=2))
    check = LeRobotDataset(repo, root=root)
    index = 0
    for episode, r in enumerate(rows):
        with np.load(DATA / f"{r['seed']}.npz") as src:
            for t, (rgb, q, a) in enumerate(
                zip(src["rgb"], src["qpos"], src["action"], strict=True)
            ):
                x = check[index]
                if not (
                    int(x["episode_index"]) == episode
                    and int(x["frame_index"]) == t
                    and abs(float(x["timestamp"]) - t / FPS) < 1e-4
                    and np.array_equal(x[STATE].numpy(), q)
                    and np.array_equal(x["action"].numpy(), a)
                    and np.array_equal(
                        np.rint(x[RGB].numpy().transpose(1, 2, 0) * 255), rgb
                    )
                ):
                    raise ValueError(f"Mismatch {split} {episode} {t}")
                index += 1
    if index != len(check) or index != sum(r["frames"] for r in rows):
        raise ValueError("Incomplete conversion")
    print("Verified", split, index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean", action="store_true", help="Remove transient NPZs after verification"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    args = parser.parse_args()
    rows = manifest()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Specify each split once")
    with ProcessPoolExecutor(len(args.splits)) as pool:
        list(pool.map(convert, args.splits))
    if args.clean:
        for r in rows:
            if r["split"] in args.splits:
                (DATA / f"{r['seed']}.npz").unlink()
