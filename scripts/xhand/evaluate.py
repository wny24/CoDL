"""Evaluate local ACT checkpoints in fresh XHAND simulation episodes."""

import argparse
import json
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from common import HORIZONS, NAME, RESERVED, RGB, ROOT, STATE, H, W, manifest
from policy import load


@torch.inference_mode()
def episode(args, policy, seed, output):
    model, pre, post = policy
    model.reset()
    start = time.perf_counter()
    video = output / f"seed_{seed}.mp4"
    parent, child = socket.socketpair()
    with parent, child:
        cmd = [
            args.sim,
            Path(__file__).with_name("rollout.py"),
            str(child.fileno()),
            args.checkpoint / "setup.json",
            str(seed),
            str(args.horizon),
            video,
            args.initial,
        ]
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DISPLAY", "WAYLAND_DISPLAY", "CROSS_EEF_SIM_NO_RENDER")
        }
        with subprocess.Popen(cmd, env=env, pass_fds=[child.fileno()]) as proc:
            child.close()
            stream = parent.makefile("rb")
            try:
                parent.settimeout(120)
                received = 0
                while True:
                    buf = stream.read(152 + H * W * 3)
                    if not buf:
                        break
                    q = torch.from_numpy(
                        np.frombuffer(buf, np.float32, count=38).copy()
                    )
                    rgb = torch.from_numpy(
                        np.frombuffer(buf, np.uint8, offset=152).copy().reshape(H, W, 3)
                    )
                    obs = pre(
                        {STATE: q[None], RGB: rgb.permute(2, 0, 1)[None].float() / 255}
                    )
                    action = (
                        post(model.select_action(obs)).cpu().numpy().astype(np.float32)
                    )
                    if action.shape != (1, 38) or not np.isfinite(action).all():
                        raise ValueError("Invalid ACT prediction")
                    parent.sendall(action.tobytes())
                    received += 1
            finally:
                stream.close()
                parent.close()
    if proc.returncode:
        raise RuntimeError(f"Simulator failed on seed {seed}")
    row = json.loads(video.with_suffix(".json").read_text())
    if row.get("recorded_steps", row["steps"]) != received:
        raise ValueError("Control synchronization failure")
    row["seconds"] = time.perf_counter() - start
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sim", type=Path, default=ROOT / ".venv-crosseef/bin/python")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--horizon", type=int, default=HORIZONS[NAME])
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--execute", type=int, help="Number of actions executed per predicted chunk"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Use LeRobot ACT temporal ensembling at 20 Hz",
    )
    parser.add_argument("--initial", choices=["fixed", "demo"], default="fixed")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    if args.ensemble and args.execute is not None:
        parser.error("Ensembling requires one query per frame")
    setup = json.loads((args.checkpoint / "setup.json").read_text())
    if (
        setup.get("task", "Handover") != NAME
        or setup["fps"] != 20
        or setup["size"] != [W, H]
    ):
        parser.error("Checkpoint does not match XHAND_TASK or camera settings")
    seeds = args.seeds or [r["seed"] for r in manifest() if r["split"] == "val"]
    if len(set(seeds)) != len(seeds) or args.horizon <= 0:
        parser.error("Use unique seeds and a positive horizon")
    if args.initial == "demo" and (
        not args.out or not set(seeds) <= set(RESERVED[NAME][0])
    ):
        parser.error("Matched starts require explicit output and validation scenes")
    if NAME in ("LaptopCleanup", "CanSortDual") and not set(seeds) <= {
        r["seed"] for r in manifest() if r["split"] != "test"
    }:
        parser.error("Only training and validation scenes allowed during P2.5")
    torch.set_num_threads(2)
    if set(seeds).intersection(RESERVED[NAME][1]):
        parser.error("P2 excludes reserved test episodes")
    policies = [load(args.checkpoint) for _ in range(min(args.workers, len(seeds)))]
    for model, _, _ in policies:
        cfg = model.config
        if args.ensemble:
            from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

            cfg.n_action_steps = 1
            cfg.temporal_ensemble_coeff = 0.01
            model.temporal_ensembler = ACTTemporalEnsembler(0.01, cfg.chunk_size)
        if args.execute is not None:
            if not 1 <= args.execute <= cfg.chunk_size:
                parser.error("Invalid action count")
            cfg.n_action_steps = args.execute
    output = args.out or args.checkpoint / "validation"
    if (output / "summary.json").exists():
        parser.error("Use a fresh output location")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(len(policies)) as pool:
        for i in range(0, len(seeds), len(policies)):
            jobs = [
                pool.submit(episode, args, policy, seed, output)
                for policy, seed in zip(policies, seeds[i:])
            ]
            for job in jobs:
                row = job.result()
                print(row, flush=True)
                rows.append(row)
        count = sum(r["success"] for r in rows)
        summary = {
            "task": NAME,
            "initial": args.initial,
            "model_dir": os.path.relpath(args.checkpoint, ROOT),
            "checkpoint": args.checkpoint.name,
            "execute": cfg.n_action_steps,
            "ensemble": cfg.temporal_ensemble_coeff,
            "horizon": args.horizon,
            "successes": count,
            "episodes": len(rows),
            "rate": count / len(rows),
            "results": rows,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
