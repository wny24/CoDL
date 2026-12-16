"""Simulate an episode using only actions received from a separate ACT process."""

import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
from common import FPS, NAME, H, W
from sim import observe, require, reset


class Diagnostics:
    """Task-specific evidence for offline analysis, never policy inputs."""

    def __init__(self, env):
        self.values = {}
        if NAME == "Handover":
            self.start = env.payload.get_pose().p.copy()
            self.goal = env.transport.objects["target_bin"].get_pose().p.copy()

    def update(self, env):
        v = self.values
        if NAME == "Handover":
            pos = env.payload.get_pose().p
            v["peak_can_rise_m"] = max(
                v.get("peak_can_rise_m", 0.0), float(pos[2] - self.start[2])
            )
            v["closest_can_to_goal_xy_m"] = min(
                v.get("closest_can_to_goal_xy_m", 1e6),
                float(np.linalg.norm(pos[:2] - self.goal[:2])),
            )
        elif NAME == "LiftTray":
            rise = float(
                env.pot.get_pose().p[2]
                - env.pot._body_half[2]
                - env.table_offset[2]
                - env.table_full_size[2]
            )
            v["max_bottom_clearance_m"] = max(
                rise, v.get("max_bottom_clearance_m", -1e6)
            )
        elif NAME == "CanSortDual":
            for color in ("red", "blue"):
                point = getattr(env, color + "_can").get_pose().p
                goal = getattr(env, color + "_box")
                v[color + "_in"] = bool(env._point_in_bin(point, goal))
                v[color + "_ever"] = v.get(color + "_ever", False) or v[color + "_in"]
        elif NAME == "LaptopCleanup":
            v["closed"] = bool(env.laptop.is_screen_closed(threshold=-0.5))
            v["on_keyboard"] = bool(
                env.laptop.point_on_keyboard_surface(
                    np.array(env.mouse.get_pose().p), z_tol=0.04
                )
            )
            for k in ("closed", "on_keyboard"):
                v[k + "_ever"] = v.get(k + "_ever", False) or v[k]


def run(channel, setup, seed, horizon, video, final=False):
    q0, v0 = (np.array(setup[k], np.float32) for k in ("qpos", "qvel"))
    env, cam = reset(seed, horizon, setup, q0, v0)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-vf",
        "scale=576:432:flags=bicubic",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(video),
    ]
    clipped = 0
    max_clip = 0.0
    actions = []
    states = []
    diagnostics = Diagnostics(env)
    monitor = None
    if final:
        from p3_metrics import Monitor

        monitor = Monitor(env, video.parent)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for t in range(horizon + (40 if final and NAME == "LiftTray" else 0)):
            q, rgb = observe(env, cam)
            writer.stdin.write(rgb.tobytes())
            channel.sendall(q.tobytes() + rgb.tobytes())
            a = np.frombuffer(channel.recv(38 * 4, socket.MSG_WAITALL), np.float32)
            require(a.shape == (38,) and np.isfinite(a).all(), "Invalid policy output")
            target = np.clip(a, env.action_space.low, env.action_space.high)
            if not monitor or monitor.stop is None:
                clipped += int(np.any(target != a))
                max_clip = max(max_clip, float(np.abs(target - a).max()))
            actions.append(a)
            states.append(q)
            _, _, term, trunc, info = env.step(target)
            if not monitor or monitor.stop is None:
                diagnostics.update(env)
            done = (
                monitor.record(env, target, a, term, trunc, info)
                if monitor
                else (term or trunc)
            )
            if done:
                writer.stdin.write(observe(env, cam)[1].tobytes())
                break
    require(writer.returncode == 0, "FFmpeg failed")
    fields, extra = monitor.finish() if monitor else ({}, {})
    np.savez_compressed(
        video.with_suffix(".npz"), qpos=states, raw_prediction=actions, **extra
    )
    return {
        "seed": seed,
        "success": bool(info["success"]),
        "steps": t + 1,
        "terminated": bool(term),
        "truncated": bool(trunc),
        "clipped_steps": clipped,
        "max_clip_rad": max_clip,
        **diagnostics.values,
        "video": video.name,
        "reason": "success" if info["success"] else "horizon",
        **fields,
    }


if __name__ == "__main__":
    fd, config, seed, horizon, video, *mode = sys.argv[1:]
    setup = json.loads(Path(config).read_text())
    if mode == ["demo"]:
        import h5py
        from common import RAW, RESERVED

        require(int(seed) in RESERVED[NAME][0], "Validation only")
        with h5py.File(RAW / f"{NAME}_seed{seed}_xhand.hdf5") as f:
            for key in ("qpos", "qvel"):
                setup[key] = np.concatenate(
                    [f[f"traj_0/obs/agent/{s}_{key}"][0] for s in ("left", "right")]
                )

    with socket.socket(fileno=int(fd)) as conn:
        result = run(
            conn,
            setup,
            int(seed),
            int(horizon),
            Path(video),
            mode == ["p3"],
        )
    Path(video).with_suffix(".json").write_text(json.dumps(result, indent=2))
