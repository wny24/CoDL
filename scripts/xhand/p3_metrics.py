"""Simulation-side P3 measurements. None of these fields enter inference."""

import hashlib
import json
import time

import numpy as np
from common import NAME

OBJECTS = {
    "LaptopCleanup": ["mouse"],
    "CanSortDual": ["red_can", "blue_can"],
    "Handover": ["payload"],
    "LiftTray": ["pot"],
}


def persistent(mask, n=3):
    return bool(
        len(mask) >= n
        and (np.convolve(mask.astype(int), np.ones(n), "valid") == n).any()
    )


class Monitor:
    def __init__(self, env, folder):
        self.names = OBJECTS[NAME]
        self.initial = self.positions(env)
        self.events = []
        self.pinches = []
        self.xyz = []
        self.clearance = []
        self.count = 0
        self.stop = None
        self.start = time.perf_counter()
        objects = env.get_privileged_info()["objects"]
        poses = {key: np.r_[p, q].tolist() for key, (p, q) in objects.items()}
        if (
            env._check_success()
            or not poses
            or not all(np.isfinite(v).all() for v in poses.values())
        ):
            (folder / "invalid.txt").write_text("Invalid scene at reset")
            raise ValueError("Invalid scene at reset")
        self.values = {
            "initial_poses": poses,
            "scene_sha256": hashlib.sha256(
                json.dumps(poses, sort_keys=True).encode()
            ).hexdigest(),
        }

    def positions(self, env):
        return np.stack([getattr(env, k).get_pose().p for k in self.names])

    def record(self, env, target, a, term, trunc, info):
        pos = self.positions(env)
        if not np.isfinite(pos).all() or term != bool(info["success"]):
            raise ValueError("Invalid simulation state")
        self.xyz.append(pos)
        pairs = [
            tuple(b.entity.name for b in c.bodies)
            for c in env.scene.get_contacts()
            if c.points
        ]
        contacts = []
        for k in self.names:
            links = [b for pair in pairs if k in pair for b in pair]
            contacts.append(
                [
                    any(b.startswith(side + "_hand") for b in links)
                    for side in ("left", "right")
                ]
            )
        self.events.append(contacts)
        if NAME == "LaptopCleanup":
            self.pinches.append(
                "table" not in links
                and any("thumb" in b for b in links)
                and any(
                    any(d in b for d in ("mid", "index", "ring", "pinky"))
                    for b in links
                )
            )
        if NAME == "LiftTray":
            self.clearance.append(
                float(
                    pos[0, 2]
                    - env.pot._body_half[2]
                    - env.table_offset[2]
                    - env.table_full_size[2]
                )
            )
        if self.stop is None:
            self.count += int(np.count_nonzero(target != a))
            if term or trunc:
                self.stop = len(self.xyz)
                self.values.update(
                    native_seconds=time.perf_counter() - self.start,
                    clipped_joint_values=self.count,
                    steps=self.stop,
                    success=bool(term),
                    terminated=bool(term),
                    truncated=bool(trunc),
                    reason="success" if term else "timeout",
                )
        return self.stop is not None and (
            NAME != "LiftTray"
            or not self.values["success"]
            or len(self.xyz) >= self.stop + 40
        )

    def finish(self):
        v = self.values
        v["recorded_steps"] = len(self.xyz)
        p = np.array(self.xyz)[: self.stop]
        c = np.array(self.events)[: self.stop]
        for j, k in enumerate(self.names):
            touch = c[:, j].any(axis=1)
            z = p[:, j, 2] - self.initial[j, 2]
            lift = touch & (z > 0.02)
            v[k + "_contact"] = bool(touch.any())
            v[k + "_lift"] = persistent(lift)
            if NAME == "Handover":
                l, r = c[:, j].T
                v.update(
                    left_contact=bool(l.any()),
                    right_contact=bool(r.any()),
                    both_contact=bool((l & r).any()),
                    approach=bool(
                        np.min(
                            np.linalg.norm(
                                p[:, j, :2]
                                - np.array(v["initial_poses"]["target_bin"][:2]),
                                axis=1,
                            )
                        )
                        < 0.10
                    ),
                )
            elif NAME == "LaptopCleanup":
                prev = np.vstack([self.initial[j], p[:-1, j]])
                delta = np.linalg.norm(p[:, j, :2] - prev[:, :2], axis=1)
                surface = touch & (z <= 0.02)
                distance = float(delta[surface].sum())
                v.update(
                    surface_m=distance,
                    push=distance >= 0.02,
                    sweep=distance >= 0.10,
                    pinch=persistent(lift & np.array(self.pinches)),
                    stable_pinch=persistent(lift & np.array(self.pinches), 10),
                )
            elif NAME == "LiftTray":
                v["clear_2cm"] = bool(max(self.clearance[: self.stop]) > 0.02)
                if v["success"]:
                    post = self.clearance[self.stop :]
                    v.update(
                        hold_2s=bool(min(post) > 0.05),
                        min_post_m=min(post),
                        post_above_steps=sum(x > 0.05 for x in post),
                    )
        return v, {
            "positions": self.xyz,
            "contacts": self.events,
            "pinch": self.pinches,
            "clearance": self.clearance,
        }
