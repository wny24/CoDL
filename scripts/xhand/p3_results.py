"""Audit frozen assignments and summarize native XHAND test outcomes."""

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from p3 import BASE, check, read, save, verify

STAGES = {
    "Handover": (
        "payload_contact",
        "left_contact",
        "right_contact",
        "both_contact",
        "payload_lift",
        "approach",
    ),
    "CanSortDual": (
        "red_can_contact",
        "red_can_lift",
        "red_ever",
        "red_in",
        "blue_can_contact",
        "blue_can_lift",
        "blue_ever",
        "blue_in",
    ),
    "LaptopCleanup": (
        "closed",
        "mouse_contact",
        "push",
        "short_push",
        "sweep",
        "mouse_lift",
        "pinch",
        "stable_pinch",
        "on_keyboard",
    ),
    "LiftTray": ("pot_contact", "clear_2cm", "hold_2s"),
}


def csv_file(path: Path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in row.items()
                }
            )


def wilson(k, n):
    if not n:
        return None, None
    z = 1.95996398454
    p = k / n
    a = p + z * z / (2 * n)
    d = 1 + z * z / n
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0, (a - h) / d), min(1, (a + h) / d)


def reason(r):
    if r["reason"] != "timeout":
        return r["reason"]
    if r["task"] == "Handover":
        if not r["payload_lift"]:
            return "No sustained lift"
        return (
            "Lifted, outside target at timeout"
            if r["approach"]
            else "Lifted, no close approach"
        )
    if r["task"] == "LiftTray":
        return "Above 2 cm only" if r["clear_2cm"] else "No clearance above 2 cm"
    if r["task"] == "CanSortDual":
        if not r["red_in"]:
            return "Red not retained" if r["red_ever"] else "Red not placed"
        if not r["blue_can_contact"]:
            return "No blue contact"
        if not r["blue_can_lift"]:
            return "No sustained blue lift"
        return "Blue not retained" if r["blue_ever"] else "Blue lifted, not placed"
    if not r["closed"]:
        return "Screen open"
    if not r["mouse_contact"]:
        return "No mouse contact"
    if r["on_keyboard_ever"]:
        return "Mouse not retained"
    return "Sweep missed keyboard" if r["sweep"] else "Mouse not placed"


def audit(row, spec, horizon, base=BASE):
    folder = base / row["folder"]
    video = folder / row["video"]
    n = row["steps"]
    extra = 40 if row["task"] == "LiftTray" and row["success"] else 0
    check(0 < n <= horizon and row["recorded_steps"] == n + extra, str(video))
    check(
        row["success"] == row["terminated"]
        and row["truncated"] == (n == horizon)
        and (row["success"] or row["truncated"]),
        str(video),
    )
    check(
        0
        <= row["clipped_steps"]
        <= row["clipped_joint_values"]
        <= 38 * row["clipped_steps"]
        <= 38 * n,
        "Invalid clipping counts",
    )
    cap = cv2.VideoCapture(str(video))
    check(
        cap.get(cv2.CAP_PROP_FPS) == 20
        and cap.get(cv2.CAP_PROP_FRAME_COUNT) == n + extra + 1,
        str(video),
    )
    cap.set(cv2.CAP_PROP_POS_FRAMES, n + extra)
    ok, frame = cap.read()
    cap.release()
    check(ok and np.ptp(frame), str(video))
    with np.load(video.with_suffix(".npz")) as tr:
        for k in ("qpos", "raw_prediction"):
            check(
                tr[k].shape == (n + extra, 38) and np.isfinite(tr[k]).all(), str(video)
            )
        np.testing.assert_array_equal(
            tr["qpos"][0], np.array(spec["setup"]["qpos"], np.float32)
        )
        check(
            np.isfinite(tr["positions"]).all() and len(tr["contacts"]) == n + extra,
            str(video),
        )
        if extra:
            check(
                row["hold_2s"] == bool((tr["clearance"][n:] > 0.05).all()),
                "Invalid hold",
            )
    if row["task"] == "LaptopCleanup":
        check(
            row["success"] == (row["closed"] and row["on_keyboard"]),
            "Laptop subconditions",
        )
        row["short_push"] = row["push"] and not row["sweep"]
    if row["task"] == "CanSortDual":
        check(row["success"] == (row["red_in"] and row["blue_in"]), "Bin subconditions")
    row.update(
        video_path=str(video.relative_to(base)),
        sim_s=n / 20,
        clip_rate=row["clipped_steps"] / n,
        joint_clip_rate=row["clipped_joint_values"] / (38 * n),
    )


def collect(plan, base=BASE, expected=150):
    rows = []
    for key, m in plan["models"].items():
        task, variant = key.split("/")
        settings = plan["tasks"][task]
        for suite in m["suites"]:
            for i, record in enumerate(settings[suite]):
                seed = record["seed"] if suite == "A" else record
                path = base / "runs" / key / suite / str(seed) / "result.json"
                r = read(path)
                check(
                    (task, variant, suite, seed)
                    == tuple(r[k] for k in ("task", "variant", "suite", "seed")),
                    str(path),
                )
                check(
                    r["reason"] in ("error", "invalid", "success", "timeout"),
                    "Unexpected end",
                )
                fields = {
                    "task": task,
                    "variant": variant,
                    "suite": suite,
                    "seed": seed,
                    "episode": i,
                    "initialization": "training seed 0",
                    "model_sha256": m["files"]["model.safetensors"],
                    "width": m["setup"]["size"][0],
                    "horizon": settings["horizon"],
                    "chunk": 50,
                    "execute": m["execute"],
                }
                if suite == "A":
                    fields.update(
                        {
                            k: record[k]
                            for k in (
                                "trajectory",
                                "source",
                                "original",
                                "same_duration",
                            )
                        }
                    )
                if r["reason"] in ("success", "timeout"):
                    audit(r, m, settings["horizon"], base)
                fields.update(r, diagnosis=reason(r))
                rows.append(fields)
    check(
        len(rows) == len(list((base / "runs").rglob("result.json"))) == expected,
        "Missing or duplicate assignments",
    )
    return rows


def summarize(group):
    completed = [r for r in group if r["reason"] in ("success", "timeout")]
    successes = [r for r in completed if r["success"]]
    n = len(group)
    k = len(successes)
    c = len(completed)
    task = group[0]["task"]
    low, high = wilson(k, n)
    s = {field: group[0][field] for field in ("task", "variant", "suite")}
    timeouts = sum(r["reason"] == "timeout" for r in group)
    s.update(
        assigned=n,
        completed=c,
        successes=k,
        rate=k / n,
        ci_low=low,
        ci_high=high,
        completed_rate=k / c if c else None,
        timeouts=timeouts,
        timeout_rate=timeouts / n,
        invalid=sum(r["reason"] == "invalid" for r in group),
        errors=sum(r["reason"] == "error" for r in group),
        retries=sum(r["attempt"] - 1 for r in group),
    )
    for field in ("steps", "sim_s", "native_seconds", "seconds"):
        vals = [r[field] for r in successes]
        s["mean_success_" + field] = statistics.mean(vals) if vals else None
    steps = sum(r["steps"] for r in completed)
    clips = sum(r["clipped_steps"] for r in completed)
    s.update(
        steps=steps,
        clips=clips,
        clip_rate=clips / steps if steps else None,
        joint_clip_rate=sum(r["clipped_joint_values"] for r in completed) / (38 * steps)
        if steps
        else None,
        max_clip_rad=max((r["max_clip_rad"] for r in completed), default=None),
        unique_resets=len({r["scene_sha256"] for r in completed}),
        failures=dict(Counter(r["diagnosis"] for r in group if not r["success"])),
        stages={
            field: sum(bool(r.get(field)) for r in completed) for field in STAGES[task]
        },
    )
    if task == "LiftTray":
        stable = s["stages"]["hold_2s"]
        s.update(hold_given_success=stable / k if k else None, hold_assigned=stable / n)
    return s


def compare(rows):
    pairs = []
    for task in ("CanSortDual", "LaptopCleanup"):
        masks = {
            variant: {
                r["seed"]: r
                for r in rows
                if (r["task"], r["variant"], r["suite"]) == (task, variant, "B")
            }
            for variant in ("p2", "low", "final")
        }
        for ref in ("p2", "low"):
            if not masks[ref]:
                continue
            check(masks[ref].keys() == masks["final"].keys(), "Unpaired assignments")
            for seed, b in masks[ref].items():
                a = masks["final"][seed]
                same = "scene_sha256" in b and b["scene_sha256"] == a.get(
                    "scene_sha256"
                )
                pairs.append(
                    {
                        "task": task,
                        "reference": ref,
                        "seed": seed,
                        "same_scene": same,
                        "reference_success": b["success"],
                        "final_success": a["success"],
                        "difference": int(a["success"]) - int(b["success"]),
                    }
                )
    out = []
    for task, ref in dict.fromkeys((x["task"], x["reference"]) for x in pairs):
        group = [x for x in pairs if (x["task"], x["reference"]) == (task, ref)]
        good = [x for x in group if x["same_scene"]]
        out.append(
            {
                "task": task,
                "reference": ref,
                "assigned": len(group),
                "matched": len(good),
                "wins": sum(x["difference"] == 1 for x in good),
                "losses": sum(x["difference"] == -1 for x in good),
                "ties": sum(x["difference"] == 0 for x in good),
                "delta_pp": 100 * statistics.mean(x["difference"] for x in group),
            }
        )
    return out, pairs


def main():
    plan = verify()
    rows = collect(plan)
    keys = ("task", "variant", "suite")
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    stats = [summarize(g) for g in groups.values()]
    paired, pairs = compare(rows)
    save(BASE / "episodes.json", rows)
    save(
        BASE / "results.json",
        {
            "summary": stats,
            "paired": paired,
            "protocol_sha256": (BASE / "protocol.sha256").read_text().split()[0],
        },
    )
    csv_file(BASE / "episodes.csv", rows)
    csv_file(BASE / "results.csv", stats)
    csv_file(BASE / "paired.csv", pairs)
    csv_file(
        BASE / "stages.csv",
        [
            {
                **{k: r[k] for k in keys},
                "stage": key,
                "count": v,
                "assigned": r["assigned"],
            }
            for r in stats
            for key, v in r["stages"].items()
        ],
    )
    for r in stats:
        print(
            r["task"],
            r["variant"],
            r["suite"],
            r["successes"],
            r["assigned"],
            r["failures"],
        )
    print(paired)


if __name__ == "__main__":
    main()
