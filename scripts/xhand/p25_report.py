"""Validate and index development-only P2.5 models, trials and reproduction commands."""

import csv
import hashlib
import json
import shlex
from pathlib import Path

import cv2
import numpy as np
from common import HORIZONS, RESERVED, ROOT
from matplotlib import pyplot as plt

BASE = ROOT / "outputs/p25"
TASKS = ("CanSortDual", "LaptopCleanup")


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(name, rows):
    with (BASE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def training(task, ax, commands):
    records = []
    for path in sorted(
        (BASE / task).glob("*/options_*.json"), key=lambda x: x.stat().st_mtime
    ):
        args = read(path)
        folder = path.parent
        n = args["steps"]
        ckpt = folder / f"step_{n}"
        run = read(ckpt / "run.json")
        data = np.genfromtxt(folder / f"loss_{n}.csv", delimiter=",", names=True)
        np.testing.assert_array_equal(data["step"], np.arange(1, n + 1))
        assert np.isfinite(data["loss"]).all()
        cfg = read(ckpt / "config.json")
        width = read(ckpt / "setup.json")["size"][0]
        options = []
        for k, v in args.items():
            if v is None or v is False:
                continue
            options.append("--" + k.replace("_", "-"))
            if v is not True:
                options.append(str(v))
        commands.append(
            f"XHAND_WIDTH={width} XHAND_TASK={task} .venv-act/bin/python scripts/xhand/train.py "
            + shlex.join(options)
        )
        records.append(
            {
                "task": task,
                "run": folder.name,
                "steps": n,
                "seconds": run["seconds"],
                "peak_MiB": run["peak_MiB"],
                "batch": run["batch"],
                "width": width,
                "chunk": cfg["chunk_size"],
                "lr": cfg["optimizer_lr"],
                "loss100": data["loss"][-100:].mean(),
                "seed": 42,
                "settings": str(path.relative_to(ROOT)),
                "sha256": digest(ckpt / "model.safetensors"),
            }
        )
        ax.semilogy(
            data["step"][99:],
            np.convolve(data["loss"], np.ones(100) / 100, mode="valid"),
            label=folder.name,
        )
    ax.set_title(task)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    ax.set_xlabel("Optimizer update")
    return records


def experiments(task):
    b = ROOT / "outputs/p2" / task
    if task == "CanSortDual":
        b = b / "lr3e5"
    yield "p2", b / "val_10000_50", b / "step_10000"
    for meta in sorted((BASE / task).rglob("summary.json")):
        m = read(meta)
        folder = meta.parent
        label = folder.parent.name if folder.name == "fixed" else folder.name
        yield label, folder, ROOT / m.get("model_dir", folder.parent / m["checkpoint"])


def validate(task, label, path, model, commands):
    meta = read(path / "summary.json")
    rows = meta["results"]
    single = label.startswith("single")
    seeds = [r["seed"] for r in rows]
    assert sorted(seeds) == ([0] if single else sorted(RESERVED[task][0]))
    assert meta["horizon"] == HORIZONS[task] and meta["successes"] == sum(
        r["success"] for r in rows
    )
    width = read(model / "setup.json")["size"][0]
    init = meta.get("initial", "fixed")
    if label != "p2":
        cmd = f"XHAND_WIDTH={width} XHAND_TASK={task} .venv-act/bin/python scripts/xhand/evaluate.py {model.relative_to(ROOT)} --initial {init} --workers 4 --out {path.relative_to(ROOT)} --execute {meta['execute']}"
        commands.append(cmd + (" --seeds 0" if single else ""))
    commands.append(
        f"XHAND_TASK={task} .venv-crosseef/bin/python scripts/xhand/stages.py {label} {path.relative_to(ROOT)}"
    )
    stages = read(BASE / task / "analysis" / label / "metrics.json")
    assert [r["seed"] for r in stages] == seeds
    for row, s in zip(rows, stages, strict=True):
        assert row["success"] == s["success"] and row["clipped_steps"] == s["clip"]
        video = path / row["video"]
        cap = cv2.VideoCapture(str(video))
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == row["steps"] + 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, row["steps"])
        ok, frame = cap.read()
        cap.release()
        assert ok and np.ptp(frame)
    keys = ("red", "blue") if task == "CanSortDual" else ("closed", "keyboard")
    objects = ("red_can", "blue_can") if task == "CanSortDual" else ("mouse",)
    result = {
        "task": task,
        "name": label,
        "cohort": "train" if single else ("repeat" if label == "repeat" else init),
        "episodes": len(rows),
        "success": meta["successes"],
        "execute": meta["execute"],
        "clip": sum(r["clip"] for r in stages),
        "frames": sum(r["steps"] for r in stages),
        "max_clip": max(r["max_clip"] for r in stages),
        "model": str(model.relative_to(ROOT)),
        "sha256": digest(model / "model.safetensors"),
        "videos": str(path.relative_to(ROOT)),
    }
    result["mouse_lift"] = (
        sum(r["mouse"]["lift"] is not None for r in stages)
        if task == "LaptopCleanup"
        else ""
    )
    result["success_steps"] = " ".join(str(r["steps"]) for r in stages if r["success"])
    for key in ("red", "blue", "closed", "keyboard"):
        result[key] = sum(r[key]["final"] for r in stages) if key in keys else ""
    for key in ("red_can", "blue_can", "mouse"):
        for event in ("first_contact", "grasp"):
            result[key + "_" + event] = (
                sum(r[key][event] is not None for r in stages) if key in objects else ""
            )
    if label in ("p2", "single", "compact", "aligned", "long", "anchor16"):
        commands.append(
            f"XHAND_TASK={task} .venv-act/bin/python scripts/xhand/chunk_errors.py {model.relative_to(ROOT)} {path.relative_to(ROOT)} {label}"
        )
    return result


def main():
    commands = [
        "#!/usr/bin/env bash",
        "set -eu",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1",
        "unset XHAND_WIDTH DISPLAY WAYLAND_DISPLAY CROSS_EEF_SIM_NO_RENDER",
    ]
    commands.extend(
        [
            "XHAND_WIDTH=320 XHAND_TASK=LaptopCleanup .venv-crosseef/bin/python scripts/xhand/sim.py --workers 3",
            "XHAND_WIDTH=320 XHAND_TASK=LaptopCleanup .venv-act/bin/python scripts/xhand/convert.py --splits train --clean",
        ]
    )
    train = []
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for task, ax in zip(TASKS, axes, strict=True):
        train.extend(training(task, ax, commands))
        commands.append(
            f"XHAND_TASK={task} .venv-crosseef/bin/python scripts/xhand/stages.py demos"
        )
        for label, folder, model in experiments(task):
            results.append(validate(task, label, folder, model, commands))
    fig.suptitle("ACT training loss • rolling mean of 100 updates")
    fig.tight_layout()
    fig.savefig(BASE / "loss.png", dpi=150)
    table("training.csv", train)
    table("results.csv", results)
    selected = []
    for task in TASKS:
        eligible = [r for r in results if r["task"] == task and r["cohort"] == "fixed"]
        selected.append(max(eligible, key=lambda r: (r["success"], -r["max_clip"])))
    (BASE / "selected.json").write_text(json.dumps(selected, indent=2))
    commands.append(".venv-act/bin/python scripts/xhand/p25_report.py")
    (BASE / "reproduce.sh").write_text("\n".join(commands) + "\n")
    hashes = {
        str(f.relative_to(ROOT)): digest(f)
        for f in BASE.glob("*/*/step_*/model.safetensors")
    }
    (BASE / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(
        len(results),
        sum(r["episodes"] for r in results),
        sum(r["seconds"] for r in train),
    )


if __name__ == "__main__":
    main()
