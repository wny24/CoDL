"""Collect validated candidates, video evidence, local model paths and training curves."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from common import HORIZONS, RESERVED, ROOT, TASKS_TEXT
from matplotlib import pyplot as plt
from report import mib

BASE = ROOT / "outputs/p2"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def table(name: str, rows: list[dict]) -> None:
    with (BASE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def candidates(task: str, root: Path, episodes: list[dict]) -> list[dict]:
    dirs = (
        [root / "step_10000/validation", root / "execute50"]
        if task == "Handover"
        else sorted(root.glob("val_*_*"))
    )
    if not dirs:
        raise FileNotFoundError(root)
    result = []
    for folder in dirs:
        summary = read(folder / "summary.json")
        rows = summary["results"]
        model_dir = root / summary["checkpoint"]
        meta = {
            "task": task,
            "model_dir": str(model_dir.relative_to(ROOT)),
            "main_lr": read(model_dir / "config.json")["optimizer_lr"],
            "results_dir": str(folder.relative_to(ROOT)),
        }
        seeds = [r["seed"] for r in rows]
        if (
            sorted(seeds) != sorted(RESERVED[task][0])
            or summary["horizon"] != HORIZONS[task]
        ):
            raise ValueError(folder)
        if (
            sum(r["success"] for r in rows) != summary["successes"]
            or len(rows) != summary["episodes"]
            or summary["rate"] != summary["successes"] / len(rows)
            or summary.get("task", "Handover") != task
        ):
            raise ValueError("Inconsistent denominator")
        for r in rows:
            episodes.append(
                {
                    **meta,
                    **{
                        k: r[k]
                        for k in (
                            "seed",
                            "success",
                            "steps",
                            "clipped_steps",
                            "max_clip_rad",
                            "video",
                        )
                    },
                }
            )
            path = folder / r["video"]
            cap = cv2.VideoCapture(str(path))
            if (
                cap.get(cv2.CAP_PROP_FPS) != 20
                or cap.get(cv2.CAP_PROP_FRAME_COUNT) != r["steps"] + 1
            ):
                raise ValueError(path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["steps"])
            ok, frame = cap.read()
            cap.release()
            if not ok or not np.ptp(frame):
                raise ValueError(path)
            with np.load(path.with_suffix(".npz")) as trace:
                for key in ("qpos", "raw_prediction"):
                    x = trace[key]
                    if x.shape != (r["steps"], 38) or not np.isfinite(x).all():
                        raise ValueError(path)
        result.append(
            {
                **meta,
                "checkpoint": summary["checkpoint"],
                "execute": summary["execute"],
                "ensemble": summary.get("ensemble"),
                "successes": summary["successes"],
                "episodes": len(rows),
                "success_steps": " ".join(
                    str(r["steps"]) for r in rows if r["success"]
                ),
                "clipped_steps": sum(r["clipped_steps"] for r in rows),
                "total_steps": sum(r["steps"] for r in rows),
                "max_clip_rad": max(r["max_clip_rad"] for r in rows),
                "rate": summary["rate"],
            }
        )
    return result


def training(task: str, root: Path, ax) -> dict:
    stages = (500, 10000) if task == "Handover" else (10000,)
    runs = [read(root / f"step_{n}/run.json") for n in stages]
    seconds = sum(r["seconds"] for r in runs)
    x = np.concatenate(
        [
            np.genfromtxt(root / f"loss_{n}.csv", delimiter=",", names=True)
            for n in stages
        ]
    )
    np.testing.assert_array_equal(x["step"], np.arange(1, 10001))
    if not all(np.isfinite(x[k]).all() for k in ("loss", "l1", "kl", "lr")):
        raise ValueError(task)
    if root.name == "lr3e5":
        ax.semilogy(
            x["step"][99:],
            np.convolve(x["loss"], np.ones(100) / 100, mode="valid"),
            color="#19876b",
            lw=1.4,
            ls="--",
            label="3e-5 total (100-step mean)",
        )
        ax.legend(frameon=False, fontsize=8, handles=ax.lines[-1:])
    else:
        plot_baseline(task, ax, x)
    return {
        "task": task,
        "training_dir": str(root.relative_to(ROOT)),
        "main_lr": read(root / "step_10000/config.json")["optimizer_lr"],
        "seconds": round(seconds, 2),
        "steps_per_s": round(10000 / seconds, 2),
        "peak_MiB": round(max(r["peak_MiB"] for r in runs), 2),
        "last100_loss": round(float(x["loss"][-100:].mean()), 6),
        "last100_l1": round(float(x["l1"][-100:].mean()), 6),
        "dataset_MiB": mib(ROOT / "datasets" / ("act-" + task.lower())),
    }


def plot_baseline(task, ax, x):
    ax.semilogy(
        x["step"], x["loss"], color="#c4d5df", lw=0.45, alpha=0.6, label="Per step"
    )
    for k, label, color in [
        ("loss", "Total loss", "#164a76"),
        ("l1", "Action L1", "#b54921"),
    ]:
        ax.semilogy(
            x["step"][99:],
            np.convolve(x[k], np.ones(100) / 100, mode="valid"),
            lw=1.7,
            label=label + " (100-step mean)",
            color=color,
        )
    ax.set_title(task, loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def index(selected: list[dict], episodes: list[dict]) -> None:
    lines = [
        "# XHAND ACT validation",
        "",
        "Four independent policies on development seeds. No test rollouts.",
        "Zero-success rows retain a reference checkpoint for diagnosis.",
        "",
        (
            "[Reproduction](../../docs/xhand-p2.md) · [Training](training.csv) · "
            "[All candidates](candidates.csv) · [All episodes](episodes.csv) · "
            "[Selected hashes](selected.json)"
        ),
        "",
        "| Task | Success | Actions per query | Files |",
        "|---|---:|---:|---|",
    ]
    videos = []
    for run in selected:
        model = "../../" + run["model_dir"]
        folder = "../../" + run["results_dir"]
        task = run["task"]
        lines.append(
            f"| {task} | {run['successes']}/{run['episodes']} | {run['execute']} | "
            f"[Weights]({model}/model.safetensors) · [Config]({model}/config.json) · "
            f"[Normalization]({model}/stats.json) · [Start]({model}/setup.json) · "
            f"[Validation]({folder}/summary.json) |"
        )
        videos.extend(["", f"## {task}", ""])
        for row in episodes:
            if row["results_dir"] == run["results_dir"]:
                outcome = "Success" if row["success"] else "Timeout"
                videos.append(
                    f"- [Seed {row['seed']}]({folder}/{row['video']}) "
                    f"— {outcome} at step {row['steps']}, "
                    f"{row['clipped_steps']} clipped frames"
                )
    lines.extend(["", "![Training curves](loss.png)", *videos])
    (BASE / "index.md").write_text("\n".join(lines) + "\n")


def main():
    all_runs = []
    selected = []
    episodes = []
    timings = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for task, ax in zip(TASKS_TEXT, axes.flat, strict=True):
        root = ROOT / "outputs/p1" if task == "Handover" else BASE / task
        runs = []
        roots = [root]
        if (
            task == "CanSortDual"
            and (root / "lr3e5/val_10000_50/summary.json").exists()
        ):
            roots.append(root / "lr3e5")
        for folder in roots:
            runs.extend(candidates(task, folder, episodes))
            timings[folder] = training(task, folder, ax)
        all_runs.extend(runs)
        # Prefer the default query schedule and later checkpoints on ties.
        best = max(
            runs,
            key=lambda r: (
                r["successes"],
                r["execute"],
                int(r["checkpoint"].split("_")[-1]),
            ),
        )
        path = ROOT / best["model_dir"]
        weights = path / "model.safetensors"
        selected.append(
            {
                **best,
                **timings[path.parent],
                "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            }
        )
    fig.suptitle("XHAND    /    ACT training", weight="bold", fontsize=16)
    fig.supxlabel("Optimizer updates")
    fig.supylabel("Training loss (log scale)")
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(BASE / "loss.png", dpi=150)
    index(selected, episodes)
    table("episodes.csv", episodes)
    table("training.csv", list(timings.values()))
    table("candidates.csv", all_runs)
    table("selected.csv", selected)
    (BASE / "selected.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
