"""Aggregate timing, train loss and validation outcomes without accessing test data."""

import json

import numpy as np
from common import DATA, OUT, manifest
from matplotlib import pyplot as plt


def mib(folder):
    return round(
        sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 2**20, 2
    )


def main():
    segments = []
    metrics = {}
    for n in (500, 10000):
        folder = OUT / f"step_{n}"
        run = json.loads((folder / "run.json").read_text())
        x = np.genfromtxt(OUT / f"loss_{n}.csv", delimiter=",", names=True)
        if not np.isfinite(x["loss"]).all() or len(x) != n - run["start"]:
            raise ValueError("Invalid training log")
        segments.append(x)
        run["last_100_loss"] = float(x["loss"][-100:].mean())
        run["last_100_l1"] = float(x["l1"][-100:].mean())
        run["steps_per_second"] = (n - run["start"]) / run["seconds"]
        run["weights_MiB"] = (folder / "model.safetensors").stat().st_size / 2**20
        metrics[str(n)] = run
    x = np.concatenate(segments)
    metrics["training_seconds"] = sum(r["seconds"] for r in metrics.values())
    metrics["dataset_MiB"] = mib(DATA)
    metrics["frames"] = {
        s: sum(r["frames"] for r in manifest() if r["split"] == s)
        for s in ("train", "val", "test")
    }
    metrics["validation"] = json.loads(
        (OUT / "step_10000/validation/summary.json").read_text()
    )
    comparison = OUT / "execute50/summary.json"
    if comparison.exists():
        metrics["validation_execute50"] = json.loads(comparison.read_text())
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    ax.semilogy(x["step"], x["loss"], color="#d9e5f1", lw=0.6, label="Per step")
    for k, label, color in [
        ("loss", "Total loss", "#134f84"),
        ("l1", "Action L1", "#b64b23"),
    ]:
        ax.semilogy(
            x["step"][99:],
            np.convolve(x[k], np.ones(100) / 100, mode="valid"),
            lw=1.8,
            label=label + " (100-step mean)",
            color=color,
        )
    ax.axvline(500, ls="--", lw=1, c="#607283")
    ax.set(xlabel="Optimizer step", ylabel="Training loss (log scale)", xlim=(0, 10000))
    ax.set_title("Handover   /   LeRobot ACT", loc="left", weight="bold", pad=14)
    ax.legend(frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "loss.png", dpi=150)


if __name__ == "__main__":
    main()
