"""Build separate local archives. No network operations or Git staging."""

from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import matplotlib.pyplot as plt
from p3 import BASE, ROOT, check, read, sha, verify
from p3_report import GRAY, INK, TASKS
from p3_results import csv_file

OUT = ROOT / "outputs/xhand-release"
DOCS = ROOT / "docs"


def archive(filename, files):
    dest = OUT / filename
    with ZipFile(dest, "w", allowZip64=True) as z:
        for name, path in sorted(files.items()):
            check(path.is_file(), str(path))
            check(path.suffix not in (".pt", ".hdf5", ".parquet", ".pyc"), str(path))
            mode = (
                ZIP_STORED
                if path.suffix in (".safetensors", ".mp4", ".npz", ".png")
                else ZIP_DEFLATED
            )
            z.write(path, name, compress_type=mode)
    with ZipFile(dest) as z:
        check(z.testzip() is None, "Failed zip CRC")
    return {
        "archive": filename,
        "files": len(files),
        "bytes": dest.stat().st_size,
        "sha256": sha(dest),
    }


def examples(rows):
    chosen = []
    for task in TASKS:
        trials = [
            r
            for r in rows
            if r["task"] == task
            and r["variant"] == "final"
            and r["suite"] == "B"
            and "video_path" in r
        ]
        for success in (True, False):
            eligible = [r for r in trials if r["success"] == success]
            if eligible:
                chosen.append(min(eligible, key=lambda r: r["seed"]))
    lines = [
        "# Unseen scene video examples",
        "",
        "Lowest seed per task and native outcome in suite B. LiftTray includes 40 extra ticks. Full trial records and all videos are in the evidence archive.",
        "",
    ]
    for r in chosen:
        lines.append(
            f"- [{r['task']} · seed {r['seed']} · {r['diagnosis']}]({r['video_path']})"
        )
    (BASE / "examples.md").write_text("\n".join(lines) + "\n")
    return chosen


def frame_grid(chosen):
    fig, axes = plt.subplots(4, 4, figsize=(11.5, 9), squeeze=False)
    fig.subplots_adjust(
        left=0.14, right=0.99, top=0.86, bottom=0.035, hspace=0.08, wspace=0.035
    )
    fig.text(
        0.022,
        0.965,
        "XHAND    /    Closed-loop execution",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.022,
        0.925,
        "First successful unseen seed per task. The last frame is the first native success, before any holding extension.",
        color=GRAY,
        fontsize=10,
    )
    for ax, label in zip(
        axes[0], ("Reset", "One third", "Two thirds", "First success"), strict=True
    ):
        ax.set_title(label, fontsize=11, weight="bold", color=INK)
    for t, axs in zip(TASKS, axes, strict=True):
        r = next((x for x in chosen if x["task"] == t and x["success"]), None)
        for ax in axs:
            ax.axis("off")
        if r is None:
            continue
        cap = cv2.VideoCapture(str(BASE / r["video_path"]))
        for j, ax in enumerate(axs):
            step = round(j * r["steps"] / 3)
            cap.set(cv2.CAP_PROP_POS_FRAMES, step)
            ok, img = cap.read()
            check(ok, r["video_path"])
            ax.imshow(img[:, :, ::-1])
            if not j:
                ax.text(
                    -0.055,
                    0.53,
                    t,
                    ha="right",
                    va="center",
                    fontsize=10,
                    color=INK,
                    weight="bold",
                    transform=ax.transAxes,
                )
                ax.text(
                    -0.055,
                    0.40,
                    f"Seed {r['seed']}",
                    ha="right",
                    fontsize=9,
                    color=GRAY,
                    transform=ax.transAxes,
                )
            ax.text(
                0.96,
                0.05,
                f"{step / 20:.2f} s",
                ha="right",
                fontsize=8,
                color="white",
                transform=ax.transAxes,
                bbox={"facecolor": INK, "alpha": 0.82, "edgecolor": "none", "pad": 2},
            )
        cap.release()
    fig.savefig(BASE / "examples.png", dpi=175, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def relative(paths):
    return {str(p.relative_to(ROOT)): p for p in paths if p.is_file()}


def main():
    plan = verify()
    rows = read(BASE / "episodes.json")
    check(len(rows) == 150, "Incomplete result matrix")
    OUT.mkdir(exist_ok=True)
    chosen = examples(rows)
    frame_grid(chosen)
    f = ROOT / "scripts/xhand"
    code = [
        *f.glob("*.py"),
        f / "pipeline.sh",
        f / "requirements-act.txt",
        ROOT / "scripts/validation/xhand_p0.py",
    ]
    docs = [*DOCS.glob("xhand-*.md"), ROOT / "PROGRESS.md", ROOT / "LICENSE"]
    frozen = [
        BASE / n
        for n in (
            "protocol.md",
            "protocol.sha256",
            "protocol.json",
            "requirements-sim.txt",
            "input_hashes.json",
            "lineage.csv",
            "supervision.json",
        )
    ]
    weights = list((BASE / "models").rglob("*"))
    traces = list((BASE / "training").glob("*"))
    deploy = relative(code + docs + frozen + weights + traces)
    inventory = []
    for key, m in plan["models"].items():
        for file, digest in m["files"].items():
            path = BASE / "models" / key / file
            inventory.append(
                {
                    "policy": key,
                    "file": str(path.relative_to(ROOT)),
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                }
            )
    csv_file(OUT / "models.csv", inventory)
    evidence = relative([*BASE.rglob("*")])
    for k in deploy:
        evidence.pop(k, None)
    # Include all training logs and tables needed to read the charts independently.
    evidence.update(relative(traces + frozen))
    paper = {
        p.name: p
        for p in BASE.iterdir()
        if p.suffix in (".svg", ".png", ".csv", ".json")
        and p.name != "input_hashes.json"
    }
    paper.update({r["video_path"]: BASE / r["video_path"] for r in chosen})
    for path in (BASE / "examples.md", BASE / "protocol.md", DOCS / "xhand-paper.md"):
        paper[path.name] = path
    index = [
        archive("xhand-models.zip", deploy),
        archive("xhand-evaluation.zip", evidence),
        archive("xhand-paper.zip", paper),
    ]
    csv_file(OUT / "archives.csv", index)
    (OUT / "SHA256SUMS").write_text(
        "".join(f"{r['sha256']}  {r['archive']}\n" for r in index)
    )
    manifest = []
    for name, files in zip(index, (deploy, evidence, paper), strict=True):
        for arc, p in sorted(files.items()):
            manifest.append(
                {
                    "archive": name["archive"],
                    "path": arc,
                    "bytes": p.stat().st_size,
                    "sha256": sha(p),
                }
            )
    csv_file(OUT / "files.csv", manifest)
    print(index)


if __name__ == "__main__":
    main()
