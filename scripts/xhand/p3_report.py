"""Regenerate figures, final tables and the video index from audited P3 rows."""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from p3 import BASE, ROOT, check, read, verify
from p3_results import csv_file

TASKS = ("Handover", "CanSortDual", "LaptopCleanup", "LiftTray")
DEV = {
    "Handover": (4, 5),
    "CanSortDual": (4, 4),
    "LaptopCleanup": (3, 3),
    "LiftTray": (3, 3),
}
INK = "#172F46"
BLUE = "#23649F"
TEAL = "#007C6B"
RUST = "#BE582B"
GRAY = "#697688"
TRAIN = BASE / "training"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#BBCAD4",
        "font.size": 10,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def figure(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(
            BASE / f"{name}.{ext}", dpi=190, bbox_inches="tight", pad_inches=0.16
        )
    plt.close(fig)


def header(fig, title, sub):
    fig.text(0.02, 0.96, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.02, 0.885, sub, color=GRAY, va="top", fontsize=10)


def show_point(ax, y, p, low, high, text, color):
    ax.plot([low, high], [y, y], lw=2, color=color)
    ax.plot([low, high], [y, y], "|", ms=7, color=color)
    ax.scatter(p, y, s=69, facecolor=color, edgecolor="white", linewidth=1, zorder=4)
    ax.text(1.07, y, text, va="center", fontsize=10, color=color, fontweight="bold")


def outcomes(lookup):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.25))
    fig.subplots_adjust(top=0.70, left=0.16, right=0.93, wspace=0.30, bottom=0.16)
    header(
        fig,
        "XHAND    /    Frozen ACT policies",
        "Native first success by task. Whiskers show 95% Wilson intervals. The suites are reported separately.",
    )
    for ax, suite, title, color in zip(
        axes,
        ("A", "B"),
        ("A    Reserved demonstrations", "B    Unseen simulator seeds"),
        (BLUE, TEAL),
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
        for j, t in enumerate(TASKS):
            r = lookup[t, "final", suite]
            show_point(
                ax,
                3 - j,
                r["rate"],
                r["ci_low"],
                r["ci_high"],
                f"{r['successes']}/{r['assigned']}",
                color,
            )
        ax.set_yticks(
            range(4), TASKS[::-1] if suite == "A" else [""] * 4, fontweight="bold"
        )
        ax.set(xlim=(-0.03, 1.26), ylim=(-0.55, 3.55), xticks=np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.24)
        ax.tick_params(length=0, pad=7)
        ax.spines["left"].set_visible(False)
    fig.text(
        0.02,
        0.015,
        "LiftTray uses first clearance above 5 cm. Continued holding is evaluated separately.",
        color=GRAY,
        fontsize=9,
    )
    figure(fig, "success")


def contrast(lookup):
    fig, ax = plt.subplots(figsize=(10, 5.25))
    fig.subplots_adjust(left=0.3, right=0.91, top=0.76, bottom=0.17)
    header(
        fig,
        "XHAND    /    Paired policy comparison",
        "Same 20 new scenes per task. Whiskers show 95% Wilson intervals for each policy.",
    )
    labels = []
    for i, (t, v, label, color) in enumerate(
        [
            ("CanSortDual", "p2", "CanSortDual    P2", GRAY),
            ("CanSortDual", "low", "P2 low learning rate", RUST),
            ("CanSortDual", "final", "P2.5    anchor16", TEAL),
            ("LaptopCleanup", "p2", "LaptopCleanup    P2", GRAY),
            ("LaptopCleanup", "final", "P2.5    wide", TEAL),
        ]
    ):
        r = lookup[t, v, "B"]
        labels.append(label)
        show_point(
            ax,
            4 - i,
            r["rate"],
            r["ci_low"],
            r["ci_high"],
            f"{r['successes']}/20",
            color,
        )
    ax.axhline(1.5, lw=1, color="#D7DFE5")
    ax.set_yticks(range(5), labels[::-1])
    ax.set(xlim=(-0.03, 1.25), ylim=(-0.55, 4.55), xticks=np.linspace(0, 1, 6))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.24)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, pad=10)
    fig.text(
        0.02,
        0.015,
        "Each point describes a complete policy configuration. Intervals are not intervals on the paired differences.",
        color=GRAY,
        fontsize=9,
    )
    figure(fig, "comparison")


def training():
    TRAIN.mkdir(exist_ok=True)
    paths = {
        "Handover": [("p1", 500), ("p1", 10000)],
        "CanSortDual": [
            ("p2/CanSortDual/lr3e5", 10000),
            ("p25/CanSortDual/aligned", 2500),
            ("p25/CanSortDual/anchor16", 1200),
        ],
        "LaptopCleanup": [
            ("p2/LaptopCleanup", 10000),
            ("p25/LaptopCleanup/wide", 2000),
        ],
        "LiftTray": [("p2/LiftTray", 10000)],
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.subplots_adjust(
        hspace=0.53, wspace=0.19, top=0.78, bottom=0.16, left=0.09, right=0.98
    )
    header(
        fig,
        "ACT    /    Training histories of the frozen policies",
        "Total training loss, 100-update rolling mean within each segment. Some stages change the loss or sampling distribution.",
    )
    rows = []
    for ax, (task, seq) in zip(axes.flat, paths.items(), strict=True):
        offset = 0
        for i, (src, n) in enumerate(seq):
            path = ROOT / "outputs" / src
            tag = src.replace("/", "_") + f"_{n}"
            for f, dest in [
                (path / f"loss_{n}.csv", TRAIN / f"{tag}.csv"),
                (path / f"step_{n}/run.json", TRAIN / f"{tag}.json"),
            ]:
                if f.is_file() and not dest.exists():
                    shutil.copyfile(f, dest)
            x = np.genfromtxt(TRAIN / f"{tag}.csv", delimiter=",", names=True)
            meta = read(TRAIN / f"{tag}.json")
            check(len(x) == n - meta["start"] and np.isfinite(x["loss"]).all(), tag)
            avg = np.convolve(x["loss"], np.ones(100) / 100, "valid")
            if i:
                ax.axvline(offset, color=GRAY, lw=0.8, ls="--")
            ax.semilogy(
                offset + np.arange(100, len(x) + 1),
                avg,
                color=(BLUE, RUST, TEAL)[i],
                lw=1.7,
            )
            offset += len(x)
            rows.append(
                {
                    "task": task,
                    "segment": src,
                    "updates": len(x),
                    "seconds": meta["seconds"],
                    "peak_MiB": meta["peak_MiB"],
                    "mean_last100": avg[-1],
                    "loss_file": f"training/{tag}.csv",
                }
            )
        ax.set_title(
            f"{task}    /    {offset:,} updates", loc="left", fontsize=11, weight="bold"
        )
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        [Line2D([], [], color=c, lw=2) for c in [BLUE, RUST, TEAL]],
        ["First segment", "Second segment", "Third segment"],
        ncol=3,
        loc="lower center",
        frameon=False,
    )
    figure(fig, "loss")
    csv_file(BASE / "training.csv", rows)
    return rows


def pct(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def num(v):
    return "—" if v is None else f"{v:.2f}"


def index(rows, destination=BASE):
    lines = [
        "# Video index",
        "",
        "Each link opens a complete 20 Hz episode with the terminal frame. LiftTray includes two seconds after success.",
        "",
    ]
    for task in TASKS:
        lines.extend(
            [
                f"## {task}",
                "",
                "| Suite | Policy | Seed | Outcome | Steps |",
                "|---|---|---:|---|---:|",
            ]
        )
        for r in rows:
            if r["task"] == task:
                seed = r["seed"]
                link = (
                    f"[{seed}]({r['video_path']})" if "video_path" in r else str(seed)
                )
                lines.append(
                    f"| {r['suite']} | {r['variant']} | {link} | {r['diagnosis']} | {r.get('steps', '—')} |"
                )
        lines.append("")
    (destination / "videos.md").write_text("\n".join(lines))


def holding(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    fig.subplots_adjust(left=0.09, top=0.73, right=0.98, bottom=0.14, wspace=0.13)
    header(
        fig,
        "LiftTray    /    Clearance after first success",
        "One trace per successful trial. The policy continues for 40 ticks without a reset. The dashed line marks 5 cm.",
    )
    held = []
    for ax, suite, title, color in zip(
        axes,
        "AB",
        ("Reserved demonstrations", "Unseen seeds"),
        (BLUE, TEAL),
        strict=True,
    ):
        group = [
            r
            for r in rows
            if r["task"] == "LiftTray" and r["suite"] == suite and r["success"]
        ]
        ax.set_title(
            f"{title}   ·   {len(group)} traces", loc="left", fontsize=11, weight="bold"
        )
        ax.axhline(5, ls="--", lw=1.4, color=RUST)
        for r in group:
            with np.load((BASE / r["video_path"]).with_suffix(".npz")) as tr:
                clearance = tr["clearance"][-41:] * 100
            ax.plot(np.arange(41) / 20, clearance, color=color, alpha=0.6, lw=1.1)
            held.append(
                {
                    "suite": suite,
                    "seed": r["seed"],
                    "first_success": r["steps"],
                    "held_2s": r["hold_2s"],
                    "above_ticks": r["post_above_steps"],
                    "min_cm": min(clearance[1:]),
                    "end_cm": clearance[-1],
                    **{f"cm_{i}": v for i, v in enumerate(clearance)},
                }
            )
        ax.set(
            xlim=(0, 2),
            ylim=(-0.3, None),
            xticks=np.arange(0, 2.1, 0.5),
            xlabel="Seconds after first success",
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Tray bottom above table (cm)")
    figure(fig, "lift_hold")
    csv_file(BASE / "lift_hold.csv", held)


def main():
    plan = verify()
    reports = read(BASE / "results.json")
    stats = reports["summary"]
    rows = read(BASE / "episodes.json")
    lookup = {(r["task"], r["variant"], r["suite"]): r for r in stats}
    outcomes(lookup)
    contrast(lookup)
    segments = training()
    index(rows)
    holding(rows)
    lines = [
        "# XHAND ACT final evaluation",
        "",
        "[Protocol](protocol.md) · [All trials](episodes.csv) · [Subtasks](stages.csv) · [Videos](videos.md) · [Training](training.csv)",
        "",
        "## Frozen policies",
        "",
        "| Task | Development | Reserved A | 95% Wilson | New B | 95% Wilson |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t in TASKS:
        a, b = (lookup[t, "final", s] for s in "AB")
        parts = [t, f"{DEV[t][0]}/{DEV[t][1]}"]
        for r in (a, b):
            parts.extend(
                [
                    f"{r['successes']}/{r['assigned']} ({pct(r['rate'])})",
                    f"{pct(r['ci_low'])}–{pct(r['ci_high'])}",
                ]
            )
        lines.append("| " + " | ".join(parts) + " |")
    lines.extend(
        [
            "",
            "Development trials selected the policies. Suites A and B are independent of selection. Duration groups can share ancestry, so the Wilson limits do not account for all dependence.",
            "",
            "![Success](success.png)",
            "",
            "## Paired contrasts on B",
            "",
            "| Task | Comparator | Matched | Final wins | Losses | Ties | Change (pp) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for p in reports["paired"]:
        lines.append(
            f"| {p['task']} | {p['reference']} | {p['matched']}/{p['assigned']} | {p['wins']} | {p['losses']} | {p['ties']} | {p['delta_pp']:+.1f} |"
        )
    lines.extend(
        [
            "",
            "![Comparison](comparison.png)",
            "",
            "## Timing and bounds",
            "",
            "First-success means use successes only. Wall time covers the loop through native termination. Episode records also include total worker latency. Both clip rates exclude the post-success extension.",
            "",
            "| Task | Model | Suite | Mean steps | Sim s | Wall s | Timeouts | Clip frames | Clip scalars | Peak rad |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in stats:
        lines.append(
            f"| {r['task']} | {r['variant']} | {r['suite']} | {num(r['mean_success_steps'])} | {num(r['mean_success_sim_s'])} | {num(r['mean_success_native_seconds'])} | {r['timeouts']}/{r['assigned']} ({pct(r['timeout_rate'])}) | {pct(r['clip_rate'])} | {pct(r['joint_clip_rate'])} | {r['max_clip_rad'] or 0:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Trial accounting",
            "",
            "Errors count unresolved trials after the allowed infrastructure retry. Each seed contributes once per model.",
            "",
            "| Task | Model | Suite | Completed / assigned | Invalid | Errors | Success / assigned | 95% Wilson | Success among completed |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in stats:
        rate = pct(r["completed_rate"]) if r["completed"] else "—"
        lines.append(
            f"| {r['task']} | {r['variant']} | {r['suite']} | {r['completed']}/{r['assigned']} | {r['invalid']} | {r['errors']} | {r['successes']}/{r['assigned']} ({pct(r['rate'])}) | {pct(r['ci_low'])}–{pct(r['ci_high'])} | {rate} |"
        )
    lines.extend(["", "## Stages and failure diagnostics", ""])
    for r in stats:
        n = r["assigned"]
        lines.extend(
            [
                f"### {r['task']} · {r['variant']} · {r['suite']}",
                "",
                ", ".join(
                    f"{k.replace('_', ' ')} {v}/{n}" for k, v in r["stages"].items()
                )
                + ".",
                "",
            ]
        )
        if r["task"] == "LiftTray":
            lines.extend(
                [
                    f"Continued clearance for two seconds among native successes was {r['stages']['hold_2s']}/{r['successes']}.",
                    "",
                ]
            )
        if r["failures"]:
            lines.extend(
                [", ".join(f"{k} ({v})" for k, v in r["failures"].items()) + ".", ""]
            )
    lines.extend(
        [
            "![Clearance](lift_hold.png)",
            "",
            "## Training cost",
            "",
            "Cumulative cost for each selected lineage only, excluding cache, rollout and serialization. Peak MiB refers to PyTorch allocations.",
            "",
            "| Task | Updates | Seconds | Peak MiB |",
            "|---|---:|---:|---:|",
        ]
    )
    for t in TASKS:
        group = [s for s in segments if s["task"] == t]
        lines.append(
            f"| {t} | {sum(s['updates'] for s in group)} | {sum(s['seconds'] for s in group):.2f} | {max(s['peak_MiB'] for s in group):.2f} |"
        )
    lines.extend(
        [
            "",
            "![Loss](loss.png)",
            "",
            "## Frozen weights",
            "",
            "The execution override is 50 for all policies. See [protocol.json](protocol.json) for full preprocessing and camera parameters.",
            "",
        ]
    )
    for key, m in plan["models"].items():
        lines.append(
            f"- [{key}](models/{key}/config.json) `{m['files']['model.safetensors']}`"
        )
    (BASE / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
