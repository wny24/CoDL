"""Reconstruct the two cohorts from native outcome records without running policies."""

import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from p3 import BASE, check, read, save, sha, verify
from p3_report import BLUE, INK, TASKS, TEAL, header, index, show_point
from p3_results import collect, compare, csv_file, summarize, wilson

EXTRA = BASE.with_name("p3-extra11")
DEST = BASE.with_name("p3-combined")
SEEDS = {"B": list(range(10000, 10020)), "extra11": list(range(20000, 20011))}
LOCK = "c6998f658c364edcfc1706783e0502d9c7f921c08ab9c4421199d3f3ff63c88b"


def protocols():
    original = verify()
    extra = read(EXTRA / "protocol.json")
    check(
        sha(EXTRA / "protocol.json")
        == LOCK
        == (EXTRA / "protocol.sha256").read_text().split()[0],
        "Supplement lock",
    )
    check(
        extra["parent_sha256"] == sha(BASE / "protocol.json")
        and extra["code"] == original["code"],
        "Different implementation",
    )
    check(
        sha(EXTRA / "extra.py") == extra["runner_sha256"], "Supplement driver changed"
    )
    check(
        set(extra["models"]) == {f"{task}/final" for task in TASKS},
        "Unexpected policies",
    )
    check(
        not set(extra["prior_seed_union"]).intersection(SEEDS["extra11"]), "Seed reuse"
    )
    for key, spec in extra["models"].items():
        task = key.split("/")[0]
        orig = original["tasks"][task]
        check(
            spec == {**original["models"][key], "suites": ["extra11"]},
            "Inference mismatch",
        )
        check(
            extra["tasks"][task]
            == {"extra11": SEEDS["extra11"], "horizon": orig["horizon"]}
            and orig["B"] == SEEDS["B"],
            "Assignment mismatch",
        )
        check(
            not set(orig["B"]).intersection(original["prior_seed_union"]),
            "Original seed reuse",
        )
        for name, digest in spec["files"].items():
            copy = EXTRA / "models" / key / name
            # The release ships one verified copy of each shared model.
            if copy.exists():
                check(sha(copy) == digest, str(copy))
    return original, extra


def records():
    original, extra = protocols()
    first = collect(original)
    second = collect(extra, EXTRA, 44)
    paired, _ = compare(first)
    check(
        paired == read(BASE / "results.json")["paired"]
        and all(p["matched"] == 20 for p in paired),
        "B pairing changed",
    )
    for root, rows in ((BASE, first), (EXTRA, second)):
        for r in rows:
            check(
                r["reason"] == ("success" if r["terminated"] else "timeout"),
                "Unexpected outcome",
            )
            fingerprint = hashlib.sha256(
                json.dumps(r["initial_poses"], sort_keys=True).encode()
            ).hexdigest()
            check(r["scene_sha256"] == fingerprint, "Reset fingerprint mismatch")
            r["video_path"] = f"../{root.name}/" + r["video_path"]
    return first + second, paired


def result(group, task, suite):
    n = len(group)
    k = sum(r["terminated"] for r in group)
    lo, hi = wilson(k, n)
    return {
        "task": task,
        "suite": suite,
        "successes": k,
        "assigned": n,
        "rate": k / n,
        "ci_low": lo,
        "ci_high": hi,
    }


def aggregate(rows):
    primary = [r for r in rows if r["variant"] == "final" and r["suite"] in SEEDS]
    check(len(primary) == 124, "Unexpected population")
    counts = []
    details = []
    for task in (*TASKS, "Overall"):
        group = [r for r in primary if task in ("Overall", r["task"])]
        for suite, seeds in SEEDS.items():
            cohort = [r for r in group if r["suite"] == suite]
            if task != "Overall":
                check(
                    sorted(r["seed"] for r in cohort) == seeds,
                    "Missing or repeated seed",
                )
            counts.append(result(cohort, task, suite))
        counts.append(result(group, task, "combined"))
        if task != "Overall":
            stats = summarize(group)
            check(stats["unique_resets"] == 31, "Duplicate reset")
            stats["suite"] = "combined"
            details.append(stats)
    return counts, details


def chart(counts):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.subplots_adjust(left=0.13, right=0.92, top=0.70, bottom=0.18, wspace=0.50)
    header(
        fig,
        "XHAND    /    Native success across two test cohorts",
        "Each task uses the same frozen policy in both batches. Whiskers show 95% Wilson intervals.",
    )
    for ax, suite, title, color in zip(
        axes,
        ("B", "extra11", "combined"),
        ("Original    /    20", "Supplement    /    11", "Combined    /    31"),
        (BLUE, "#896229", TEAL),
        strict=True,
    ):
        ax.set_title(title, loc="left", color=color, weight="bold", pad=12)
        ax.set_xlim(-0.015, 1.015)
        ax.set_ylim(-0.45, 3.45)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks(
            range(4), TASKS[::-1] if suite == "B" else [""] * 4, weight="bold"
        )
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="x", alpha=0.24)
        ax.spines[:].set_visible(False)
        for r in counts:
            if r["suite"] == suite and r["task"] in TASKS:
                show_point(
                    ax,
                    3 - TASKS.index(r["task"]),
                    r["rate"],
                    r["ci_low"],
                    r["ci_high"],
                    f"{r['successes']}/{r['assigned']}",
                    color,
                )
    total = counts[-1]
    fig.text(
        0.02,
        0.035,
        f"Combined    {total['successes']}/{total['assigned']}  ({total['rate']:.2%})      •      LiftTray counts first clearance. Baseline comparisons use the original 20 only.",
        color=INK,
    )
    for fmt in ("png", "svg"):
        fig.savefig(
            DEST / f"success31.{fmt}", dpi=240, bbox_inches="tight", pad_inches=0.18
        )
    plt.close(fig)


def main():
    rows, paired = records()
    counts, details = aggregate(rows)
    DEST.mkdir(exist_ok=True)
    csv_file(DEST / "episodes.csv", rows)
    csv_file(DEST / "results.csv", counts)
    csv_file(DEST / "tasks.csv", details)
    save(
        DEST / "results.json",
        {"summary": counts, "combined": details, "paired_B_only": paired},
    )
    index(rows, DEST)
    chart(counts)
    lines = [
        "# Frozen XHAND policies",
        "",
        "Each cell shows native successes, rate and 95% Wilson interval. The aggregate interval is descriptive across four different tasks.",
        "",
        "| Task | Original B | Supplement | Combined |",
        "|---|---|---|---|",
    ]
    for task in (*TASKS, "Overall"):
        cells = [
            f"{r['successes']}/{r['assigned']} ({r['rate']:.2%}, {r['ci_low']:.2%}–{r['ci_high']:.2%})"
            for r in counts
            if r["task"] == task
        ]
        lines.append("| " + " | ".join([task, *cells]) + " |")
    lines.extend(
        [
            "",
            "![Native success](success31.png)",
            "",
            "Only the final policies on 10000–10019 and 20000–20010 contribute. Ten reserved trials and 60 comparator runs are separate. All 194 completed trials appear in [the index](videos.md). The four partial infrastructure attempts contribute no extra trials.",
            "",
            "[Stage counts and timing](tasks.csv) · [All records](episodes.csv) · [Original paired comparisons](../p3/paired.csv)",
        ]
    )
    (DEST / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:11]))


if __name__ == "__main__":
    main()
