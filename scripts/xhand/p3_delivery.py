"""Assemble a local release from immutable records and the combined analysis."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from p3 import BASE, ROOT, check, read, sha
from p3_combined import DEST, EXTRA, protocols
from p3_report import TASKS
from p3_results import csv_file

DOCS = ROOT / "docs"


def archive(out, filename, files):
    dest = out / filename
    with ZipFile(dest, "x", allowZip64=True) as z:
        for name, path in sorted(files.items()):
            check(path.is_file() and not path.is_symlink(), str(path))
            check(
                path.suffix not in (".pt", ".hdf5", ".parquet", ".pyc", ".zip"),
                str(path),
            )
            mode = (
                ZIP_STORED
                if path.suffix in (".safetensors", ".mp4", ".npz", ".png")
                else ZIP_DEFLATED
            )
            z.write(path, name, compress_type=mode)
    with ZipFile(dest) as z:
        check(
            z.testzip() is None and sorted(z.namelist()) == sorted(files),
            "Archive mismatch",
        )
    return {
        "archive": filename,
        "files": len(files),
        "bytes": dest.stat().st_size,
        "sha256": sha(dest),
    }


def relative(paths):
    return {str(p.relative_to(ROOT)): p for p in paths if p.is_file()}


def paper_files(out):
    paths = [
        DOCS / "xhand-paper.md",
        BASE / "examples.png",
        BASE / "protocol.md",
        BASE / "supervision.json",
    ]
    for name in ("loss", "comparison"):
        paths.extend(BASE / f"{name}.{ext}" for ext in ("svg", "png"))
    for name in ("paired", "training", "lineage"):
        paths.append(BASE / f"{name}.csv")
    paths.extend(
        DEST / name
        for name in (
            "success31.png",
            "success31.svg",
            "results.csv",
            "results.json",
            "tasks.csv",
        )
    )
    files = {p.name: p for p in paths}
    lines = [
        "# Execution examples",
        "",
        "Lowest seed per task, cohort and native outcome. LiftTray 20005 is an additional transient clearance example.",
        "",
    ]
    for folder in (BASE, EXTRA):
        suite = "B" if folder == BASE else "extra11"
        rows = read(folder / "episodes.json")
        for task in TASKS:
            group = [
                r
                for r in rows
                if r["task"] == task and r["variant"] == "final" and r["suite"] == suite
            ]
            selected = [
                min(
                    (r for r in group if r["success"] == value), key=lambda r: r["seed"]
                )
                for value in (True, False)
            ]
            if task == "LiftTray" and folder == EXTRA:
                selected.extend(r for r in group if r["seed"] == 20005)
            for r in selected:
                name = f"videos/{task}-{r['seed']}.mp4"
                files[name] = folder / r["video_path"]
                label = (
                    "Transient clearance"
                    if task == "LiftTray" and r["seed"] == 20005
                    else r["diagnosis"]
                )
                lines.append(f"- [{task} · {suite} · {r['seed']} · {label}]({name})")
    examples = out / "examples.md"
    examples.write_text("\n".join(lines) + "\n")
    files["examples.md"] = examples
    return files


def packages(out):
    plan, _ = protocols()
    check(
        len(read(DEST / "results.json")["summary"]) == 15, "Incomplete combined table"
    )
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
    frozen.extend(
        EXTRA / n
        for n in (
            "protocol.json",
            "protocol.sha256",
            "extra.py",
            "report.py",
            "figure.py",
            "original_hashes.json",
            "README.md",
        )
    )
    weights = []
    inventory = []
    for key, m in plan["models"].items():
        for file, digest in m["files"].items():
            path = BASE / "models" / key / file
            weights.append(path)
            inventory.append(
                {
                    "policy": key,
                    "file": str(path.relative_to(ROOT)),
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                }
            )
    csv_file(out / "models.csv", inventory)
    deploy = relative(
        code + docs + frozen + weights + list((BASE / "training").glob("*"))
    )
    evidence = relative(
        p
        for root in (BASE, EXTRA, DEST)
        for p in root.rglob("*")
        if not {"models", "__pycache__"}.intersection(p.relative_to(root).parts)
        and p.suffix not in (".zip", ".pyc")
    )
    return {
        "xhand-models.zip": deploy,
        "xhand-evaluation.zip": evidence,
        "xhand-paper.zip": paper_files(out),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/xhand-release")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True)
    check(
        not any(out.iterdir()),
        "Choose an empty directory to preserve previous deliveries",
    )
    files = packages(out)
    index = [archive(out, name, entries) for name, entries in files.items()]
    csv_file(out / "archives.csv", index)
    (out / "SHA256SUMS").write_text(
        "".join(f"{r['sha256']}  {r['archive']}\n" for r in index)
    )
    csv_file(
        out / "files.csv",
        [
            {"archive": name, "path": arc, "bytes": p.stat().st_size, "sha256": sha(p)}
            for name, entries in files.items()
            for arc, p in sorted(entries.items())
        ],
    )
    print(index)


if __name__ == "__main__":
    main()
