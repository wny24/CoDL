"""Check ZIP inventory and rebuild the numerical evidence in a temporary directory."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from p3 import ROOT, check, sha


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def unpack(out, work):
    entries = table(out / "files.csv")
    archives = table(out / "archives.csv")
    names = {"xhand-models.zip", "xhand-evaluation.zip", "xhand-paper.zip"}
    check(
        len(archives) == 3 and {a["archive"] for a in archives} == names, "Package set"
    )
    check({e["archive"] for e in entries} == names, "Inventory set")
    shared = {}
    for a in archives:
        name = a["archive"]
        path = out / name
        check(sha(path) == a["sha256"] and path.stat().st_size == int(a["bytes"]), name)
        group = [e for e in entries if e["archive"] == name]
        check(len(group) == int(a["files"]), name)
        with ZipFile(path) as z:
            members = z.namelist()
            check(
                len(set(members)) == len(members)
                and sorted(members) == sorted(e["path"] for e in group),
                name,
            )
            check(z.testzip() is None, name)
            for e in group:
                item = e["path"]
                check(
                    not Path(item).is_absolute() and ".." not in Path(item).parts, item
                )
                check(z.getinfo(item).file_size == int(e["bytes"]), item)
                with z.open(item) as f:
                    check(
                        hashlib.file_digest(f, "sha256").hexdigest() == e["sha256"],
                        item,
                    )
                if name != "xhand-paper.zip":
                    check(shared.setdefault(item, e["sha256"]) == e["sha256"], item)
            z.extractall(work / "paper" if name == "xhand-paper.zip" else work)
        print(name, len(group), "entries verified")
    for m in table(out / "models.csv"):
        check(shared[m["file"]] == m["sha256"], m["file"])
    check(len(list(work.rglob("*.safetensors"))) == 7, "Model count")


def rebuild(work):
    folder = work / "outputs/p3-combined"
    paths = [
        folder / n
        for n in (
            "episodes.csv",
            "results.json",
            "tasks.csv",
            "results.csv",
            "results.md",
            "videos.md",
        )
    ]
    expected = {p: sha(p) for p in paths}
    for p in paths:
        p.unlink()
    script = work / "scripts/xhand/p3_combined.py"
    env = {**os.environ, "PYTHONPATH": str(script.parent), "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, str(script)], cwd=work, env=env, check=True)
    check(expected == {p: sha(p) for p in paths}, "Rebuilt reports changed")
    for name in ("results.json", "tasks.csv", "results.csv"):
        check(sha(folder / name) == sha(work / "paper" / name), name)
    rows = table(folder / "episodes.csv")
    check(
        len(rows) == 194 and len({r["video_path"] for r in rows}) == 194,
        "Episode count",
    )
    for r in rows:
        video = folder / r["video_path"]
        check(video.is_file() and video.with_suffix(".npz").is_file(), str(video))
    print("194 videos and traces verified. Six rebuilt files match exactly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/xhand-release")
    out = parser.parse_args().out
    with TemporaryDirectory() as folder:
        unpack(out, Path(folder))
        rebuild(Path(folder))


if __name__ == "__main__":
    main()
