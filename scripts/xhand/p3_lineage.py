"""Audit the archived training evidence independently of test outcomes."""

import json
from pathlib import Path

from p3 import BASE, ROOT, check, read, save, sha
from p3_results import csv_file
from safetensors import safe_open

SOURCE = ROOT / "outputs"


def audit(path: Path):
    config = read(path / "config.json")
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        keys = set(f.keys())
    vae = [name for name in keys if "vae_encoder" in name]
    check(bool(vae) == config["use_vae"], str(path))
    options = path.parent / f"options_{path.name.split('_')[-1]}.json"
    args = read(options) if options.exists() else {}
    return {
        "directory": str(path.relative_to(ROOT)),
        "model_sha256": sha(path / "model.safetensors"),
        "use_vae": config["use_vae"],
        "vae_keys": len(vae),
        "total_keys": len(keys),
        "dropout": config["dropout"],
        "chunk": config["chunk_size"],
        "width": config["input_features"]["observation.images.base"]["shape"][-1],
        "main_lr": config["optimizer_lr"],
        "warm_from": args.get("warm"),
        "stride": args.get("stride", 1),
        "terminal_offset": args.get("terminal_anchor"),
        "extra_queries": args.get("tail", 0),
        "hold": args.get("hold", False),
        "compact": args.get("compact_path", False),
        "single": args.get("single", False),
    }, keys


def main():
    p2 = SOURCE / "p2"
    p25 = SOURCE / "p25"
    records = []
    names = {}
    for task in ("CanSortDual", "LaptopCleanup"):
        paths = [p2 / task / "step_10000"]
        if task == "CanSortDual":
            paths.append(p2 / task / "lr3e5/step_10000")
        paths.extend(sorted([p.parent for p in (p25 / task).glob("*/step_*/run.json")]))
        for p in paths:
            r, k = audit(p)
            records.append(r)
            names[r["directory"]] = k
    csv_file(BASE / "lineage.csv", records)
    before = names["outputs/p2/CanSortDual/lr3e5/step_10000"]
    after = names["outputs/p25/CanSortDual/aligned/step_2500"]
    check(
        after < before and all("vae_encoder" in k for k in before - after),
        "Unexpected removed keys",
    )
    ckpt = BASE / "models/CanSortDual/final"
    settings = read(p25 / "CanSortDual/anchor16/options_1200.json")
    lengths = [r["frames"] for r in read(ckpt / "seeds.json")]
    k = settings["chunk"]
    offset = settings["terminal_anchor"]
    normal = [n - i for n in lengths for i in range(0, n, settings["stride"])]
    extra = [offset] * (settings["tail"] * len(lengths))
    audit_data = {}
    for key, windows in (
        ("base", normal),
        ("oversampled", extra),
        ("combined", normal + extra),
    ):
        actual = sum(min(k, w) for w in windows)
        audit_data[key] = {
            "windows": len(windows),
            "recorded_label_occurrences": actual,
            "artificial_label_occurrences": k * len(windows) - actual,
        }
    save(
        BASE / "supervision.json",
        {
            "distinct_training_frames": sum(lengths),
            "window_pool": audit_data,
            "discarded_vae_keys": sorted(before - after),
        },
    )
    raw = ROOT / "datasets/data-xhand"
    save(
        BASE / "input_hashes.json",
        {
            str(f.relative_to(raw)): sha(f)
            for f in sorted(raw.rglob("*"))
            if f.is_file() and f.suffix in (".hdf5", ".json")
        },
    )
    print(json.dumps(audit_data))


if __name__ == "__main__":
    main()
