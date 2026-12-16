"""Freeze and execute the XHAND test matrix. No training or scene selection."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from common import HORIZONS, RESERVED, ROOT

BASE = ROOT / "outputs/p3"
PLAN = BASE / "protocol.json"
SCRIPT = Path(__file__).resolve()
FILES = ("config.json", "model.safetensors", "setup.json", "stats.json", "seeds.json")
NEW = list(range(10000, 10020))


def check(cond, message):
    if not cond:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def freeze():
    check(not BASE.exists(), "Use an empty P3 destination")
    prior = ROOT / "outputs"
    p2 = {r["task"]: r for r in read(prior / "p2/selected.json")}
    p25 = {r["task"]: r for r in read(prior / "p25/selected.json")}
    dev = {1001, 1002, 1003}
    for phase in ("p1", "p2", "p25"):
        for path in (prior / phase).rglob("summary.json"):
            dev.update(r["seed"] for r in read(path).get("results", []) if "seed" in r)
    protocols = {}
    tasks = {}
    for task in ("Handover", "LiftTray", "CanSortDual", "LaptopCleanup"):
        data = ROOT / "datasets" / ("act-" + task.lower())
        rows = read(data / "episodes.json")
        tests = read(data / "test/meta/seeds.json")
        check(
            {r["seed"] for r in tests} == set(RESERVED[task][1]),
            "Unexpected reserved episodes",
        )
        check(tests == [r for r in rows if r["split"] == "test"], "Split mismatch")
        dev.update(r["seed"] for r in rows)
        for i, r in enumerate(tests):
            r.update(
                episode=i,
                trajectory="traj_0",
                source=f"{task}_seed{r['seed']}_xhand.hdf5",
                same_duration=[
                    {"seed": s["seed"], "split": s["split"]}
                    for s in rows
                    if s["original"] == r["original"] and s["seed"] != r["seed"]
                ],
            )
        tasks[task] = {
            "A": tests,
            "B": NEW,
            "horizon": HORIZONS[task],
            "train": [s["seed"] for s in rows if s["split"] == "train"],
            "validation": list(RESERVED[task][0]),
        }
        models = {"final": p25.get(task, p2[task])}
        if task in p25:
            models["p2"] = p2[task]
        if task == "CanSortDual":
            models["low"] = {
                "model": "outputs/p2/CanSortDual/lr3e5/step_10000",
                "sha256": "183e7300aafcf4d12e223715ce20bb6c14ac398dc33f08f1d8848dd94c49db08",
            }
        for variant, r in models.items():
            path = ROOT / (r.get("model") or r["model_dir"])
            cfg = read(path / "config.json")
            setup = read(path / "setup.json")
            w, h = setup["size"]
            ds = data if w == 192 else data.with_name(data.name + "-320")
            check(
                (w, h)
                == (
                    (320, 240)
                    if task == "LaptopCleanup" and variant == "final"
                    else (192, 144)
                ),
                "Resolution mismatch",
            )
            check(
                setup == read(ds / "setup.json") and setup["fps"] == 20,
                "Setup mismatch",
            )
            check(
                cfg["chunk_size"] == 50
                and cfg["temporal_ensemble_coeff"] is None
                and cfg["input_features"]
                == {
                    "observation.images.base": {"type": "VISUAL", "shape": [3, h, w]},
                    "observation.state": {"type": "STATE", "shape": [38]},
                },
                "Bad input configuration",
            )
            hashes = {f: sha(path / f) for f in FILES}
            check(hashes["model.safetensors"] == r["sha256"], "Changed weights")
            for name in ("stats.json", "seeds.json"):
                check(
                    hashes[name] == sha(ds / "train/meta" / name),
                    "Training metadata changed",
                )
            check(
                [s["seed"] for s in read(path / "seeds.json")] == tasks[task]["train"],
                "Training split mismatch",
            )
            key = f"{task}/{variant}"
            protocols[key] = {
                "source": str(path.relative_to(ROOT)),
                "files": hashes,
                "config": cfg,
                "setup": setup,
                "execute": 50,
                "suites": ["A", "B"] if variant == "final" else ["B"],
            }
            if variant != "final":
                for field in ("qpos", "qvel", "pose", "K"):
                    check(
                        setup[field] == protocols[f"{task}/final"]["setup"][field],
                        "Inconsistent paired starts",
                    )
    check(not dev.intersection(NEW), "Previously used B seed")
    BASE.mkdir()
    shutil.copy(ROOT / "docs/xhand-p3-protocol.md", BASE / "protocol.md")
    sources = [
        SCRIPT.with_name(n)
        for n in (
            "common.py",
            "sim.py",
            "evaluate.py",
            "rollout.py",
            "policy.py",
            "p3_metrics.py",
            "p3.py",
            "requirements-act.txt",
        )
    ] + [ROOT / "scripts/validation/xhand_p0.py", BASE / "protocol.md"]
    for key, m in protocols.items():
        dest = BASE / "models" / key
        dest.mkdir(parents=True)
        for f in FILES:
            shutil.copyfile(ROOT / m["source"] / f, dest / f)
    save(
        PLAN,
        {
            "utc": datetime.now(UTC).isoformat(),
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "tasks": tasks,
            "models": protocols,
            "code": {str(p.relative_to(ROOT)): sha(p) for p in sources},
            "prior_seed_union": sorted(dev),
        },
    )
    (BASE / "protocol.sha256").write_text(sha(PLAN) + "  protocol.json\n")
    print("Frozen", sha(PLAN))


def verify():
    check(
        sha(PLAN) == (BASE / "protocol.sha256").read_text().split()[0],
        "Protocol changed",
    )
    plan = read(PLAN)
    for p, h in plan["code"].items():
        check(sha(ROOT / p) == h, f"Implementation changed: {p}")
    for key, m in plan["models"].items():
        for f, h in m["files"].items():
            check(sha(BASE / "models" / key / f) == h, f"Changed model file: {key}/{f}")
    return plan


def evaluate_model(plan, key):
    import torch
    from common import NAME, W
    from evaluate import episode
    from policy import load

    spec = plan["models"][key]
    task = key.split("/")[0]
    check(task == NAME and W == spec["setup"]["size"][0], "Wrong environment")
    args = SimpleNamespace(
        checkpoint=BASE / "models" / key,
        sim=ROOT / ".venv-crosseef/bin/python",
        horizon=plan["tasks"][task]["horizon"],
        initial="p3",
    )
    torch.set_num_threads(2)
    policies = [load(args.checkpoint) for _ in range(4)]
    for model, _, _ in policies:
        model.config.n_action_steps = spec["execute"]

    def trial(policy, job):
        suite, seed = job
        root = BASE / "runs" / key / suite / str(seed)
        result = root / "result.json"
        if result.exists():
            return
        for attempt in (1, 2):
            dest = root / f"attempt_{attempt}"
            if dest.exists():
                if (dest / "error.txt").exists():
                    continue
                raise RuntimeError(f"Inspect interrupted trial {dest}")
            dest.mkdir(parents=True)
            try:
                row = episode(args, policy, seed, dest)
            except Exception:  # noqa: BLE001 - archive each isolated worker failure.
                error = traceback.format_exc()
                (dest / "error.txt").write_text(error)
                if attempt == 1 and not (dest / "invalid.txt").exists():
                    continue
                row = {
                    "seed": seed,
                    "reason": "invalid" if (dest / "invalid.txt").exists() else "error",
                    "success": False,
                }
            row.update(
                task=task,
                variant=key.split("/")[1],
                suite=suite,
                attempt=attempt,
                folder=str(dest.relative_to(BASE)),
            )
            save(result, row)
            print(key, suite, seed, row["reason"], row.get("steps"), flush=True)
            return

    jobs = [
        (s, r["seed"] if s == "A" else r)
        for s in spec["suites"]
        for r in plan["tasks"][task][s]
    ]
    jobs = [
        job
        for job in jobs
        if not (BASE / "runs" / key / job[0] / str(job[1]) / "result.json").exists()
    ]
    with ThreadPoolExecutor(len(policies)) as pool:
        for i in range(0, len(jobs), len(policies)):
            list(pool.map(trial, policies, jobs[i : i + len(policies)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "verify", "run", "worker"))
    parser.add_argument("key", nargs="?")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    plan = verify()
    if args.mode == "worker":
        evaluate_model(plan, args.key)
    if args.mode == "run":
        for key, m in plan["models"].items():
            env = dict(
                os.environ,
                XHAND_TASK=key.split("/")[0],
                XHAND_WIDTH=str(m["setup"]["size"][0]),
            )
            subprocess.run([sys.executable, SCRIPT, "worker", key], env=env, check=True)


if __name__ == "__main__":
    main()
