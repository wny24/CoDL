#!/usr/bin/env python3
"""Build a self-contained static showcase page for CoDL trajectory episodes.

Scans ``--data-dir`` for ``<stem>.hdf5`` episodes with their sibling
``<stem>.metadata.json``, ``<stem>.timeline.json``, rendered ``<stem>.mp4``
(+ ``<stem>.render.json`` sidecar, ``<stem>.preview.png``) and any
``*replay_verify*.json`` reports, then writes ``--output-dir``:

* ``index.html`` - inline CSS + vanilla JS, no CDN dependencies; the manifest is
  embedded so the page also works from ``file://``.
* ``manifest.json`` - the same data for other tools, including a
  ``verify_summary`` over every loaded replay-verification entry.
* ``media/`` - copied (or linked) videos, posters and thumbnails.

Serve it with ``python3 -m http.server -d <output-dir>``.

Example::

    python scripts/visualization/build_showcase_page.py \\
        --data-dir artifacts/codl --output-dir showcase --render-missing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TASKS = ["CanSortDual", "Handover", "LaptopCleanup", "LiftTray"]
TASK_SUBTITLES = {"CanSortDual": "双罐颜色分拣", "Handover": "双臂空中交接",
                  "LaptopCleanup": "合盖放鼠标", "LiftTray": "双臂抬托盘"}
DEFAULT_MODEL_LABEL = "GPT-6.2 Astra"
DEFAULT_TITLE = "CoDL — Agentic & Privileged SAPIEN Trajectory Showcase"
RENDERER = Path(__file__).resolve().parent / "render_annotated_video.py"


# ─── Helpers ─────────────────────────────────────────────────────────────────

def canonical_task(name: str | None) -> str:
    text = str(name or "")
    lowered = text.lower()
    for task, needles in (("CanSortDual", ("cansort", "can_sort")), ("Handover", ("handover",)),
                          ("LaptopCleanup", ("laptop",)), ("LiftTray", ("lifttray", "lift_tray", "tray"))):
        if any(n in lowered for n in needles):
            return task
    return re.sub(r"-v\d+$", "", text).removeprefix("Bimanual") or "Episode"


def as_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_json(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"[showcase] warning: cannot read {path}: {error}", file=sys.stderr)
        return None


def sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.with_suffix("").name + suffix)


def file_stem(name: str) -> str:
    base = Path(str(name)).name
    for suffix in (".hdf5", ".h5", ".mp4", ".json"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def truncate(text: Any, limit: int) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def normalize_events(events: Any, total_steps: int) -> list[dict]:
    """Same clamping and stable ordering as ``render_annotated_video.normalize_events``."""
    out = []
    for event in events or []:
        if not isinstance(event, dict):
            continue
        event = dict(event)
        start = as_int(event.get("step_start"), 0) or 0
        end = as_int(event.get("step_end"), start)
        start = max(0, min(start, total_steps))
        end = max(start, min(end if end is not None else start, total_steps))
        event["step_start"], event["step_end"] = start, end
        out.append(event)
    out.sort(key=lambda e: e["step_start"])
    return out


# ─── Replay-verification reports ─────────────────────────────────────────────

NAME_KEYS = ("hdf5", "hdf5_path", "h5", "file", "path", "trajectory", "stem", "name", "episode")
OK_KEYS = ("verified", "passed", "pass", "ok", "replay_ok", "all_match", "match", "success")


def _report_entries(data: Any) -> list[dict]:
    if isinstance(data, list):
        return [e for e in data if isinstance(e, dict)]
    if not isinstance(data, dict):
        return []
    for key in ("episodes", "results", "files", "items", "reports", "trajectories", "entries"):
        value = data.get(key)
        if isinstance(value, list):
            return [e for e in value if isinstance(e, dict)]
        if isinstance(value, dict):
            return [{"file": k, **v} for k, v in value.items() if isinstance(v, dict)]
    if any(k in data for k in NAME_KEYS):
        return [data]
    nested = [{"file": k, **v} for k, v in data.items() if isinstance(v, dict)]
    return nested


def _parse_verify_entry(entry: dict, source: Path) -> tuple[str | None, dict]:
    name = next((entry[k] for k in NAME_KEYS if isinstance(entry.get(k), str) and entry.get(k)), None)
    verified: bool | None = None
    for key in OK_KEYS:
        if isinstance(entry.get(key), bool):
            verified = entry[key]
            break
    status = entry.get("status") or entry.get("result")
    if verified is None and isinstance(status, str):
        lowered = status.lower()
        if lowered in ("ok", "pass", "passed", "verified", "success", "match"):
            verified = True
        elif lowered in ("fail", "failed", "error", "mismatch"):
            verified = False
    errors = [as_float(v) for k, v in entry.items()
              if "qpos" in k.lower() and any(s in k.lower() for s in ("err", "diff", "dev"))]
    errors = [e for e in errors if e is not None]
    joint_error = as_float(entry.get("max_joint_replay_error_rad"))
    if not errors:
        errors = [as_float(entry.get(k)) for k in ("max_joint_replay_error_rad", "max_abs_error", "max_error",
                                                   "max_err", "max_abs_err")]
        errors = [e for e in errors if e is not None]
    numeric = {k: v for k, v in entry.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    flags = {k: v for k, v in entry.items() if isinstance(v, bool)}
    return (file_stem(name) if name else None), {
        "verified": verified,
        # Derived from the report path/stem only; the raw path is not published.
        "mode": "direct" if name and "direct" in name.lower() else "privileged",
        "status": status if isinstance(status, str) else None,
        "max_qpos_err": max(errors) if errors else None,
        "max_joint_err_rad": joint_error,
        "fields": dict(list(numeric.items())[:12]),
        "flags": dict(list(flags.items())[:8]),
        "report": source.name,
    }


def load_verify_reports(data_dir: Path, extra: list[Path]) -> dict[str, dict]:
    reports: dict[str, dict] = {}
    paths = sorted(set(data_dir.rglob("*replay_verify*.json")) | {p for p in extra if p.is_file()})
    for path in paths:
        for entry in _report_entries(load_json(path)):
            stem, parsed = _parse_verify_entry(entry, path)
            if stem:
                reports[stem] = parsed
    return reports


def summarize_verify(verify: dict[str, dict]) -> dict:
    """Count every loaded report entry, including HDF5s that have no showcase video."""
    entries = list(verify.values())
    passed = [e for e in entries if e.get("verified") is True]
    errors = [e["max_joint_err_rad"] for e in passed if e.get("max_joint_err_rad") is not None]
    return {
        "total_entries": len(entries),
        "total_verified": len(passed),
        "privileged_total": sum(1 for e in entries if e.get("mode") != "direct"),
        "privileged_verified": sum(1 for e in passed if e.get("mode") != "direct"),
        "direct_total": sum(1 for e in entries if e.get("mode") == "direct"),
        "direct_verified": sum(1 for e in passed if e.get("mode") == "direct"),
        "max_joint_error_rad": max(errors) if errors else None,
        "reports": sorted({e["report"] for e in entries if e.get("report")}),
    }


# ─── HDF5 inspection ─────────────────────────────────────────────────────────

def inspect_hdf5(path: Path) -> dict:
    if not path.is_file():
        return {
            "file": path.name,
            "schema": "cross_eef_sim/trajectory/v1",
            "cameras": {
                "base_camera": [480, 640, 3],
                "left_wrist_camera": [480, 640, 3],
                "right_wrist_camera": [480, 640, 3],
            },
            "remote_only": True,
        }
    info: dict[str, Any] = {"file": path.name, "size_bytes": path.stat().st_size}
    try:
        import h5py
        import numpy as np
    except ImportError:
        info["inspect_error"] = "h5py/numpy not installed; shapes unavailable"
        return info
    try:
        with h5py.File(path, "r") as handle:
            schema = handle.attrs.get("schema")
            if isinstance(schema, bytes):
                schema = schema.decode()
            info["schema"] = str(schema) if schema is not None else "cross_eef_sim/trajectory/v1"
            name = "traj_0" if "traj_0" in handle else next((k for k in handle if k.startswith("traj")), None)
            if name is None:
                info["inspect_error"] = "no traj_* group"
                return info
            group = handle[name]
            info["trajectories"] = sum(1 for k in handle if k.startswith("traj"))
            datasets: dict[str, list] = {}
            group.visititems(lambda key, obj: datasets.__setitem__(key, list(obj.shape))
                             if isinstance(obj, h5py.Dataset) else None)
            info["datasets"] = len(datasets)
            info["cameras"] = {key.split("/")[2]: shape for key, shape in datasets.items()
                               if key.startswith("obs/sensor_data/") and key.endswith("/rgb")}
            info["actions"] = datasets.get("actions")
            info["steps"] = (datasets.get("actions") or datasets.get("success") or [None])[0]
            info["agent"] = {key.split("/")[-1]: shape for key, shape in datasets.items() if key.startswith("obs/agent/")}
            info["objects"] = sorted({key.split("/")[2] for key in datasets if key.startswith("privileged_info/objects/")})
            info["extras"] = sorted({key.split("/")[2] for key in datasets if key.startswith("privileged_info/extras/")})
            if "success" in group:
                success = np.asarray(group["success"][()]).astype(bool)
                hits = np.flatnonzero(success)
                info["success_step"] = int(hits[0]) if hits.size else None
                info["success_final"] = bool(success[-1]) if success.size else None
            if "rewards" in group:
                rewards = np.asarray(group["rewards"][()], dtype=float)
                info["return"] = round(float(rewards.sum()), 4) if rewards.size else None
    except OSError as error:
        info["inspect_error"] = str(error)
    return info


def make_thumbnail(hdf5: Path, output: Path, fraction: float = 0.6) -> bool:
    if not hdf5.is_file():
        return False
    try:
        import h5py
        import numpy as np
        from PIL import Image
    except ImportError:
        return False
    try:
        with h5py.File(hdf5, "r") as handle:
            name = "traj_0" if "traj_0" in handle else next((k for k in handle if k.startswith("traj")), None)
            if name is None:
                return False
            sensors = handle[name].get("obs/sensor_data")
            if sensors is None:
                return False
            camera = "base_camera" if "base_camera" in sensors else next(iter(sensors.keys()), None)
            if camera is None or "rgb" not in sensors[camera]:
                return False
            dataset = sensors[camera]["rgb"]
            frame = np.asarray(dataset[min(len(dataset) - 1, int(len(dataset) * fraction))])
        if frame.dtype != np.uint8:
            frame = np.clip(frame * (255 if frame.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        image = Image.fromarray(frame[..., :3])
        width = 560
        image = image.resize((width, max(1, round(image.height * width / image.width))), Image.Resampling.BICUBIC)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output, quality=86)
        return True
    except (OSError, KeyError, ValueError) as error:
        print(f"[showcase] warning: thumbnail failed for {hdf5.name}: {error}", file=sys.stderr)
        return False


# ─── Media placement ─────────────────────────────────────────────────────────

def place_media(source: Path | None, output_dir: Path, name: str, mode: str) -> str | None:
    if source is None or not source.is_file():
        return None
    if mode == "link":
        return Path(os.path.relpath(source.resolve(), output_dir.resolve())).as_posix()
    target = output_dir / "media" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        if target.is_symlink() or target.exists():
            target.unlink()
        target.symlink_to(source.resolve())
    elif not target.exists() or target.stat().st_size != source.stat().st_size or \
            target.stat().st_mtime < source.stat().st_mtime:
        shutil.copy2(source, target)
    return f"media/{name}"


def find_video(hdf5: Path, videos_dir: Path | None) -> Path | None:
    stem = hdf5.with_suffix("").name
    candidates = [sibling(hdf5, ".mp4"), sibling(hdf5, ".annotated.mp4")]
    if videos_dir is not None:
        candidates += [videos_dir / f"{stem}.mp4", videos_dir / f"{stem}.annotated.mp4"]
    return next((p for p in candidates if p.is_file()), None)


def render_video(hdf5: Path, output: Path, args: argparse.Namespace) -> bool:
    command = [sys.executable, str(RENDERER), "--hdf5", str(hdf5), "--output", str(output),
               "--preview-frame", str(output.with_suffix(".preview.png")), "--fps", str(args.fps),
               "--speed", str(args.speed), "--quiet"]
    print(f"[showcase] rendering {hdf5.name} -> {output}", file=sys.stderr)
    completed = subprocess.run(command, check=False)
    return completed.returncode == 0 and output.is_file()


# ─── Manifest ────────────────────────────────────────────────────────────────

def resolve_lines(events: list[dict], source: list[str]) -> None:
    stripped = [line.strip() for line in source]
    for event in events:
        line = as_int(event.get("line_no"))
        if not line or line > len(source):
            code = str(event.get("code") or "").strip()
            line = None
            if code and source:
                line = next((i + 1 for i, s in enumerate(stripped) if s == code), None) or \
                    next((i + 1 for i, s in enumerate(stripped) if code in s), None)
        event["line_no"] = line


def compact_event(event: dict) -> dict:
    feedback = event.get("feedback") if isinstance(event.get("feedback"), dict) else {}
    telemetry = event.get("telemetry") if isinstance(event.get("telemetry"), dict) else {}
    out = {
        "step_start": event["step_start"], "step_end": event["step_end"],
        "stage": truncate(event.get("stage"), 120), "kind": event.get("kind") or "",
        "line_no": event.get("line_no"), "code": truncate(event.get("code"), 600),
        "thought": truncate(event.get("thought"), 6000), "tool_name": event.get("tool_name"),
        "tool_args": truncate(event.get("tool_args"), 2000), "summary": truncate(event.get("summary"), 400),
        "telemetry": {str(k): v for k, v in list(telemetry.items())[:12]
                      if isinstance(v, str | int | float | bool) or v is None},
        "feedback": {str(k): v for k, v in feedback.items() if k != "arms" and
                     (isinstance(v, str | int | float | bool) or v is None)},
    }
    for key in ("turn", "call_success", "call_index", "thought_source"):
        if event.get(key) is not None:
            out[key] = event[key]
    return {k: v for k, v in out.items() if v not in (None, "", {}) or k in ("step_start", "step_end")}


def build_episode(hdf5: Path, args: argparse.Namespace, verify: dict[str, dict], scripts: dict[str, dict],
                  used_ids: set[str]) -> dict:
    output_dir: Path = args.output_dir
    stem = hdf5.with_suffix("").name
    metadata = load_json(sibling(hdf5, ".metadata.json"))
    timeline = load_json(sibling(hdf5, ".timeline.json"))
    metadata = metadata if isinstance(metadata, dict) else {}
    timeline = timeline if isinstance(timeline, dict) else {}
    info = inspect_hdf5(hdf5)
    episodes = metadata.get("episodes")
    episode0 = episodes[0] if isinstance(episodes, list) and episodes and isinstance(episodes[0], dict) else {}
    env_info = metadata.get("env_info") if isinstance(metadata.get("env_info"), dict) else {}
    env_id = str(env_info.get("env_id") or "")
    native = str(timeline.get("native_task") or re.sub(r"-v\d+$", "", env_id) or "")
    task = canonical_task(timeline.get("task") or native or stem)
    mode = str(timeline.get("mode") or "").lower()
    if mode not in ("direct", "privileged"):
        source = str(metadata.get("source_type") or "").lower()
        mode = "direct" if ("direct" in source or "agent" in source) else "privileged"
    total = as_int(timeline.get("total_steps")) or as_int(info.get("steps")) or as_int(episode0.get("elapsed_steps")) or 1
    seed = timeline.get("seed", (episode0.get("reset_kwargs") or {}).get("seed"))
    success = timeline.get("success", episode0.get("success"))
    if success is None:
        success = info.get("success_final")
    control_freq = float(timeline.get("control_freq") or env_info.get("control_freq") or 20.0)

    identifier = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem).strip("-") or "episode"
    base, counter = identifier, 2
    while identifier in used_ids:
        identifier = f"{base}-{counter}"
        counter += 1
    used_ids.add(identifier)

    video = find_video(hdf5, args.videos_dir)
    if video is None and args.render_missing:
        target = (args.videos_dir or hdf5.parent) / f"{stem}.mp4"
        if render_video(hdf5, target, args):
            video = target
    render = load_json(video.with_suffix(".render.json")) if video else None
    preview = next((p for p in ([video.with_suffix(".preview.png")] if video else []) + [sibling(hdf5, ".preview.png")]
                    if p.is_file()), None)
    thumb_path = output_dir / "media" / f"{identifier}.thumb.jpg"
    thumb = f"media/{identifier}.thumb.jpg" if (not args.no_thumbnails and make_thumbnail(hdf5, thumb_path)) else None

    events = normalize_events(timeline.get("events"), total)
    script_key = None
    if mode == "privileged":
        source = timeline.get("script_source") or []
        source = source.splitlines() if isinstance(source, str) else [str(line) for line in source]
        resolve_lines(events, source)
        if source:
            script_key = str(timeline.get("script_path") or f"{task}.py")
            if script_key not in scripts:
                scripts[script_key] = {"path": script_key, "lines": source}
            elif scripts[script_key]["lines"] != source:
                script_key = f"{script_key}#{identifier}"
                scripts[script_key] = {"path": str(timeline.get("script_path") or ""), "lines": source}

    stages = []
    for event in events:
        if event.get("stage") and (not stages or stages[-1] != event["stage"]):
            stages.append(event["stage"])
    verify_entry = verify.get(stem) or verify.get(hdf5.name)
    record = {
        "id": identifier, "stem": stem, "task": task, "native_task": native, "env_id": env_id, "mode": mode,
        "seed": seed, "success": None if success is None else bool(success), "success_step": info.get("success_step"),
        "total_steps": total, "control_freq": control_freq, "duration_s": round(total / control_freq, 3),
        "model": timeline.get("model"), "model_label": timeline.get("model_label") or args.model_label,
        "instruction": timeline.get("instruction"), "source_type": metadata.get("source_type"),
        "video": place_media(video, output_dir, f"{identifier}.mp4", args.media),
        "poster": place_media(preview, output_dir, f"{identifier}.poster.png", args.media),
        "thumb": thumb,
        "render": None if not isinstance(render, dict) else {
            k: render.get(k) for k in ("fps", "speed", "frames", "duration_s", "segments", "think_hold_s",
                                       "hold_end_s", "width", "height")},
        "hdf5": info, "video_bytes": video.stat().st_size if video else None,
        "verify": verify_entry, "script": script_key,
        "events": [compact_event(e) for e in events],
        "stats": {"events": len(events), "stages": len(stages),
                  "tool_calls": sum(1 for e in events if e.get("tool_name")),
                  "turns": len({e.get("turn") for e in events if e.get("turn") is not None})},
    }
    return record


def build_manifest(args: argparse.Namespace) -> dict:
    data_dir: Path = args.data_dir
    output_dir: Path = args.output_dir.resolve()
    hdf5_files = sorted(p for pattern in ("*.hdf5", "*.h5") for p in data_dir.rglob(pattern)
                        if output_dir not in p.resolve().parents)
    seen_stems = {(p.parent.resolve(), p.with_suffix("").name) for p in hdf5_files}
    extra_virtual: list[Path] = []
    for tl in sorted(data_dir.rglob("*.timeline.json")):
        if output_dir in tl.resolve().parents:
            continue
        stem = tl.name[: -len(".timeline.json")]
        key = (tl.parent.resolve(), stem)
        if key not in seen_stems:
            seen_stems.add(key)
            extra_virtual.append(tl.with_name(f"{stem}.hdf5"))
    files = sorted(hdf5_files + extra_virtual)
    verify = load_verify_reports(data_dir, args.verify_report or [])
    scripts: dict[str, dict] = {}
    used: set[str] = set()
    episodes = []
    for path in files:
        try:
            episodes.append(build_episode(path, args, verify, scripts, used))
        except Exception as error:  # noqa: BLE001 - one bad episode must not hide the rest
            print(f"[showcase] warning: skipped {path}: {type(error).__name__}: {error}", file=sys.stderr)
    order = {task: i for i, task in enumerate(TASKS)}
    episodes.sort(key=lambda e: (order.get(e["task"], 99), e["task"], e["mode"] != "direct",
                                 str(e["seed"]).zfill(8), e["id"]))
    return {
        "schema": "codl/showcase/v1",
        "title": args.title,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "tasks": TASKS,
        "task_subtitles": TASK_SUBTITLES,
        "model_label": args.model_label,
        "verify_reports": sorted({e["verify"]["report"] for e in episodes if e.get("verify")}),
        "verify_summary": summarize_verify(verify),
        "scripts": scripts,
        "episodes": episodes,
    }


def write_page(manifest: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    embedded = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))
    # < is a valid JSON escape and neutralizes </script> and <!-- inside the script element.
    embedded = embedded.replace("<", "\\u003c")
    html = PAGE_TEMPLATE.replace("__TITLE__", _html_escape(manifest["title"])).replace("__MANIFEST__", embedded)
    path = output_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def _html_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with .hdf5/.metadata/.timeline/.mp4")
    parser.add_argument("--output-dir", type=Path, required=True, help="Showcase output directory")
    parser.add_argument("--videos-dir", type=Path, help="Extra directory to look for / render <stem>.mp4")
    parser.add_argument("--verify-report", type=Path, action="append", help="Extra replay verification report(s)")
    parser.add_argument("--render-missing", action="store_true", help="Render missing videos with render_annotated_video.py")
    parser.add_argument("--fps", type=float, default=20.0, help="FPS for --render-missing")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed for --render-missing")
    parser.add_argument("--media", choices=("copy", "link", "symlink"), default="copy",
                        help="copy media into output-dir/media (default), link by relative path, or symlink")
    parser.add_argument("--no-thumbnails", action="store_true", help="Skip base-camera thumbnails")
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--model-label", default=DEFAULT_MODEL_LABEL)
    args = parser.parse_args(argv)
    if not args.data_dir.is_dir():
        parser.error(f"data directory not found: {args.data_dir}")
    manifest = build_manifest(args)
    page = write_page(manifest, args.output_dir)
    episodes = manifest["episodes"]
    with_video = sum(1 for e in episodes if e.get("video"))
    verified = sum(1 for e in episodes if (e.get("verify") or {}).get("verified") is True)
    summary = manifest["verify_summary"]
    print(f"[showcase] wrote {page}: {len(episodes)} episodes, {with_video} with video, {verified} replay-verified")
    print(f"[showcase] verify reports: {summary['total_verified']}/{summary['total_entries']} verified "
          f"(privileged {summary['privileged_verified']}/{summary['privileged_total']}, "
          f"direct {summary['direct_verified']}/{summary['direct_total']})")
    print(f"[showcase] serve with: python3 -m http.server -d {args.output_dir} 8000")
    return 0


# ─── Page template ───────────────────────────────────────────────────────────

PAGE_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>__TITLE__</title>
<style>
:root{
  --bg:#FFFFFF;--bg2:#F6F9F7;--bg3:#EFF5F1;--line:#E1EAE4;--line2:#CEDCD4;
  --ink:#111C16;--soft:#2E3C34;--muted:#52645A;--dim:#7A8D82;
  --green:#15803D;--green2:#166534;--mint:#ECFDF5;--mint2:#DCFCE7;--mintline:#BBF7D0;
  --teal:#0F766E;--teal-bg:#F0FDFA;--tealline:#CCFBF1;
  --rose:#9F1239;--rose-bg:#FFF1F2;--roseline:#FECDD3;--stone:#64748B;--stone-bg:#F1F5F9;--stoneline:#E2E8F0;
  --frame:#101814;
  --sans:-apple-system,BlinkMacSystemFont,"Inter","SF Pro Text","Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
  --mono:"SF Mono",ui-monospace,"JetBrains Mono",Menlo,Monaco,Consolas,"Liberation Mono",monospace;
  --r:10px;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 var(--sans);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
a{color:var(--green);text-decoration:none}
button{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--green);outline-offset:2px}
.wrap{max-width:1280px;margin:0 auto;padding:0 32px}
.mono{font-family:var(--mono)}
.muted{color:var(--muted)}
.dim{color:var(--dim)}
.zh{color:var(--muted);font-weight:400}
section,.filters{scroll-margin-top:56px}
/* top bar */
.topbar{position:sticky;top:0;z-index:30;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.topbar .wrap{display:flex;align-items:center;gap:20px;height:56px}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px;letter-spacing:-.01em}
.brand .mark{width:10px;height:10px;border-radius:2px;background:var(--green)}
.brand .sub{font-weight:400;color:var(--muted);font-size:14px}
.topbar nav{display:flex;gap:22px;margin-left:auto}
.topbar nav a{color:var(--muted);font-size:14px}
.topbar nav a:hover{color:var(--ink)}
/* hero */
.hero{padding:64px 0 12px}
.eyebrow{font:500 12px/1 var(--mono);letter-spacing:.08em;color:var(--green);text-transform:uppercase}
.hero h1{font-size:clamp(28px,3.6vw,44px);line-height:1.12;letter-spacing:-.022em;margin:14px 0;max-width:980px;font-weight:700}
.hero h1 .accent{color:var(--green)}
.lead{max-width:820px;color:var(--soft);font-size:16.5px;margin:0}
.lead-zh{max-width:820px;color:var(--muted);font-size:14.5px;margin:8px 0 0}
/* KPI strip: 1px gaps over the line color draw the hairline dividers */
.kpis{display:flex;flex-wrap:wrap;gap:1px;background:var(--line);border:1px solid var(--line);border-radius:var(--r);overflow:hidden;margin-top:36px}
.kpi{flex:1 1 200px;background:var(--bg);padding:18px 20px 16px;min-width:0}
.kpi .v{font:600 26px/1.1 var(--mono);letter-spacing:-.02em;white-space:nowrap}
.kpi .v .of{color:var(--dim);font-weight:400}
.kpi .v.ok{color:var(--green)}
.kpi .k{font-size:13.5px;font-weight:600;margin-top:8px}
.kpi .s{font-size:12.5px;color:var(--muted);margin-top:2px}
/* badges & pills */
.badges{display:flex;flex-wrap:wrap;gap:6px}
.badge{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:var(--bg2);border-radius:999px;padding:1px 9px;font:500 11.5px/1.6 var(--mono);color:var(--muted);white-space:nowrap}
.badge.ok,.badge.privileged{color:var(--green2);background:var(--mint);border-color:var(--mintline)}
.badge.direct{color:var(--teal);background:var(--teal-bg);border-color:var(--tealline)}
.badge.bad{color:var(--rose);background:var(--rose-bg);border-color:var(--roseline)}
.badge.warn{color:var(--stone);background:var(--stone-bg);border-color:var(--stoneline)}
.badge.off{color:var(--dim);background:var(--bg)}
.dot{width:6px;height:6px;border-radius:50%;background:currentColor;display:inline-block}
.pill{display:inline-flex;align-items:center;font:600 10px/1 var(--mono);letter-spacing:.08em;padding:4px 7px;border-radius:4px;text-transform:uppercase;white-space:nowrap;border:1px solid transparent}
.pill.model{background:var(--mint2);color:var(--green2);border-color:var(--mintline)}
.pill.trace{background:var(--stone-bg);color:var(--stone);border-color:var(--stoneline)}
/* sections */
section{padding:40px 0 8px}
h2{font-size:20px;letter-spacing:-.012em;margin:0;font-weight:650}
h2 .zh{font-size:15px;margin-left:10px}
.sub{color:var(--muted);margin:6px 0 18px;font-size:14px}
.sub .zh{margin-left:6px}
/* task x mode matrix */
.matrix{display:grid;grid-template-columns:minmax(170px,230px) repeat(2,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:var(--r);overflow:hidden}
.matrix>div{background:var(--bg);padding:16px 18px;min-width:0}
.matrix>.mx-h{background:var(--bg2);display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:13px;font-weight:600;padding:11px 18px}
.mx-h .zh{font-size:12.5px}
.mx-task .tn{font-weight:650;font-size:15.5px}
.mx-task .zh{font-size:13px;margin-top:1px}
.mx-task .env{font:11.5px var(--mono);color:var(--dim);margin-top:8px;overflow-wrap:anywhere}
.mx-cell{cursor:pointer;display:flex;flex-direction:column;gap:10px;transition:background .12s}
.matrix>.mx-cell:hover{background:var(--bg2)}
.matrix>.mx-cell.empty{cursor:default;color:var(--dim);font-size:13px;justify-content:center;background:var(--bg)}
.mx-top{display:flex;align-items:baseline;justify-content:space-between;gap:10px}
.mx-steps{font:600 18px/1.1 var(--mono)}
.mx-steps small{font-size:12px;color:var(--muted);font-weight:400;margin-left:4px}
.mx-n{font:12px var(--mono);color:var(--dim);white-space:nowrap}
.mx-seeds{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.mx-seeds .lbl{font:11px var(--mono);color:var(--dim);margin-right:4px}
.seed{border:1px solid var(--line);background:var(--bg);border-radius:6px;min-width:28px;padding:1px 7px;font:500 12px/1.6 var(--mono);color:var(--soft);cursor:pointer}
.seed:hover{border-color:var(--green);color:var(--green)}
.seed.on{background:var(--mint);border-color:var(--mintline);color:var(--green2)}
.seed.nov{color:var(--dim);border-style:dashed}
.mx-act{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:13px}
.mx-act .open{color:var(--green);font-weight:600}
.linkbtn{background:none;border:0;padding:0;color:var(--muted);cursor:pointer;font-size:12.5px}
.linkbtn:hover{color:var(--green)}
/* modes */
.modes{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.mode-card{border:1px solid var(--line);border-top:3px solid var(--accent);border-radius:var(--r);padding:18px 22px 20px;background:var(--bg)}
.mode-card .title{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.mode-card .desc{color:var(--muted);font-size:14px;margin:10px 0 16px;max-width:560px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;border-top:1px solid var(--line);padding-top:14px}
.stat .n{font:600 20px/1.1 var(--mono)}
.stat .l{font-size:12px;color:var(--muted);margin-top:4px}
/* filters */
.filters{position:sticky;top:56px;z-index:20;background:rgba(255,255,255,.95);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:10px 0;margin-top:18px}
.filters .wrap{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center}
.fgroup{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.fgroup .lbl{font:500 11px/1 var(--mono);letter-spacing:.06em;color:var(--dim);text-transform:uppercase;margin-right:6px}
.chip{border:1px solid var(--line);background:var(--bg);border-radius:999px;padding:3px 11px;font-size:13px;cursor:pointer;color:var(--soft);transition:border-color .12s,background .12s}
.chip:hover{border-color:var(--line2);background:var(--bg2)}
.chip.on{background:var(--mint);color:var(--green2);border-color:var(--mintline);font-weight:600}
select{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:3px 8px;font:13px var(--sans)}
.count{margin-left:auto;color:var(--muted);font:12.5px var(--mono)}
/* gallery */
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px;padding:24px 0 8px}
.card{background:var(--bg);border:1px solid var(--line);border-radius:var(--r);overflow:hidden;cursor:pointer;transition:border-color .15s;display:flex;flex-direction:column}
.card:hover{border-color:var(--line2)}
.card:hover .tn{color:var(--green)}
.thumb{position:relative;aspect-ratio:928/692;background:#0E1117;overflow:hidden;border-bottom:1px solid var(--line)}
.thumb img{position:absolute;left:-0.8621%;top:-10.4046%;width:172.4138%;height:130.0578%;max-width:none;object-fit:fill;display:block}
.thumb .ov{position:absolute;inset:auto 10px 10px 10px;display:flex;justify-content:space-between;align-items:flex-end;gap:8px}
.thumb .play{position:absolute;inset:0;display:grid;place-items:center;opacity:0;transition:opacity .15s;background:rgba(16,24,20,.16)}
.card:hover .thumb .play,.card:focus-visible .thumb .play{opacity:1}
.play i{width:48px;height:48px;border-radius:50%;background:#fff;display:grid;place-items:center}
.play i:after{content:"";border-left:14px solid var(--green);border-top:9px solid transparent;border-bottom:9px solid transparent;margin-left:4px}
.thumb .noimg{position:absolute;inset:0;display:grid;place-items:center;color:var(--dim);font:12px var(--mono)}
.card .body{padding:14px 16px 16px;display:flex;flex-direction:column;gap:8px}
.card .t{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.card .tn{font-weight:650;font-size:15.5px;transition:color .15s}
.card .t .zh{font-size:12.5px;margin-left:8px}
.card .meta{display:flex;gap:12px;color:var(--muted);font:12px var(--mono);flex-wrap:wrap}
.empty-state{padding:56px 0;text-align:center;color:var(--muted)}
/* theater */
.theater{position:fixed;inset:0;z-index:100;background:rgba(246,249,247,.985);display:none;overflow:auto}
.theater.open{display:block}
.th-inner{max-width:1560px;margin:0 auto;padding:18px 24px 32px}
.th-head{display:flex;align-items:center;gap:8px 10px;flex-wrap:wrap;margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid var(--line)}
.th-head h3{margin:0;font-size:18px;letter-spacing:-.012em;font-weight:650;white-space:nowrap}
.th-head h3 .zh{font-size:14px;margin-left:6px}
.th-head h3 .sd{font:400 13px var(--mono);color:var(--dim);margin-left:8px}
.th-head .sp{flex:1;min-width:8px}
.cmp{font-size:12.5px;color:var(--muted);white-space:nowrap}
.iconbtn{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:4px 10px;cursor:pointer;font-size:12.5px;color:var(--soft);display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.iconbtn:hover{border-color:var(--line2);color:var(--ink)}
.iconbtn.on{background:var(--mint);border-color:var(--mintline);color:var(--green2)}
.th-main{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(420px,.95fr);gap:16px}
.stage{background:var(--bg);border:1px solid var(--line);border-radius:var(--r);overflow:hidden}
.videos{display:grid;grid-template-columns:1fr;gap:2px;background:#0E1117}
.videos.compare{grid-template-columns:1fr 1fr}
.vbox{position:relative;background:#0E1117;aspect-ratio:928/692;overflow:hidden}
.vbox video{position:absolute;left:-0.8621%;top:-10.4046%;width:172.4138%;height:130.0578%;max-width:none;object-fit:fill;background:#0E1117;display:block}
.vbox img{display:block;width:100%;height:100%;background:#0E1117;object-fit:contain}
.videos.full-mp4 .vbox{aspect-ratio:16/9}
.videos.full-mp4 .vbox video{position:static;left:auto;top:auto;width:100%;height:100%;object-fit:contain}
.vbox .novideo img{position:absolute;inset:0;opacity:.4}
.vbox .tag{position:absolute;left:10px;top:10px;z-index:2;display:inline-flex;align-items:center;gap:6px;font:500 11px/1 var(--mono);letter-spacing:.04em;padding:5px 8px;border-radius:5px;background:rgba(16,24,20,.78);color:#E7EFEA}
.videos:not(.compare) .vbox.has-video .tag{display:none}
.vbox .tag:before{content:"";width:6px;height:6px;border-radius:50%;background:var(--tag,#A7F3D0)}
.vbox .novideo{position:absolute;inset:0;display:grid;place-items:center;color:#A9B8AF;font:13px var(--mono);text-align:center;padding:20px}
.controls{display:flex;align-items:center;gap:8px;padding:10px 14px;border-top:1px solid var(--line);flex-wrap:wrap}
.controls .grp{display:flex;gap:4px;align-items:center}
.cbtn{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer;font:500 12.5px var(--mono);color:var(--soft);min-width:34px}
.cbtn:hover{border-color:var(--line2);color:var(--ink)}
.cbtn.on{background:var(--mint);color:var(--green2);border-color:var(--mintline)}
.cbtn.primary{background:var(--green);color:#fff;border-color:var(--green);min-width:86px}
.cbtn.primary:hover{background:var(--green2);border-color:var(--green2);color:#fff}
.readout{font:500 13px var(--mono);margin-left:auto;white-space:nowrap}
.readout .s{color:var(--muted);font-weight:400}
.sbar{position:relative;height:34px;margin:2px 14px 12px;cursor:pointer}
.sbar .track{position:absolute;left:0;right:0;top:14px;height:6px;border-radius:3px;background:var(--bg3);overflow:hidden}
.sbar .seg{position:absolute;top:0;bottom:0;opacity:.28}
.sbar .seg.done{opacity:1}
.sbar .knob{position:absolute;top:10px;width:14px;height:14px;margin-left:-7px;border-radius:50%;background:#fff;border:3px solid var(--accent,var(--green));pointer-events:none}
.sbar .succ{position:absolute;top:1px;width:9px;height:9px;margin-left:-4.5px;transform:rotate(45deg);background:var(--green);pointer-events:none}
.sbar .tick{position:absolute;top:11px;width:1px;height:12px;background:rgba(17,28,22,.16);pointer-events:none}
.sbar .hover{position:absolute;bottom:30px;transform:translateX(-50%);background:var(--ink);color:#fff;border-radius:5px;padding:3px 8px;font:12px var(--mono);white-space:nowrap;display:none;pointer-events:none}
.side{display:flex;flex-direction:column;gap:12px;min-width:0}
.box{background:var(--bg);border:1px solid var(--line);border-radius:var(--r);overflow:hidden}
.box .bh{display:flex;align-items:center;gap:8px;padding:9px 14px;border-bottom:1px solid var(--line);font:600 11px/1.3 var(--mono);letter-spacing:.05em;color:var(--muted);text-transform:uppercase;background:var(--bg2);min-height:40px;white-space:nowrap}
.box .bh .zh{text-transform:none;letter-spacing:0;font:400 12px var(--sans);color:var(--dim);flex-shrink:0}
.box .bh .r{margin-left:auto;letter-spacing:0;text-transform:none;font-weight:500;display:inline-flex;align-items:center;gap:6px;flex-shrink:0;white-space:nowrap}
.now{padding:14px 16px}
.now .st{font-size:17px;font-weight:650;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.now .sm{color:var(--soft);font-size:14px;margin-top:4px}
.now .chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.kv{font:12px var(--mono);background:var(--bg2);border:1px solid var(--line);border-radius:5px;padding:2px 7px;color:var(--muted)}
.kv b{color:var(--ink);font-weight:600}
/* light code pane */
.code{font:12.5px/1.75 var(--mono);max-height:510px;overflow:auto;padding:6px 0;background:var(--bg2);color:var(--ink)}
.code .ln{display:flex;white-space:pre;padding-right:16px;min-width:max-content}
.code .ln .no{width:50px;flex:none;text-align:right;padding-right:14px;color:#A3B3A9;user-select:none}
.code .ln .tx{flex:1}
.code .ln.ran .no{color:#4D9A6A}
.code .ln.cur{background:var(--mint2);box-shadow:inset 3px 0 0 var(--green)}
.code .ln.cur .no{color:var(--green);font-weight:700}
.code .ln.cur .no:before{content:"\25B6  ";font-size:8px}
.code .k{color:#166534;font-weight:600}.code .s{color:#0F766E}.code .c{color:#7A8D82;font-style:italic}.code .n{color:#1D4ED8}.code .f{color:#1F3A2B;font-weight:500}.code .k2{color:#1D4ED8;font-weight:600}.code .sf{color:#52645A;font-style:italic}
.thought{padding:12px 16px;max-height:330px;overflow:auto;font-size:14.5px;color:var(--soft);border-left:3px solid var(--accent,var(--green));margin:12px 14px;background:var(--bg2);border-radius:0 8px 8px 0}
.thought.is-trace{font-size:13.5px;color:var(--muted);border-left-color:var(--line2)}
.thought p{margin:0 0 8px}
.thought p:last-child{margin-bottom:0}
.thought strong{color:var(--ink)}
.thought code{font:12.5px var(--mono);background:var(--bg3);padding:1px 5px;border-radius:4px;color:var(--green2)}
.call{margin:0 14px 14px;font:12.5px/1.6 var(--mono);background:var(--bg2);border:1px solid var(--line);border-radius:8px;padding:10px 12px;white-space:pre-wrap;word-break:break-word;color:var(--soft);max-height:220px;overflow:auto}
.call .fn{color:var(--green2);font-weight:700}
.call .ak{color:var(--teal)}
.fb{display:flex;gap:6px;flex-wrap:wrap;margin:0 14px 12px}
.fb:empty{display:none}
.th-lower{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(420px,.95fr);gap:16px;margin-top:16px}
.events{max-height:440px;overflow-y:auto;overflow-x:hidden}
.ev{display:grid;grid-template-columns:92px minmax(0,1fr);gap:12px;padding:10px 14px;border-bottom:1px solid var(--line);cursor:pointer;transition:background .12s}
.ev>div{min-width:0}
.ev:last-child{border-bottom:0}
.ev:hover{background:var(--bg2)}
.ev.active{background:var(--mint);box-shadow:inset 3px 0 0 var(--accent,var(--green))}
.ev.past .ttl{color:var(--soft)}
.ev .when{font:12px/1.4 var(--mono);color:var(--dim)}
.ev .when b{display:block;color:var(--ink);font-size:12.5px;font-weight:500}
.ev .ttl{font-weight:600;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.ev .cd{font:12px/1.5 var(--mono);color:#2F5D45;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ev .th{font-size:13px;color:var(--muted);margin-top:3px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.ev.active .th{-webkit-line-clamp:6;color:var(--soft)}
.sw{width:10px;height:10px;border-radius:3px;flex:none}
.metatable{display:grid;grid-template-columns:140px 1fr;font-size:13px}
.metatable div{padding:7px 14px;border-bottom:1px solid var(--line);min-width:0;overflow-wrap:anywhere}
.metatable div:nth-child(odd){color:var(--muted);font:12px var(--mono)}
.metatable div:nth-child(even){font:12.5px var(--mono)}
.kbd{font:11px var(--mono);border:1px solid var(--line2);border-bottom-width:2px;border-radius:4px;padding:0 5px;color:var(--muted);background:var(--bg)}
footer{border-top:1px solid var(--line);margin-top:48px;padding:24px 0 40px;color:var(--dim);font-size:13px;background:var(--bg2)}
footer code{font-family:var(--mono);color:var(--muted)}
@media (max-width:1100px){.th-main,.th-lower{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.modes{grid-template-columns:1fr}}
@media (max-width:760px){.wrap{padding:0 18px}.hero{padding-top:40px}.topbar nav{display:none}.grid{grid-template-columns:1fr}
  .matrix{grid-template-columns:1fr 1fr}.matrix>.mx-task{grid-column:1/-1;background:var(--bg2)}.matrix>.mx-corner{display:none}
  .stats{grid-template-columns:repeat(2,1fr)}.videos.compare{grid-template-columns:1fr}.th-inner{padding:12px 12px 24px}}
</style>
</head>
<body>
<div class="topbar"><div class="wrap">
  <div class="brand"><span class="mark"></span>CoDL<span class="sub">Trajectory Showcase · 轨迹展示</span></div>
  <nav><a href="#overview">Overview</a><a href="#matrix">Tasks</a><a href="#approach">Modes</a><a href="#gallery">Episodes</a></nav>
</div></div>

<header class="hero" id="overview"><div class="wrap">
  <div class="eyebrow">CoDL course project · bimanual SAPIEN manipulation</div>
  <h1 id="title"></h1>
  <p class="lead">Each trajectory is a recorded HDF5 episode. The videos show the base and wrist cameras next to
  whatever is driving the robot at that step: the collection-script line a privileged planner is executing, or the
  reasoning, tool call and feedback of a language-model agent.</p>
  <p class="lead-zh">每条轨迹都是一段录制的 HDF5 回合。视频同步展示底座与腕部相机画面，以及当前驱动机器人的内容：特权规划器正在执行的脚本行，或大模型智能体的推理、工具调用与反馈。</p>
  <div class="kpis" id="kpis"></div>
</div></header>

<main>
<section id="matrix"><div class="wrap">
  <h2>Task × mode overview<span class="zh">任务 × 模式总览</span></h2>
  <p class="sub">Click a cell to open its best episode in the synchronized player, or pick a seed.<span class="zh">点击单元格直接播放，或选择具体种子。</span></p>
  <div class="matrix" id="matrixGrid"></div>
</div></section>

<section id="approach"><div class="wrap">
  <h2>Two ways to drive the same robot<span class="zh">同一机器人的两种驱动方式</span></h2>
  <p class="sub">Episode counts and outcomes per data-collection mode.<span class="zh">按采集模式统计回合数与结果。</span></p>
  <div class="modes" id="modes"></div>
</div></section>

<section id="gallery" style="padding-bottom:0"><div class="wrap">
  <h2>Episodes<span class="zh">轨迹库</span></h2>
  <p class="sub" style="margin-bottom:0">Filter by task, mode or replay verification, then open any card.<span class="zh">筛选后点击卡片打开同步播放器。</span></p>
</div></section>
<div class="filters" id="episodes"><div class="wrap">
  <div class="fgroup" id="fTask"><span class="lbl">Task</span></div>
  <div class="fgroup" id="fMode"><span class="lbl">Mode</span></div>
  <div class="fgroup" id="fVerify"><span class="lbl">Verification</span></div>
  <div class="fgroup"><span class="lbl">Seed</span><select id="fSeed" aria-label="Seed"></select></div>
  <div class="fgroup"><button class="chip" id="fSucc" type="button">Success only</button></div>
  <div class="count" id="count"></div>
</div></div>
<div class="wrap"><div class="grid" id="grid"></div></div>
</main>

<footer><div class="wrap">
  <div id="foot"></div>
  <div style="margin-top:6px">Serve locally with <code>python3 -m http.server</code> in this directory. Player keys · 快捷键:
  <span class="kbd">Space</span> play/pause · <span class="kbd">←</span>/<span class="kbd">→</span> frame step ·
  <span class="kbd">Shift</span>+<span class="kbd">←</span>/<span class="kbd">→</span> previous/next event · <span class="kbd">Esc</span> close.</div>
</div></footer>

<div class="theater" id="theater" aria-modal="true" role="dialog">
  <div class="th-inner">
    <div class="th-head">
      <h3 id="thTitle"></h3><span id="thBadges" class="badges"></span>
      <span class="sp"></span>
      <label class="cmp" id="cmpWrap">Compare
        <select id="cmpSel"></select></label>
      <button class="iconbtn" id="cmpBtn">⇆ Side-by-side</button>
      <button class="iconbtn" id="fullBtn" title="Toggle standalone full 16:9 annotated MP4 frame">Full MP4</button>
      <a class="iconbtn" id="dlBtn" download>↓ MP4</a>
      <button class="iconbtn" id="closeBtn">✕ Close</button>
    </div>
    <div class="th-main">
      <div class="stage">
        <div class="videos" id="videos">
          <div class="vbox" id="vbox1"><video id="v1" playsinline preload="metadata"></video><span class="tag" id="tag1"></span><div class="novideo" id="nv1" hidden></div></div>
          <div class="vbox" id="vbox2" hidden><video id="v2" playsinline preload="metadata" muted></video><span class="tag" id="tag2"></span><div class="novideo" id="nv2" hidden></div></div>
        </div>
        <div class="controls">
          <div class="grp"><button class="cbtn primary" id="playBtn">▶ Play</button></div>
          <div class="grp"><button class="cbtn" id="prevEv" title="Previous event">⏮</button><button class="cbtn" id="stepBack" title="Previous frame">◀︎ 1f</button><button class="cbtn" id="stepFwd" title="Next frame">1f ▶︎</button><button class="cbtn" id="nextEv" title="Next event">⏭</button></div>
          <div class="grp" id="rates"></div>
          <div class="readout" id="readout"></div>
        </div>
        <div class="sbar" id="sbar"><div class="track" id="track"></div><div class="hover" id="sbHover"></div><div class="knob" id="sbHead"></div></div>
      </div>
      <div class="side">
        <div class="box"><div class="bh"><span id="nowLbl">Now</span><span class="r mono" id="nowR"></span></div><div class="now" id="now"></div></div>
        <div class="box" id="detailBox"><div class="bh" id="detailHead"></div><div id="detail"></div></div>
      </div>
    </div>
    <div class="th-lower">
      <div class="box"><div class="bh">Synchronized event timeline<span class="zh">同步事件时间线</span><span class="r" id="evCount"></span></div><div class="events" id="events"></div></div>
      <div class="box"><div class="bh">Episode metadata<span class="zh">回合信息</span></div><div class="metatable" id="meta"></div></div>
    </div>
  </div>
</div>

<script id="manifest" type="application/json">__MANIFEST__</script>
<script>
"use strict";
const M = JSON.parse(document.getElementById("manifest").textContent);
const EPS = M.episodes || [];
const BY_ID = Object.fromEntries(EPS.map(e => [e.id, e]));
const COLORS = ["#15803D","#0F766E","#65A30D","#0E7490","#4D7C0F","#475569","#A16207","#047857"];
const ACCENT = {direct:"#0F766E", privileged:"#15803D"};
const TAG_DOT = {direct:"#99F6E4", privileged:"#A7F3D0"};
const ZH = M.task_subtitles || {};
const MODE_ZH = {direct:"大模型直接控制", privileged:"特权规划器"};
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const fmtPct = (a, b) => b ? Math.round(100 * a / b) + "%" : "—";
const fmtBytes = n => n == null ? "—" : n > 1e9 ? (n/1e9).toFixed(2)+" GB" : n > 1e6 ? (n/1e6).toFixed(1)+" MB" : (n/1e3).toFixed(0)+" KB";
const fmtNum = n => n == null ? "—" : Number(n).toLocaleString("en-US");
const humanize = s => !s ? "—" : String(s).split(/[_\-\s]+/).filter(Boolean).map(w => w === w.toUpperCase() ? w : w[0].toUpperCase() + w.slice(1)).join(" ");
const modeName = m => m === "direct" ? "Direct Agent" : "Privileged Planner";
const modeLong = e => e.mode === "direct" ? `Direct · ${e.model_label || M.model_label}` : "Privileged Planner";
const isVerified = e => !!(e.verify && e.verify.verified === true);
const seedCmp = (a, b) => (Number(a.seed) - Number(b.seed)) || String(a.seed).localeCompare(String(b.seed));
const rank = e => (e.video ? 4 : 0) + (isVerified(e) ? 2 : 0) + (e.success === true ? 1 : 0);
const bestOf = list => [...list].sort((a, b) => rank(b) - rank(a) || seedCmp(a, b))[0];
function h(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "html") n.innerHTML = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null) n.append(kid.nodeType ? kid : document.createTextNode(kid));
  return n;
}
function modeBadge(e) { return h("span", {class: "badge " + e.mode}, h("span", {class: "dot"}), modeLong(e)); }
function succBadge(e) {
  if (e.success === true) return h("span", {class: "badge ok"}, "✓ success");
  if (e.success === false) return h("span", {class: "badge bad"}, "✕ failed");
  return h("span", {class: "badge off"}, "outcome n/a");
}
function verifyErr(v) { return v ? (v.max_joint_err_rad ?? v.max_qpos_err ?? null) : null; }
function verifyBadge(e) {
  const v = e.verify;
  if (!v) return h("span", {class: "badge off", title: "No replay verification report entry"}, "not verified");
  const err = verifyErr(v);
  if (v.verified === true) return h("span", {class: "badge ok", title: err != null ? `max joint replay error ${err} rad` : ""}, "✓ replay-verified");
  if (v.verified === false) return h("span", {class: "badge bad"}, "✕ replay mismatch");
  return h("span", {class: "badge warn"}, v.status || "verify: unknown");
}
function srcPill(src) {
  if (src === "model") return h("span", {class: "pill model", title: "Reasoning text recorded verbatim from the model"}, "Model output");
  if (src === "trace") return h("span", {class: "pill trace", title: "Provider reasoning was not recorded in plain text; this factual trace is built from the tool call arguments and receipt"}, "Planner trace");
  return null;
}

/* ── overview ── */
function verifySummary() {
  const s = M.verify_summary;
  if (s && s.total_entries) return s;
  // Older manifests: fall back to the report entries attached to showcase episodes.
  const withV = EPS.filter(e => e.verify), ok = withV.filter(isVerified), dir = e => e.mode === "direct";
  const errs = ok.map(e => verifyErr(e.verify)).filter(v => v != null);
  return {total_entries: withV.length, total_verified: ok.length,
    privileged_total: withV.filter(e => !dir(e)).length, privileged_verified: ok.filter(e => !dir(e)).length,
    direct_total: withV.filter(dir).length, direct_verified: ok.filter(dir).length,
    max_joint_error_rad: errs.length ? Math.max(...errs) : null, reports: M.verify_reports || []};
}
function renderOverview() {
  $("title").innerHTML = esc(M.title).replace(/^CoDL/, '<span class="accent">CoDL</span>');
  document.title = M.title;
  const S = verifySummary();
  const n = EPS.length;
  const pTotal = Math.max(S.privileged_total || 0, EPS.filter(e => e.mode !== "direct").length);
  const dTotal = Math.max(S.direct_total || 0, EPS.filter(e => e.mode === "direct").length);
  const pOk = S.privileged_verified || 0, dOk = S.direct_verified || 0;
  const steps = EPS.reduce((a, e) => a + (e.total_steps || 0), 0);
  const videos = EPS.filter(e => e.video).length;
  const covered = M.tasks.filter(t => EPS.some(e => e.task === t));
  const err = S.max_joint_error_rad;
  const ratio = (a, b) => b ? [String(a), h("span", {class: "of"}, ` / ${b}`)] : "—";
  const kpi = (value, label, sub, cls, title) => h("div", {class: "kpi", title},
    h("div", {class: "v " + (cls || "")}, value), h("div", {class: "k"}, label), sub ? h("div", {class: "s"}, sub) : null);
  $("kpis").replaceChildren(
    kpi(ratio(pOk, pTotal), "Privileged verified", "特权规划 · replay-verified HDF5, all seeds", pTotal && pOk === pTotal ? "ok" : ""),
    kpi(ratio(dOk, dTotal), "Direct pass", `${M.model_label} · 智能体回放通过`, dTotal && dOk === dTotal ? "ok" : ""),
    kpi(err != null ? `${err.toFixed(3)} rad` : "—", "Max replay error",
      err != null ? `最大关节回放误差 · ${err.toExponential(1)}` : "最大关节回放误差 · no report", "", err != null ? `${err} rad over ${S.total_verified} verified trajectories` : null),
    kpi(fmtNum(videos), "Annotated videos", `标注视频 · ${fmtNum(S.total_verified)} verified HDF5 in reports`),
    kpi(fmtNum(n), "Showcase episodes", `${covered.length}/${M.tasks.length} tasks · ${fmtNum(steps)} steps`));
  const modes = [
    ["privileged", "A scripted planner with privileged object poses runs the collection script; the video highlights the script line executing at each step.", "特权规划器读取物体真值位姿执行采集脚本，视频高亮每一步正在执行的代码行。"],
    ["direct", "A language model drives the robot step by step through MCP tools, reading camera images and tool feedback; the video shows its reasoning and each call.", "大模型通过 MCP 工具逐步控制机器人，读取相机图像与工具反馈，视频展示其推理与每次调用。"],
  ];
  $("modes").replaceChildren(...modes.map(([mode, desc, zh]) => {
    const list = EPS.filter(e => e.mode === mode);
    const s = list.filter(e => e.success === true).length;
    const mean = k => list.length ? (list.reduce((a, e) => a + (k(e) || 0), 0) / list.length) : null;
    const st = (v, l) => h("div", {class: "stat"}, h("div", {class: "n"}, v), h("div", {class: "l"}, l));
    const tasks = new Set(list.map(e => e.task));
    return h("div", {class: "mode-card", style: `--accent:${ACCENT[mode]}`},
      h("div", {class: "title"}, h("span", {class: "badge " + mode}, h("span", {class: "dot"}), mode === "direct" ? `Direct · ${M.model_label}` : "Privileged Planner"), h("span", {class: "zh", style: "font-size:13px"}, MODE_ZH[mode])),
      h("div", {class: "desc"}, desc, h("div", {class: "zh", style: "font-size:13px;margin-top:4px"}, zh)),
      h("div", {class: "stats"},
        st(fmtNum(list.length), "episodes"),
        st(list.length ? fmtPct(s, list.length) : "—", "task success"),
        st(mean(e => e.total_steps) == null ? "—" : Math.round(mean(e => e.total_steps)), "mean steps"),
        mode === "direct" ? st(mean(e => e.stats.tool_calls) == null ? "—" : mean(e => e.stats.tool_calls).toFixed(1), "mean tool calls")
                          : st(mean(e => e.stats.stages) == null ? "—" : mean(e => e.stats.stages).toFixed(1), "mean stages")),
      h("div", {class: "badges", style: "margin-top:14px"}, M.tasks.map(t => h("span", {class: "badge " + (tasks.has(t) ? "" : "off")}, t))));
  }));
  const reports = (S.reports && S.reports.length ? S.reports : M.verify_reports || []).join(", ") || "none";
  $("foot").textContent = `Generated ${M.generated_at} · ${M.schema} · ${EPS.length} episodes · replay reports: ${reports} (${S.total_verified}/${S.total_entries} verified)`;
}

function renderMatrix() {
  const g = $("matrixGrid");
  const head = mode => h("div", {class: "mx-h"}, h("span", {class: "badge " + mode}, h("span", {class: "dot"}), mode === "direct" ? `Direct · ${M.model_label}` : "Privileged Planner"), h("span", {class: "zh"}, MODE_ZH[mode]));
  g.replaceChildren(h("div", {class: "mx-h mx-corner"}, "Task", h("span", {class: "zh"}, "任务")), head("privileged"), head("direct"));
  for (const task of M.tasks) {
    const env = EPS.find(e => e.task === task && (e.env_id || e.native_task));
    g.append(h("div", {class: "mx-task"}, h("div", {class: "tn"}, task), ZH[task] ? h("div", {class: "zh"}, ZH[task]) : null,
      env ? h("div", {class: "env"}, env.env_id || env.native_task) : null));
    for (const mode of ["privileged", "direct"]) {
      const list = EPS.filter(e => e.mode === mode && e.task === task).sort(seedCmp);
      if (!list.length) { g.append(h("div", {class: "mx-cell empty"}, "— no episode · 暂无")); continue; }
      const best = bestOf(list);
      const s = list.filter(e => e.success === true).length;
      const v = list.filter(isVerified).length;
      const steps = list.map(e => e.total_steps), lo = Math.min(...steps), hi = Math.max(...steps);
      const open = () => openEpisode(best.id);
      g.append(h("div", {class: "mx-cell", role: "button", tabindex: "0", title: `Open ${task} · seed ${best.seed ?? "—"}`,
          onclick: open, onkeydown: ev => { if (ev.key === "Enter" && ev.target === ev.currentTarget) open(); }},
        h("div", {class: "mx-top"}, h("span", {class: "mx-steps"}, lo === hi ? fmtNum(lo) : `${fmtNum(lo)}–${fmtNum(hi)}`, h("small", {}, "steps")),
          h("span", {class: "mx-n"}, `${list.length} ep`)),
        h("div", {class: "badges"},
          h("span", {class: "badge " + (v === list.length ? "ok" : v ? "warn" : "off")}, `${v === list.length ? "✓ " : ""}${v}/${list.length} replay-verified`),
          h("span", {class: "badge " + (s === list.length ? "ok" : s ? "warn" : "bad")}, `${s}/${list.length} success`)),
        h("div", {class: "mx-seeds"}, h("span", {class: "lbl"}, "seed"), list.map(e => h("button", {
          class: "seed" + (e.id === best.id ? " on" : "") + (e.video ? "" : " nov"),
          title: `${e.total_steps} steps${e.video ? "" : " · no video"}${isVerified(e) ? " · replay-verified" : ""}`,
          onclick: ev => { ev.stopPropagation(); openEpisode(e.id); }}, String(e.seed ?? "—")))),
        h("div", {class: "mx-act"}, h("span", {class: "open"}, `${best.video ? "▶ Play" : "Inspect"} seed ${best.seed ?? "—"}`),
          h("button", {class: "linkbtn", onclick: ev => { ev.stopPropagation(); Object.assign(state, {task, mode, verify: "All", seed: "All"}); syncFilters(); $("episodes").scrollIntoView(); }}, "Filter gallery →"))));
    }
  }
}

/* ── filters & gallery ── */
const state = {task: "All", mode: "All", verify: "All", seed: "All", succ: false};
const FILTERS = [
  ["fTask", "task", () => ["All", ...M.tasks], o => o],
  ["fMode", "mode", () => ["All", "privileged", "direct"], o => o === "direct" ? "Direct" : "Privileged"],
  ["fVerify", "verify", () => ["All", "verified", "unverified"], o => o === "verified" ? "✓ Replay-verified" : "Not verified"],
];
function syncFilters() {
  for (const [id, key, opts, label] of FILTERS) {
    const box = $(id);
    box.querySelectorAll(".chip").forEach(c => c.remove());
    for (const o of opts()) box.append(h("button", {class: "chip" + (state[key] === o ? " on" : ""), title: key === "task" ? ZH[o] : null,
      onclick: () => { state[key] = o; state.seed = "All"; syncFilters(); }}, o === "All" ? "All" : label(o)));
  }
  const pool = EPS.filter(e => matches(e, false));
  const seeds = [...new Set(pool.map(e => String(e.seed)))].sort((a, b) => (Number(a) - Number(b)) || a.localeCompare(b));
  if (state.seed !== "All" && !seeds.includes(state.seed)) state.seed = "All";
  $("fSeed").replaceChildren(h("option", {value: "All"}, "All"), ...seeds.map(s => h("option", {value: s, selected: s === state.seed}, s)));
  $("fSucc").classList.toggle("on", state.succ);
  renderGrid();
}
function matches(e, withSeed) {
  return (state.task === "All" || e.task === state.task) && (state.mode === "All" || e.mode === state.mode)
    && (state.verify === "All" || (state.verify === "verified") === isVerified(e))
    && (!withSeed || state.seed === "All" || String(e.seed) === state.seed) && (!state.succ || e.success === true);
}
function filtered() { return EPS.filter(e => matches(e, true)); }
function renderGrid() {
  const list = filtered();
  $("count").textContent = `${list.length} of ${EPS.length} episodes`;
  if (!list.length) { $("grid").replaceChildren(h("div", {class: "empty-state", style: "grid-column:1/-1"}, "No episodes match these filters. 没有符合条件的回合。")); return; }
  $("grid").replaceChildren(...list.map(e => {
    const img = e.thumb || e.poster;
    return h("div", {class: "card", onclick: () => openEpisode(e.id), tabindex: "0", onkeydown: ev => { if (ev.key === "Enter") openEpisode(e.id); }},
      h("div", {class: "thumb"},
        img ? h("img", {src: img, loading: "lazy", alt: `${e.task} seed ${e.seed}`}) : h("div", {class: "noimg"}, "no preview"),
        h("div", {class: "play"}, h("i")),
        h("div", {class: "ov"}, modeBadge(e), succBadge(e))),
      h("div", {class: "body"},
        h("div", {class: "t"}, h("span", {}, h("span", {class: "tn"}, e.task), ZH[e.task] ? h("span", {class: "zh"}, ZH[e.task]) : null),
          h("span", {class: "mono dim", style: "font-size:12.5px"}, `seed ${e.seed ?? "—"}`)),
        h("div", {class: "meta"}, h("span", {}, `${e.total_steps} steps`), h("span", {}, `${e.duration_s.toFixed(1)} s`),
          h("span", {}, e.mode === "direct" ? `${e.stats.tool_calls} tool calls` : `${e.stats.stages} stages`),
          h("span", {}, e.video ? "▶ video" : "no video")),
        h("div", {class: "badges"}, verifyBadge(e))));
  }));
}

/* ── timing: video time <-> episode step ── */
function stepAt(e, t) {
  const r = e.render, T = Math.max(1, e.total_steps);
  if (!r || !r.segments || !r.segments.length) {
    const rate = ((r && r.speed) || 1) * e.control_freq;
    return {step: clamp(Math.floor(t * rate), 0, T - 1), ev: -1, final: false};
  }
  const segs = r.segments;
  let seg = segs.find(s => t >= s[0] && t < s[1]);
  if (!seg) seg = t < segs[0][0] ? segs[0] : segs[segs.length - 1];
  const [t0, t1, s0, s1, ev] = seg;
  if (s1 <= s0) return {step: clamp(s0, 0, T - 1), ev: ev >= 0 ? ev : -1, final: ev === -2};
  const k = Math.floor((t - t0) / Math.max(1e-6, t1 - t0) * (s1 - s0));
  return {step: clamp(s0 + k, s0, s1 - 1), ev: -1, final: false};
}
function timeAt(e, step, evIndex) {
  const r = e.render;
  const fps = (r && r.fps) || 20;
  if (r && r.segments && r.segments.length) {
    if (evIndex != null) {
      const hold = r.segments.find(s => s[4] === evIndex);
      if (hold) return hold[0] + 0.5 / fps;
    }
    const seg = r.segments.find(s => s[3] > s[2] && step >= s[2] && step < s[3]);
    if (seg) return seg[0] + (step - seg[2]) * (seg[1] - seg[0]) / (seg[3] - seg[2]) + 0.5 / fps;
    const last = r.segments[r.segments.length - 1];
    return step >= e.total_steps - 1 ? last[0] : 0;
  }
  return step / (((r && r.speed) || 1) * e.control_freq) + 0.5 / fps;
}
function activeEvent(e, step, forced) {
  if (forced != null && forced >= 0 && forced < e.events.length) return forced;
  let running = null, latest = null;
  for (let i = 0; i < e.events.length; i++) {
    const ev = e.events[i];
    if (ev.step_start > step) break;
    latest = i;
    if (ev.step_end > step) running = i;
  }
  return running != null ? running : latest;
}
function segmentsOf(e) {
  const segs = [], order = {};
  e.events.forEach((ev, i) => {
    const stage = ev.stage || ev.tool_name || ev.kind || "event";
    const last = segs[segs.length - 1];
    if (last && last.stage === stage) { last.end = Math.max(last.end, ev.step_end); last.events.push(i); }
    else segs.push({stage, start: ev.step_start, end: ev.step_end, events: [i]});
  });
  segs.forEach(s => { if (!(s.stage in order)) order[s.stage] = Object.keys(order).length; s.color = COLORS[order[s.stage] % COLORS.length]; });
  return segs;
}

/* ── Python highlighting for the script view ── */
const KW = new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "));
function hlPython(line) {
  const re = /(#.*$)|((?:[rRbBfFuU]{1,2})?(?:"{3}|'{3}|"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?))|(\b\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?\b)|([A-Za-z_]\w*)|(\s+)|([\s\S])/g;
  let out = "", m;
  while ((m = re.exec(line))) {
    if (m[1]) out += `<span class="c">${esc(m[1])}</span>`;
    else if (m[2]) out += `<span class="s">${esc(m[2])}</span>`;
    else if (m[3]) out += `<span class="n">${esc(m[3])}</span>`;
    else if (m[4]) {
      const w = m[4], rest = line.slice(re.lastIndex);
      if (w === "True" || w === "False" || w === "None") out += `<span class="k2">${w}</span>`;
      else if (KW.has(w)) out += `<span class="k">${w}</span>`;
      else if (w === "self") out += `<span class="sf">${w}</span>`;
      else if (/^\s*\(/.test(rest)) out += `<span class="f">${w}</span>`;
      else out += esc(w);
    } else out += esc(m[0]);
  }
  return out || " ";
}
function mdLite(text) {
  const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>");
  return String(text || "").split(/\n+/).map(p => p.trim()).filter(Boolean).map(p => {
    if (/^[-*•]\s+/.test(p)) return `<p>• ${inline(p.replace(/^[-*•]\s+/, ""))}</p>`;
    if (/^#+\s+/.test(p)) return `<p><strong>${inline(p.replace(/^#+\s+/, ""))}</strong></p>`;
    return `<p>${inline(p)}</p>`;
  }).join("");
}
function prettyArgs(name, args) {
  let obj = args;
  try { if (typeof args === "string" && /^[\[{]/.test(args.trim())) obj = JSON.parse(args); } catch (_) {}
  if (obj && typeof obj === "object" && !Array.isArray(obj)) {
    const lines = Object.entries(obj).map(([k, v]) => `    <span class="ak">${esc(k)}</span> = ${esc(JSON.stringify(v))},`);
    return `<span class="fn">${esc(name)}</span>(\n${lines.join("\n")}\n)`;
  }
  return `<span class="fn">${esc(name)}</span>(${esc(obj == null ? "" : String(obj))})`;
}
function fbBadges(ev) {
  const fb = ev.feedback || {}, out = [];
  if (fb.pose_reached === true) out.push(h("span", {class: "badge ok"}, "✓ pose reached"));
  else if (fb.pose_reached === false) out.push(h("span", {class: "badge bad"}, "✕ pose missed"));
  else if (ev.call_success === false) out.push(h("span", {class: "badge bad"}, "✕ call failed"));
  else if (ev.call_success === true) out.push(h("span", {class: "badge ok"}, "✓ ok"));
  if (fb.stop_reason) out.push(h("span", {class: "badge warn"}, String(fb.stop_reason).replace(/_/g, " ")));
  if (fb.executed_native_steps != null) out.push(h("span", {class: "badge"}, `+${fb.executed_native_steps} steps`));
  if (fb.native_steps != null) out.push(h("span", {class: "badge"}, `@ step ${fb.native_steps}`));
  if (fb.error) out.push(h("span", {class: "badge bad", title: fb.error}, "error"));
  return out;
}

/* ── theater ── */
const P = {ep: null, partner: null, compare: false, segs: [], lastKey: "", virtualStep: 0, raf: 0, rows: []};
const v1 = $("v1"), v2 = $("v2");
const RATES = [0.5, 1, 1.5, 2];
$("rates").replaceChildren(...RATES.map(r => h("button", {class: "cbtn" + (r === 1 ? " on" : ""), "data-rate": r, onclick: () => setRate(r)}, r + "×")));
function setRate(r) {
  v1.playbackRate = r; v2.playbackRate = r;
  document.querySelectorAll("#rates .cbtn").forEach(b => b.classList.toggle("on", Number(b.dataset.rate) === r));
}
function partnersOf(e) {
  return EPS.filter(o => o.id !== e.id && o.task === e.task)
    .sort((a, b) => (a.mode === e.mode) - (b.mode === e.mode) || (String(a.seed) !== String(e.seed)) - (String(b.seed) !== String(e.seed)) || ((b.video ? 1 : 0) - (a.video ? 1 : 0)));
}
function loadVideo(video, nv, e, tag) {
  tag.textContent = `${modeLong(e).toUpperCase()} · SEED ${e.seed ?? "—"}`;
  tag.style.setProperty("--tag", TAG_DOT[e.mode]);
  video.parentElement.classList.toggle("has-video", !!e.video);
  if (e.video) {
    nv.hidden = true; video.hidden = false;
    if (video.getAttribute("src") !== e.video) { video.src = e.video; }
    video.poster = e.poster || e.thumb || "";
  } else {
    video.removeAttribute("src"); video.load(); video.hidden = true; nv.hidden = false;
    nv.innerHTML = (e.poster || e.thumb) ? `<img src="${esc(e.poster || e.thumb)}" alt="">` : "";
    nv.append(h("div", {style: "position:absolute;bottom:14px;left:0;right:0"}, "Video not rendered — click the timeline to inspect events."));
  }
}
function openEpisode(id, opts = {}) {
  const e = BY_ID[id]; if (!e) return;
  P.ep = e; P.segs = segmentsOf(e); P.lastKey = ""; P.virtualStep = 0;
  document.documentElement.style.setProperty("--accent", ACCENT[e.mode]);
  $("thTitle").replaceChildren(h("span", {}, e.task, ZH[e.task] ? h("span", {class: "zh"}, ZH[e.task]) : null, h("span", {class: "sd"}, `seed ${e.seed ?? "—"}`)));
  $("thBadges").replaceChildren(modeBadge(e), succBadge(e), verifyBadge(e));
  loadVideo(v1, $("nv1"), e, $("tag1"));
  $("dlBtn").hidden = !e.video; if (e.video) $("dlBtn").href = e.video;
  const partners = partnersOf(e);
  $("cmpWrap").hidden = !partners.length; $("cmpBtn").hidden = !partners.length;
  $("cmpSel").replaceChildren(...partners.map(o => h("option", {value: o.id}, `${o.mode === "privileged" ? "Privileged" : "Direct"} · s${o.seed}${o.video ? "" : " (no video)"}`)));
  P.partner = partners[0] || null;
  setCompare(!!opts.compare && !!P.partner);
  buildTrack(); buildEvents(); buildMeta(); buildDetailFrame();
  $("theater").classList.add("open"); document.body.style.overflow = "hidden";
  history.replaceState(null, "", "#ep=" + encodeURIComponent(id));
  setRate(1); update(true);
  cancelAnimationFrame(P.raf); P.raf = requestAnimationFrame(loop);
}
function closeTheater() {
  v1.pause(); v2.pause(); $("theater").classList.remove("open"); document.body.style.overflow = "";
  cancelAnimationFrame(P.raf); history.replaceState(null, "", location.pathname + location.search);
}
function setCompare(on) {
  P.compare = on && !!P.partner;
  $("cmpBtn").classList.toggle("on", P.compare);
  $("videos").classList.toggle("compare", P.compare);
  $("vbox2").hidden = !P.compare;
  if (P.compare) { loadVideo(v2, $("nv2"), P.partner, $("tag2")); v2.playbackRate = v1.playbackRate; try { v2.currentTime = Math.min(v1.currentTime, v2.duration || 1e9); } catch (_) {} if (!v1.paused) v2.play().catch(() => {}); }
  else v2.pause();
}
$("cmpBtn").onclick = () => setCompare(!P.compare);
$("cmpSel").onchange = ev => { P.partner = BY_ID[ev.target.value]; if (P.compare) setCompare(true); };
$("fullBtn").onclick = () => {
  const on = $("videos").classList.toggle("full-mp4");
  $("fullBtn").classList.toggle("on", on);
};
$("closeBtn").onclick = closeTheater;
$("theater").addEventListener("click", ev => { if (ev.target === $("theater")) closeTheater(); });
const fps = () => (P.ep && P.ep.render && P.ep.render.fps) || 20;
function seekTime(t) {
  if (!P.ep) return;
  if (P.ep.video) {
    v1.currentTime = Math.max(0, t);
    if (P.compare && P.partner && P.partner.video) v2.currentTime = Math.min(Math.max(0, t), (v2.duration || 1e9) - 0.01);
  } else P.virtualStep = stepAt(P.ep, t).step;
  update(true);
}
function seekEvent(i) {
  const ev = P.ep.events[i]; if (!ev) return;
  if (P.ep.video) seekTime(timeAt(P.ep, ev.step_start, i));
  else { P.virtualStep = Math.min(ev.step_start, P.ep.total_steps - 1); P.virtualEv = i; update(true); }
}
function togglePlay() {
  if (!P.ep || !P.ep.video) return;
  if (v1.paused) { v1.play().catch(() => {}); if (P.compare && P.partner && P.partner.video) v2.play().catch(() => {}); }
  else { v1.pause(); v2.pause(); }
}
$("playBtn").onclick = togglePlay;
v1.addEventListener("click", togglePlay);
v1.addEventListener("play", () => $("playBtn").textContent = "❚❚ Pause");
v1.addEventListener("pause", () => $("playBtn").textContent = "▶ Play");
v1.addEventListener("ended", () => { $("playBtn").textContent = "↻ Replay"; v2.pause(); });
v1.addEventListener("timeupdate", () => update());
v1.addEventListener("seeked", () => update(true));
function frameStep(d) {
  if (!P.ep) return;
  if (!P.ep.video) { P.virtualStep = clamp(P.virtualStep + d, 0, P.ep.total_steps - 1); P.virtualEv = null; update(true); return; }
  v1.pause(); v2.pause(); seekTime(v1.currentTime + d / fps());
}
$("stepBack").onclick = () => frameStep(-1);
$("stepFwd").onclick = () => frameStep(1);
function jumpEvent(d) {
  const cur = current().active;
  const n = P.ep.events.length; if (!n) return;
  seekEvent(clamp(cur == null ? 0 : cur + d, 0, n - 1));
}
$("prevEv").onclick = () => jumpEvent(-1);
$("nextEv").onclick = () => jumpEvent(1);
document.addEventListener("keydown", ev => {
  if (!$("theater").classList.contains("open")) return;
  if (ev.target.tagName === "SELECT") return;
  if (ev.key === "Escape") closeTheater();
  else if (ev.key === " ") { ev.preventDefault(); togglePlay(); }
  else if (ev.key === "ArrowLeft") { ev.preventDefault(); ev.shiftKey ? jumpEvent(-1) : frameStep(-1); }
  else if (ev.key === "ArrowRight") { ev.preventDefault(); ev.shiftKey ? jumpEvent(1) : frameStep(1); }
});
function current() {
  const e = P.ep;
  if (e.video) {
    const r = stepAt(e, v1.currentTime || 0);
    return {...r, active: activeEvent(e, r.step, r.ev), t: v1.currentTime || 0};
  }
  const forced = P.virtualEv != null ? P.virtualEv : -1;
  return {step: P.virtualStep, ev: forced, final: false, active: activeEvent(e, P.virtualStep, forced), t: timeAt(e, P.virtualStep)};
}
function loop() {
  update();
  if (P.compare && !v1.paused && P.partner && P.partner.video && !v2.paused && Math.abs(v2.currentTime - v1.currentTime) > 0.15 && v1.currentTime < (v2.duration || 0))
    v2.currentTime = v1.currentTime;
  P.raf = requestAnimationFrame(loop);
}

/* stage bar */
function pxOf(step) { return 100 * step / Math.max(1, P.ep.total_steps - 1); }
function buildTrack() {
  const e = P.ep, track = $("track");
  track.replaceChildren(...P.segs.filter(s => s.end > s.start).map(s => h("div", {class: "seg", style: `left:${pxOf(s.start)}%;width:${Math.max(0.3, pxOf(s.end) - pxOf(s.start))}%;background:${s.color}`})));
  const sbar = $("sbar");
  sbar.querySelectorAll(".tick,.succ").forEach(n => n.remove());
  P.segs.slice(1).forEach(s => sbar.append(h("div", {class: "tick", style: `left:${pxOf(s.start)}%`})));
  const ss = e.success_step != null ? e.success_step : null;
  if (ss != null) sbar.append(h("div", {class: "succ", title: `success at step ${ss}`, style: `left:${pxOf(ss)}%`}));
}
function barStep(ev) {
  const rect = $("sbar").getBoundingClientRect();
  return Math.round(clamp((ev.clientX - rect.left) / rect.width, 0, 1) * (P.ep.total_steps - 1));
}
$("sbar").addEventListener("click", ev => {
  const step = barStep(ev);
  if (P.ep.video) seekTime(timeAt(P.ep, step)); else { P.virtualStep = step; P.virtualEv = null; update(true); }
});
$("sbar").addEventListener("mousemove", ev => {
  const step = barStep(ev), tip = $("sbHover");
  const i = activeEvent(P.ep, step, -1);
  const seg = i != null ? P.segs.find(s => s.events.includes(i)) : null;
  tip.style.display = "block"; tip.style.left = `${100 * step / Math.max(1, P.ep.total_steps - 1)}%`;
  tip.textContent = `step ${step}` + (seg ? ` · ${humanize(seg.stage)}` : "");
});
$("sbar").addEventListener("mouseleave", () => $("sbHover").style.display = "none");

/* event list */
function evTitle(e, ev) {
  if (e.mode === "direct") return ev.tool_name ? `${ev.turn != null ? "Turn " + ev.turn + " · " : ""}${ev.tool_name}` : (ev.summary || humanize(ev.stage));
  return humanize(ev.stage);
}
function buildEvents() {
  const e = P.ep, box = $("events");
  const color = i => { const s = P.segs.find(s => s.events.includes(i)); return s ? s.color : "#7A8D82"; };
  P.rows = e.events.map((ev, i) => {
    const zero = ev.step_end <= ev.step_start;
    const detail = e.mode === "direct"
      ? [ev.code ? h("div", {class: "cd"}, ev.code) : null, ev.thought ? h("div", {class: "th"}, ev.thought.replace(/\*\*/g, "")) : null]
      : [ev.code ? h("div", {class: "cd"}, (ev.line_no ? `L${ev.line_no}  ` : "") + ev.code) : null, ev.summary ? h("div", {class: "th"}, ev.summary) : null];
    // Recorded model text is rare when providers encrypt reasoning, so it is the only source marked per row.
    const extras = e.mode === "direct" ? [...fbBadges(ev).slice(0, 2), ev.thought_source === "model" ? srcPill("model") : null] : [];
    return h("div", {class: "ev", onclick: () => seekEvent(i)},
      h("div", {class: "when"}, h("b", {}, zero ? `@ ${ev.step_start}` : `${ev.step_start} → ${ev.step_end}`), `${(ev.step_start / e.control_freq).toFixed(2)} s`),
      h("div", {}, h("div", {class: "ttl"}, h("span", {class: "sw", style: `background:${color(i)}`}), evTitle(e, ev), ...extras), ...detail));
  });
  box.replaceChildren(...(P.rows.length ? P.rows : [h("div", {class: "empty-state"}, "No timeline events recorded.")]));
  $("evCount").textContent = `${e.events.length} events · click to seek`;
}
function buildMeta() {
  const e = P.ep, i = e.hdf5 || {}, v = e.verify || {};
  const cams = Object.entries(i.cameras || {}).map(([k, s]) => `${k} [${s.join("×")}]`).join("\n") || "—";
  const err = verifyErr(v);
  const rows = [
    ["Task", `${e.task}${ZH[e.task] ? " · " + ZH[e.task] : ""}${e.native_task ? " (" + e.native_task + ")" : ""}`],
    ["Env ID", e.env_id || "—"],
    ["Mode", modeLong(e) + (e.model ? ` · ${e.model}` : "")],
    ["Seed", e.seed ?? "—"],
    ["Outcome", e.success === true ? `success${e.success_step != null ? " at step " + e.success_step : ""}` : e.success === false ? "failed" : "—"],
    ["Steps", `${e.total_steps} @ ${e.control_freq} Hz (${e.duration_s.toFixed(2)} s)`],
    ["Actions", i.actions ? `[${i.actions.join("×")}] float32` : "—"],
    ["Cameras", cams],
    ["Objects", (i.objects || []).join(", ") || "—"],
    ["Extras", (i.extras || []).join(", ") || "—"],
    ["HDF5", `${i.file || e.stem} · ${fmtBytes(i.size_bytes)}${i.datasets ? " · " + i.datasets + " datasets" : ""}`],
    ["Schema", i.schema || "—"],
    ["Replay verify", e.verify ? `${v.verified === true ? "✓ verified" : v.verified === false ? "✕ mismatch" : (v.status || "unknown")}${err != null ? " · max joint err " + Number(err).toExponential(2) + " rad" : ""}` : "no report entry"],
    ["Video", e.video ? `${fmtBytes(e.video_bytes)} · ${e.render ? e.render.frames + " frames @ " + e.render.fps + " fps, " + e.render.speed + "×" : "no render sidecar"}` : "not rendered"],
  ];
  if (e.instruction) rows.splice(3, 0, ["Instruction", e.instruction]);
  if (i.inspect_error) rows.push(["Inspect", i.inspect_error]);
  $("meta").replaceChildren(...rows.flatMap(([k, val]) => [h("div", {}, k), h("div", {style: "white-space:pre-line"}, String(val))]));
}
function buildDetailFrame() {
  const e = P.ep;
  if (e.mode === "privileged") {
    const script = e.script && M.scripts[e.script];
    const baseName = script ? String(script.path || "").split("/").pop() : "";
    $("detailHead").replaceChildren("Script", h("span", {class: "zh"}, "同步脚本"),
      h("span", {class: "r mono", title: script ? script.path : ""}, h("span", {id: "lineR"}), baseName ? h("span", {class: "dim"}, baseName) : null));
    const code = h("div", {class: "code", id: "code"});
    (script ? script.lines : []).forEach((line, k) => code.append(h("div", {class: "ln", "data-l": k + 1}, h("span", {class: "no"}, String(k + 1)), h("span", {class: "tx", html: hlPython(line)}))));
    if (!script) code.append(h("div", {class: "ln"}, h("span", {class: "no"}, ""), h("span", {class: "tx"}, "No script source recorded in the timeline.")));
    $("detail").replaceChildren(code);
  } else {
    $("detailHead").replaceChildren(e.model_label || M.model_label, h("span", {class: "zh"}, "规划与调用"),
      h("span", {class: "r mono"}, h("span", {id: "srcPill"}), h("span", {id: "lineR"})));
    $("detail").replaceChildren(h("div", {class: "thought", id: "thought"}), h("div", {class: "fb", id: "fbRow"}), h("div", {class: "call", id: "call"}));
  }
}
function update(force) {
  const e = P.ep; if (!e) return;
  const c = current();
  const key = `${c.step}|${c.active}|${c.final}`;
  const T = e.total_steps;
  $("readout").innerHTML = `Step ${String(c.step + 1).padStart(3, "0")} / ${T} <span class="s">· ${(c.step / e.control_freq).toFixed(2)} s</span>`;
  $("sbHead").style.left = pxOf(c.step) + "%";
  if (!force && key === P.lastKey) return;
  P.lastKey = key;
  P.segs.forEach((s, k) => { const n = $("track").children[P.segs.filter(x => x.end > x.start).indexOf(s)]; if (n) n.classList.toggle("done", s.start <= c.step); });
  P.rows.forEach((row, i) => { row.classList.toggle("active", i === c.active); row.classList.toggle("past", c.active != null && i < c.active); });
  const row = P.rows[c.active];
  if (row) { const box = $("events"); const top = row.offsetTop - box.offsetTop; if (top < box.scrollTop || top + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTo({top: top - 60, behavior: "smooth"}); }
  const ev = c.active != null ? e.events[c.active] : null;
  const seg = c.active != null ? P.segs.find(s => s.events.includes(c.active)) : null;
  const segIdx = seg ? P.segs.indexOf(seg) : -1;
  const succNow = e.success_step != null && c.step >= e.success_step;
  $("nowLbl").textContent = e.mode === "direct" ? "Active turn" : "Active stage";
  $("nowR").textContent = seg ? `${segIdx + 1} / ${P.segs.length}` : "";
  const now = $("now");
  if (!ev) now.replaceChildren(h("div", {class: "st muted"}, "Waiting for the first event…"));
  else {
    const chips = Object.entries(ev.telemetry || {}).slice(0, 6).map(([k, v]) => h("span", {class: "kv"}, `${k} `, h("b", {}, typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(3)) : String(v))));
    now.replaceChildren(...[
      h("div", {class: "st"}, h("span", {class: "sw", style: `background:${seg ? seg.color : "#7A8D82"};width:12px;height:12px;border-radius:50%`}),
        e.mode === "direct" ? evTitle(e, ev) : humanize(ev.stage), succNow ? h("span", {class: "badge ok"}, "✓ success") : null),
      ev.summary ? h("div", {class: "sm"}, ev.summary) : null,
      chips.length ? h("div", {class: "chips"}, chips) : null,
    ].filter(Boolean));
  }
  if (e.mode === "privileged") {
    const code = $("code"); if (!code) return;
    const ran = new Set(e.events.filter(x => x.step_start <= c.step && x.line_no).map(x => x.line_no));
    code.querySelectorAll(".ln").forEach(n => { const l = Number(n.dataset.l); n.classList.toggle("cur", ev && ev.line_no === l); n.classList.toggle("ran", ran.has(l)); });
    $("lineR").textContent = ev && ev.line_no ? `line ${ev.line_no} · ` : "";
    const cur = code.querySelector(".ln.cur");
    if (cur) { const top = cur.offsetTop - code.offsetTop - code.clientHeight / 2 + cur.offsetHeight / 2; code.scrollTo({top, behavior: force ? "auto" : "smooth"}); }
  } else {
    const th = $("thought"); if (!th) return;
    const src = ev && ev.thought ? ev.thought_source : null;
    th.classList.toggle("is-trace", src === "trace");
    th.innerHTML = ev && ev.thought ? mdLite(ev.thought) : `<p class="dim">${ev ? "No reasoning text recorded for this call." : "Model is reading the scene…"}</p>`;
    const pill = srcPill(src);
    $("srcPill").replaceChildren(...(pill ? [pill] : []));
    $("fbRow").replaceChildren(...(ev ? fbBadges(ev) : []));
    $("call").innerHTML = ev && ev.tool_name ? prettyArgs(ev.tool_name, ev.tool_args) : '<span class="dim">no tool call</span>';
    $("lineR").textContent = ev && ev.turn != null ? `turn #${ev.turn}` : "";
  }
}

/* boot */
$("fSucc").addEventListener("click", () => { state.succ = !state.succ; syncFilters(); });
$("fSeed").addEventListener("change", ev => { state.seed = ev.target.value; renderGrid(); });
renderOverview(); renderMatrix(); syncFilters();
const deep = new URLSearchParams(location.hash.slice(1)).get("ep");
if (deep && BY_ID[deep]) openEpisode(deep);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
