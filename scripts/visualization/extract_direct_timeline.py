#!/usr/bin/env python3
"""Extract a ``codl/timeline/v1`` Direct-agent timeline from a uni-robot-agent run directory.

A run directory written by ``uni_robot_agent`` contains:

* ``trajectory.jsonl`` - one record per event (``EventJsonlSubscriber``):
  ``SessionStart``, ``ReasoningSummary``, ``AssistantText``, ``ToolCallBatch``,
  ``ToolCall``, ``ToolExecution``, ``AgentActivity``, ``ToolResult``,
  ``ErrorEvent`` and ``SessionEnd``. ``ToolResult.output`` carries the
  model-visible receipt with ``state.native_steps`` and
  ``feedback.{pose_reached, stop_reason, executed_native_steps}``.
* ``result.json`` - final record (task, seed, task_success, steps, model).
* ``<trace>/exchange_NNNN/response*.body.gz`` - provider traces, used only as a
  fallback source of reasoning text when the event stream recorded none.

Every tool call becomes one ``tool_call`` event whose ``[step_start, step_end)``
range is derived from the receipt's native step counter, so it aligns with the
HDF5 ``actions`` rows. Calls that consumed no steps (scene captures, rejected
motions) become zero-length events at the current step. Missing or sparse
fields degrade gracefully: without any step counters, events are distributed
over the episode by wall-clock timestamps.

Example::

    python scripts/visualization/extract_direct_timeline.py \\
        --run-dir runs/2026-12-10_LiftTray_seed3 --hdf5 data/LiftTray_direct_seed3.hdf5
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA = "codl/timeline/v1"
DEFAULT_MODEL_LABEL = "GPT-6.2 Astra"
THOUGHT_TYPES = {"ReasoningSummary", "AssistantText"}
TOOL_REGISTRATION_TYPES = {"ToolCallBatch", "ToolCall", "ToolExecution", "AgentActivity"}


# ─── Generic helpers ─────────────────────────────────────────────────────────

def canonical_task(name: str | None) -> str:
    text = str(name or "")
    lowered = text.lower()
    for task, needles in (("CanSortDual", ("cansort", "can_sort")), ("Handover", ("handover",)),
                          ("LaptopCleanup", ("laptop",)), ("LiftTray", ("lifttray", "lift_tray", "tray"))):
        if any(n in lowered for n in needles):
            return task
    return re.sub(r"-v\d+$", "", text).removeprefix("Bimanual") or "Episode"


def as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if math.isfinite(number) else None


def round_floats(value: Any, digits: int = 4) -> Any:
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else str(value)
    if isinstance(value, list | tuple):
        return [round_floats(v, digits) for v in value]
    if isinstance(value, dict):
        return {str(k): round_floats(v, digits) for k, v in value.items()}
    return value


def compact_json(value: Any, limit: int = 4000) -> str:
    try:
        text = json.dumps(round_floats(value), ensure_ascii=False, separators=(", ", ": "))
    except (TypeError, ValueError):
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def parse_maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "{[":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def find_key(obj: Any, key: str, depth: int = 4) -> Any:
    """Breadth-first search for ``key`` in nested dicts/lists; first non-None wins."""
    frontier = [obj]
    for _ in range(depth + 1):
        following = []
        for node in frontier:
            node = parse_maybe_json(node)
            if isinstance(node, dict):
                if node.get(key) is not None:
                    return node[key]
                following.extend(v for v in node.values() if isinstance(v, dict | list | str))
            elif isinstance(node, list):
                following.extend(v for v in node[:32] if isinstance(v, dict | list))
        frontier = following
        if not frontier:
            break
    return None


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"[extract] warning: {path.name}:{number} is not valid JSON; skipped", file=sys.stderr)
                continue
            if isinstance(record, dict):
                yield record


def load_json(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"[extract] warning: cannot read {path}: {error}", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


def sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.with_suffix("").name + suffix)


# ─── Exchange-trace fallback ─────────────────────────────────────────────────

def _response_objects(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        return [data] if isinstance(data, dict) else []
    except json.JSONDecodeError:
        pass
    objects = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                try:
                    item = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    objects.append(item)
    return objects


def _items_from_response(objects: list[dict]) -> list[dict]:
    """Normalize Responses / Chat Completions / Messages payloads into ordered items."""
    items: list[dict] = []
    completed = [o.get("response") for o in objects if o.get("type") == "response.completed"]
    done = [o.get("item") for o in objects if o.get("type") == "response.output_item.done"]
    sources: list[Any] = []
    if completed and isinstance(completed[-1], dict):
        sources = completed[-1].get("output") or []
    elif done:
        sources = done
    else:
        for obj in objects:
            if isinstance(obj.get("output"), list):
                sources.extend(obj["output"])
            for choice in obj.get("choices") or []:
                message = choice.get("message") or {}
                if message.get("reasoning_content"):
                    items.append({"kind": "thought", "text": message["reasoning_content"]})
                if message.get("content"):
                    items.append({"kind": "thought", "text": message["content"]})
                for call in message.get("tool_calls") or []:
                    items.append({"kind": "call", "call_id": call.get("id")})
            if isinstance(obj.get("content"), list):
                sources.extend(obj["content"])
    for item in sources:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "reasoning":
            texts = [s.get("text", "") for s in item.get("summary") or [] if isinstance(s, dict)]
            texts += [c.get("text", "") for c in item.get("content") or [] if isinstance(c, dict)]
            items.append({"kind": "thought", "text": "\n".join(t for t in texts if t)})
        elif kind == "message":
            texts = [c.get("text", "") for c in item.get("content") or [] if isinstance(c, dict)]
            items.append({"kind": "thought", "text": "\n".join(t for t in texts if t)})
        elif kind in ("function_call", "custom_tool_call", "tool_use"):
            items.append({"kind": "call", "call_id": item.get("call_id") or item.get("id")})
        elif kind == "thinking":
            items.append({"kind": "thought", "text": item.get("thinking", "")})
        elif kind == "text":
            items.append({"kind": "thought", "text": item.get("text", "")})
    return items


def exchange_thoughts(run_dir: Path) -> dict[str, str]:
    """Map provider call IDs to the reasoning text emitted before them."""
    mapping: dict[str, str] = {}
    directories = sorted({p for p in run_dir.rglob("exchange_*") if p.is_dir()}, key=lambda p: p.name)
    for directory in directories:
        candidates = sorted(directory.glob("response*.body.gz"), key=lambda p: ("training" not in p.name, p.name))
        for path in candidates:
            try:
                raw = gzip.decompress(path.read_bytes())
            except (OSError, EOFError):
                continue
            pending: list[str] = []
            items = _items_from_response(_response_objects(raw))
            for item in items:
                if item["kind"] == "thought" and item.get("text", "").strip():
                    pending.append(item["text"].strip())
                elif item["kind"] == "call" and item.get("call_id"):
                    if pending:
                        mapping[str(item["call_id"])] = "\n\n".join(pending)
                        pending = []
            if items:
                break
    return mapping


# ─── Event-stream reconstruction ─────────────────────────────────────────────

@dataclass
class Call:
    key: str
    name: str = ""
    args: Any = None
    thought: str = ""
    turn: int | None = None
    batch_id: str = ""
    order: int = 0
    called_at: float | None = None
    result_at: float | None = None
    result_order: int | None = None
    output: Any = None
    success: bool | None = None
    error: str = ""
    ids: set[str] = field(default_factory=set)


class StreamParser:
    """Rebuild tool calls, their reasoning and receipts from trajectory records."""

    def __init__(self) -> None:
        self.calls: dict[str, Call] = {}
        self.alias: dict[str, str] = {}
        self.pending: list[str] = []
        self.turn_thought: str = ""
        self.turn = 0
        self.after_result = True
        self.final_thoughts: list[str] = []
        self.session: dict[str, Any] = {}
        self.errors: list[str] = []
        self.thought_count = 0
        self._order = 0

    # identity
    def _resolve(self, *ids: Any) -> str | None:
        for value in ids:
            if value and str(value) in self.alias:
                return self.alias[str(value)]
        return None

    def _register(self, ids: Iterable[Any], name: str = "", args: Any = None, timestamp: float | None = None,
                  turn: Any = None, batch_id: str = "") -> Call:
        ids = [str(v) for v in ids if v]
        key = self._resolve(*ids)
        if key is None:
            if self.after_result or self.turn == 0:
                self.turn += 1
                self.after_result = False
            key = ids[0] if ids else f"anonymous_{self._order}"
            thought = "\n\n".join(self.pending) if self.pending else self.turn_thought
            if self.pending:
                self.turn_thought = thought
                self.pending = []
            explicit_turn = as_int(turn)
            self.calls[key] = Call(key=key, thought=thought, order=self._order, called_at=timestamp,
                                   turn=explicit_turn if explicit_turn else self.turn)
            self._order += 1
        call = self.calls[key]
        for value in ids:
            self.alias[value] = key
            call.ids.add(value)
        if name and not call.name:
            call.name = name
        if args not in (None, {}, "") and call.args in (None, {}, ""):
            call.args = parse_maybe_json(args)
        if batch_id and not call.batch_id:
            call.batch_id = batch_id
        if timestamp is not None and call.called_at is None:
            call.called_at = timestamp
        return call

    def _thought(self, text: Any) -> None:
        text = str(text or "").strip()
        if not text:
            return
        self.thought_count += 1
        if self.after_result and self.turn > 0:
            self.turn += 1
            self.after_result = False
            self.turn_thought = ""
        if not self.pending or self.pending[-1] != text:
            self.pending.append(text)

    def feed(self, index: int, record: dict) -> None:
        kind = record.get("type")
        timestamp = record.get("timestamp", record.get("timestamp_unix_s"))
        if kind in ("SessionStart", "AgentRunStarted", "SessionOpened"):
            for key in ("model", "integration", "task", "instruction", "agent_backend"):
                if record.get(key):
                    self.session.setdefault(key, record[key])
        elif kind in ("SessionEnd", "AgentRunFinished", "SessionClosed"):
            for key in ("task_success", "steps", "turns", "tool_calls", "message"):
                if record.get(key) is not None:
                    self.session[f"end_{key}"] = record[key]
        elif kind in THOUGHT_TYPES:
            self._thought(record.get("text"))
        elif kind == "AgentActivity":
            activity = record.get("kind")
            if activity in ("message", "reasoning") and record.get("text"):
                self._thought(record.get("text"))
            elif activity == "tool_batch":
                for spec in record.get("tool_calls") or []:
                    if isinstance(spec, dict):
                        self._register([spec.get("call_id"), spec.get("id")], spec.get("name", ""),
                                       spec.get("arguments"), timestamp, batch_id=record.get("exchange_id", ""))
            elif activity in ("tool_started", "tool_completed", "tool_failed"):
                ids = [record.get("item_id"), record.get("transport_call_id")]
                if any(ids):
                    names = record.get("tool_names") or [""]
                    self._register(ids, names[0] if names else "", None, timestamp)
        elif kind == "ToolCallBatch":
            for spec in record.get("tool_calls") or []:
                if isinstance(spec, dict):
                    self._register([spec.get("call_id"), spec.get("id")], spec.get("name", ""),
                                   spec.get("arguments"), timestamp, batch_id=record.get("batch_id", ""))
        elif kind == "ToolCall":
            self._register([record.get("call_id"), record.get("execution_id")], record.get("tool_name", ""),
                           record.get("arguments"), timestamp, record.get("turn"), record.get("batch_id", ""))
        elif kind == "ToolExecution":
            call = self._register([record.get("call_id"), record.get("execution_id")], record.get("tool_name", ""),
                                  record.get("arguments"), timestamp, batch_id=record.get("batch_id", ""))
            if record.get("phase") == "finished" and record.get("success") is False and record.get("error"):
                call.error = call.error or str(record["error"])
        elif kind == "ToolResult":
            ids = [record.get("call_id"), record.get("execution_id")]
            if not any(ids):
                ids = [f"result_{index}"]
            call = self._register(ids, record.get("tool_name", ""), record.get("arguments"), timestamp,
                                  record.get("turn"), record.get("batch_id", ""))
            output = parse_maybe_json(record.get("output"))
            # Background mode can acknowledge a call before the receipt arrives; keep
            # the result that carries step evidence, otherwise the latest one.
            has_steps = find_key(output, "native_steps") is not None or find_key(output, "executed_native_steps") is not None
            had_steps = call.output is not None and (find_key(call.output, "native_steps") is not None or
                                                     find_key(call.output, "executed_native_steps") is not None)
            if call.output is None or has_steps or not had_steps:
                call.output = output
                call.result_at = timestamp
                call.result_order = index
                call.success = record.get("success") if isinstance(record.get("success"), bool) else call.success
            self.after_result = True
        elif kind == "ErrorEvent":
            if record.get("message"):
                self.errors.append(str(record["message"]))

    def finish(self) -> None:
        if self.pending:
            self.final_thoughts = list(self.pending)
            self.pending = []


# ─── Timeline assembly ───────────────────────────────────────────────────────

def receipt_feedback(output: Any) -> dict[str, Any]:
    output = parse_maybe_json(output)
    feedback: dict[str, Any] = {}
    state = output.get("state") if isinstance(output, dict) and isinstance(output.get("state"), dict) else {}
    fb = output.get("feedback") if isinstance(output, dict) and isinstance(output.get("feedback"), dict) else {}
    native = as_int(state.get("native_steps"))
    if native is None:
        native = as_int(find_key(output, "native_steps"))
    executed = as_int(fb.get("executed_native_steps"))
    if executed is None:
        executed = as_int(find_key(output, "executed_native_steps"))
    for key, value in (("native_steps", native), ("executed_native_steps", executed)):
        if value is not None:
            feedback[key] = value
    for key in ("pose_reached", "targets_reached", "stop_reason", "no_execution", "call_ok", "error",
                "remaining_steps", "ended", "artifact_error"):
        value = fb.get(key) if key in fb else find_key(output, key, depth=3)
        if value is not None and not isinstance(value, dict | list):
            feedback[key] = value if not isinstance(value, str) else value[:300]
    arms = fb.get("arms") if isinstance(fb.get("arms"), dict) else None
    if arms:
        per_arm = {}
        for arm, values in arms.items():
            if isinstance(values, dict):
                per_arm[str(arm)] = {k: round_floats(values[k]) for k in
                                     ("pose_reached", "position_error_m", "orientation_error_rad", "opening_status",
                                      "actual_opening_m") if values.get(k) is not None}
        if per_arm:
            feedback["arms"] = per_arm
    if isinstance(output, str) and output.strip():
        feedback.setdefault("text", output.strip()[:300])
    return feedback


def signature(name: str, args: Any) -> str:
    if isinstance(args, dict):
        inner = ", ".join(f"{k}={compact_json(v, 80)}" for k, v in args.items())
    elif args in (None, "", {}):
        inner = ""
    else:
        inner = compact_json(args, 160)
    text = f"{name or 'tool'}({inner})"
    return text if len(text) <= 400 else text[:399] + "…"


def summarize(call: Call, feedback: dict[str, Any], steps: int) -> str:
    target = ""
    if isinstance(call.args, dict):
        arm = call.args.get("arm") or call.args.get("arms")
        if isinstance(arm, str):
            target = f" {arm}"
        elif isinstance(arm, dict | list):
            target = " " + "+".join(map(str, list(arm)[:3]))
    parts = [f"{call.name or 'tool'}{target}"]
    if feedback.get("pose_reached") is True:
        parts.append("pose reached")
    elif feedback.get("pose_reached") is False:
        parts.append("pose missed")
    if feedback.get("stop_reason") and feedback.get("stop_reason") != "pose_reached":
        parts.append(str(feedback["stop_reason"]).replace("_", " "))
    if call.success is False or feedback.get("error"):
        parts.append("error: " + str(feedback.get("error") or call.error or "call failed")[:80])
    parts.append(f"{steps} steps" if steps else "no motion")
    return " · ".join(parts)


def telemetry_of(feedback: dict[str, Any]) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    for key in ("executed_native_steps", "native_steps", "remaining_steps"):
        if feedback.get(key) is not None:
            telemetry[key] = feedback[key]
    for arm, values in (feedback.get("arms") or {}).items():
        if values.get("position_error_m") is not None:
            telemetry[f"{arm}_pos_err_m"] = values["position_error_m"]
    return telemetry


def assign_steps(calls: list[Call], total_steps: int | None) -> tuple[list[tuple[int, int]], int, str]:
    """Return ``[(start, end)]`` aligned with native steps and the step source used."""
    ranges: list[tuple[float, float]] = []
    cursor = 0
    evidence = False
    for call in calls:
        feedback = receipt_feedback(call.output)
        native = feedback.get("native_steps")
        executed = feedback.get("executed_native_steps")
        if native is not None:
            evidence = True
            start = native - executed if executed is not None else cursor
            start = max(0, min(start, native))
            end = native
            if start < cursor <= end:
                start = cursor
            cursor = max(cursor, end)
        elif executed is not None:
            evidence = True
            start, end = cursor, cursor + max(0, executed)
            cursor = end
        else:
            start = end = cursor
        ranges.append((start, end))
    max_step = max([end for _, end in ranges] + [0])
    source = "receipts"
    if evidence and total_steps and max_step > total_steps:
        scale = total_steps / max_step
        ranges = [(s * scale, e * scale) for s, e in ranges]
        source = "receipts_scaled"
    elif not evidence and total_steps:
        times = [(c.called_at, c.result_at if c.result_at is not None else c.called_at) for c in calls]
        known = [t for pair in times for t in pair if t is not None]
        if len(known) >= 2 and max(known) > min(known):
            t0, t1 = min(known), max(known)
            ranges = [((a - t0) / (t1 - t0) * total_steps if a is not None else 0.0,
                       (b - t0) / (t1 - t0) * total_steps if b is not None else 0.0) for a, b in times]
            source = "wall_clock"
        else:
            n = max(1, len(calls))
            ranges = [(i * total_steps / n, (i + 1) * total_steps / n) for i in range(len(calls))]
            source = "uniform"
    final: list[tuple[int, int]] = []
    previous = 0
    for start, end in ranges:
        s = max(previous if source in ("wall_clock", "uniform") else 0, int(round(start)))
        e = max(s, int(round(end)))
        if total_steps:
            s, e = min(s, total_steps), min(e, total_steps)
        final.append((s, e))
        previous = s
    return final, max_step, source


def find_run_files(run_dir: Path) -> tuple[Path | None, Path | None]:
    trajectory = run_dir / "trajectory.jsonl"
    if not trajectory.is_file():
        found = sorted(run_dir.rglob("trajectory.jsonl"))
        trajectory = found[0] if found else None
    result = (trajectory.parent if trajectory else run_dir) / "result.json"
    if not result.is_file():
        found = sorted(run_dir.rglob("result.json"))
        result = found[0] if found else None
    return trajectory, result


def hdf5_total_steps(path: Path) -> int | None:
    try:
        import h5py
    except ImportError:
        return None
    try:
        with h5py.File(path, "r") as handle:
            name = "traj_0" if "traj_0" in handle else next((k for k in handle if k.startswith("traj")), None)
            if name is None:
                return None
            group = handle[name]
            for key in ("actions", "success"):
                if key in group:
                    return int(group[key].shape[0])
    except OSError as error:
        print(f"[extract] warning: cannot read {path}: {error}", file=sys.stderr)
    return None


def extract_timeline(run_dir: Path, *, hdf5: Path | None = None, metadata: Path | None = None,
                     total_steps: int | None = None, control_freq: float | None = None, task: str | None = None,
                     seed: Any = None, model_label: str | None = None) -> dict:
    run_dir = Path(run_dir)
    trajectory, result_path = find_run_files(run_dir)
    result = load_json(result_path)
    meta = load_json(metadata or (sibling(hdf5, ".metadata.json") if hdf5 else None))
    episodes = meta.get("episodes")
    episode0 = episodes[0] if isinstance(episodes, list) and episodes and isinstance(episodes[0], dict) else {}

    parser = StreamParser()
    records = 0
    if trajectory is not None:
        for index, record in enumerate(read_jsonl(trajectory)):
            parser.feed(index, record)
            records += 1
    else:
        print(f"[extract] warning: no trajectory.jsonl under {run_dir}", file=sys.stderr)
    parser.finish()

    if parser.thought_count == 0:
        fallback = exchange_thoughts(run_dir)
        for call in parser.calls.values():
            for identity in call.ids | {call.key}:
                if identity in fallback:
                    call.thought = fallback[identity]
                    break

    calls = sorted(parser.calls.values(), key=lambda c: (c.result_order is None, c.result_order or 0, c.order))
    if total_steps is None and hdf5 is not None:
        total_steps = hdf5_total_steps(hdf5)
    if total_steps is None:
        total_steps = as_int(episode0.get("elapsed_steps")) or as_int(result.get("steps")) or \
            as_int(parser.session.get("end_steps"))
    ranges, max_native, step_source = assign_steps(calls, total_steps)
    if not total_steps:
        total_steps = max([end for _, end in ranges] + [max_native, 1])

    events: list[dict] = []
    for index, (call, (start, end)) in enumerate(zip(calls, ranges)):
        feedback = receipt_feedback(call.output)
        if call.error and "error" not in feedback:
            feedback["error"] = call.error[:300]
        turn = call.turn or 0
        events.append({
            "step_start": start,
            "step_end": end,
            "stage": f"turn_{turn:02d}",
            "kind": "tool_call",
            "line_no": None,
            "code": signature(call.name, call.args),
            "thought": call.thought,
            "tool_name": call.name or "tool",
            "tool_args": compact_json(call.args if call.args is not None else {}),
            "summary": summarize(call, feedback, end - start),
            "telemetry": telemetry_of(feedback),
            "feedback": feedback,
            "call_success": call.success,
            "turn": turn,
            "call_index": index + 1,
            "call_id": call.key,
        })
    if parser.final_thoughts:
        # The trailing thoughts already opened a new turn in the parser.
        final_turn = max(1, parser.turn)
        events.append({
            "step_start": total_steps, "step_end": total_steps, "stage": f"turn_{final_turn:02d}",
            "kind": "agent_thought", "line_no": None, "code": "", "thought": "\n\n".join(parser.final_thoughts),
            "tool_name": None, "tool_args": "", "summary": "Final agent message", "telemetry": {},
            "turn": final_turn,
        })

    env_id = str((meta.get("env_info") or {}).get("env_id") or "")
    task_name = task or result.get("task") or result.get("task_id") or env_id or parser.session.get("task")
    success = result.get("task_success")
    if success is None:
        success = parser.session.get("end_task_success", episode0.get("success"))
    if seed is None:
        seed = result.get("seed", (episode0.get("reset_kwargs") or {}).get("seed"))
    model_id = result.get("model") or parser.session.get("model")
    return {
        "schema": SCHEMA,
        "mode": "direct",
        "task": canonical_task(task_name) if task_name else (canonical_task(env_id) if env_id else "Episode"),
        "native_task": re.sub(r"-v\d+$", "", env_id) if env_id else (result.get("task_id") or ""),
        "seed": seed,
        "control_freq": float(control_freq or (meta.get("env_info") or {}).get("control_freq") or 20.0),
        "success": success,
        "total_steps": int(total_steps),
        "script_path": None,
        "script_source": [],
        "model": model_id,
        "model_label": model_label or DEFAULT_MODEL_LABEL,
        "instruction": result.get("instruction") or parser.session.get("instruction") or parser.session.get("task"),
        "events": events,
        "source": {
            "run_dir": str(run_dir),
            "trajectory": str(trajectory) if trajectory else None,
            "records": records,
            "tool_calls": len(calls),
            "thoughts": parser.thought_count,
            "step_source": step_source,
            "max_native_steps": max_native,
            "errors": parser.errors[:20],
        },
    }


def write_timeline(timeline: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="uni-robot-agent run/session directory")
    parser.add_argument("--hdf5", type=Path, help="Matching episode HDF5 (sets total_steps and output path)")
    parser.add_argument("--metadata", type=Path, help="Override <stem>.metadata.json")
    parser.add_argument("--output", type=Path, help="Output timeline (default <hdf5 stem>.timeline.json)")
    parser.add_argument("--total-steps", type=int, help="Override the episode step count")
    parser.add_argument("--control-freq", type=float, help="Override the control frequency (Hz)")
    parser.add_argument("--task", help="Override the task name")
    parser.add_argument("--seed", type=int, help="Override the seed")
    parser.add_argument("--model-label", default=None, help=f"Display label (default {DEFAULT_MODEL_LABEL!r})")
    args = parser.parse_args(argv)

    if not args.run_dir.is_dir():
        parser.error(f"run directory not found: {args.run_dir}")
    timeline = extract_timeline(args.run_dir, hdf5=args.hdf5, metadata=args.metadata, total_steps=args.total_steps,
                                control_freq=args.control_freq, task=args.task, seed=args.seed,
                                model_label=args.model_label)
    output = args.output or (sibling(args.hdf5, ".timeline.json") if args.hdf5 else args.run_dir / "timeline.json")
    write_timeline(timeline, output)
    source = timeline["source"]
    print(f"[extract] wrote {output}: {len(timeline['events'])} events, {source['tool_calls']} tool calls, "
          f"{source['thoughts']} thoughts, total_steps={timeline['total_steps']} (steps from {source['step_source']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
