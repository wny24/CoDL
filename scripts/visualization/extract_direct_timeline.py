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

Each event's ``thought`` keeps recorded ``ReasoningSummary``/``AssistantText``
verbatim (``thought_source: "model"``). Providers such as CodingPlan encrypt
reasoning, so most calls record none; those events instead carry a factual
planner trace built only from the call arguments and receipt
(``thought_source: "trace"``). ``trace`` is always present on tool calls.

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
                # A turn without new model text must not inherit an earlier turn's text.
                self.turn_thought = ""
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
                # AgentActivity emits an opaque item_id (exec-...) before ToolCall carries
                # the canonical call_id (mcp_...); only alias to an already-registered call
                # so we never create duplicate phantom events.
                tcid = record.get("transport_call_id")
                item_id = record.get("item_id")
                if tcid and str(tcid) in self.alias and item_id:
                    key = self.alias[str(tcid)]
                    self.alias[str(item_id)] = key
                    self.calls[key].ids.add(str(item_id))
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

def _dict_field(output: Any, key: str) -> dict:
    """``output[key]`` as a dict, also when the receipt wraps its payload (e.g. under ``data``)."""
    value = parse_maybe_json(find_key(output, key, depth=2))
    return value if isinstance(value, dict) else {}


def receipt_feedback(output: Any) -> dict[str, Any]:
    output = parse_maybe_json(output)
    feedback: dict[str, Any] = {}
    state = _dict_field(output, "state")
    fb = _dict_field(output, "feedback")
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
                                     ("pose_reached", "position_error_m", "orientation_error_rad",
                                      "position_tolerance_m", "opening_reached", "opening_status",
                                      "target_opening_m", "actual_opening_m") if values.get(k) is not None}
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


# ─── Factual planner traces ──────────────────────────────────────────────────
# Some providers (e.g. CodingPlan) encrypt reasoning, so most calls carry no model
# text. A trace restates only recorded call arguments and receipt values; it never
# infers intent or outcomes the receipt does not report.

ROBOT_LABELS = {"crosseef": ("xArm7 + G2", "G2 gripper")}
SKILL_TOOLS = {"list_skills", "read_skill", "read_robot_resource", "robot_reference"}
GRIPPER_TOOLS = {"grasp", "release", "gripper"}


def _num(value: Any, digits: int = 3) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return f"{value:.{digits}f}"


def _xyz(value: Any) -> str | None:
    value = parse_maybe_json(value)
    if not isinstance(value, list | tuple) or len(value) < 3:
        return None
    parts = [_num(v) for v in value[:3]]
    return f"[{', '.join(parts)}]" if all(p is not None for p in parts) else None


def _xyz_list(points: Any, limit: int = 4) -> str:
    points = points if isinstance(points, list) else []
    texts = [t for t in (_xyz(p) for p in points[:limit]) if t]
    more = len(points) - limit if len(points) > limit else 0
    return "; ".join(texts) + (f" (+{more} more)" if more else "")


def _arm(name: Any) -> str:
    return str(name or "").removesuffix("_arm")


def _cameras_phrase(names: Any) -> str:
    names = [str(n).removesuffix("_camera") for n in names] if isinstance(names, list) else []
    if not names:
        return "scene cameras"
    joined = " & ".join(names) if len(names) == 2 else ", ".join(names)
    return f"{joined} camera" + ("s" if len(names) > 1 else "")


def _targets(args: Any) -> list[dict]:
    """Per-arm targets from the current ``targets`` schema or older ``arms``/``arm`` forms."""
    if not isinstance(args, dict):
        return []
    targets = parse_maybe_json(args.get("targets"))
    if isinstance(targets, list):
        return [t for t in targets if isinstance(t, dict)]
    arms = parse_maybe_json(args.get("arms"))
    if isinstance(arms, dict):
        return [{"arm": k, "pose": v} for k, v in arms.items()]
    if isinstance(arms, list):
        return [{"arm": a} for a in arms if isinstance(a, str)]
    if isinstance(args.get("arm"), str):
        return [{"arm": args["arm"], "pose": args.get("pose")}]
    return []


def _outcome(feedback: dict[str, Any]) -> str | None:
    stop = feedback.get("stop_reason")
    if feedback.get("pose_reached") is True and stop in (None, "pose_reached"):
        return "pose_reached"
    if stop:
        return str(stop)
    if feedback.get("pose_reached") is False:
        return "pose_missed"
    return None


def _per_arm(feedback: dict[str, Any], key: str, digits: int, unit: str) -> str | None:
    values = [(arm, _num(v.get(key), digits)) for arm, v in (feedback.get("arms") or {}).items()]
    values = [(_arm(arm), text) for arm, text in values if text is not None]
    if not values:
        return None
    if len(values) == 1:
        return f"{values[0][1]}{unit}"
    return "/".join(f"{arm}={text}" for arm, text in values) + unit


def _get(output: Any, key: str) -> Any:
    return parse_maybe_json(find_key(output, key, depth=2))


def _trace_capture(args: dict, output: Any) -> str:
    cameras = _get(output, "image_cameras") or _get(output, "cameras") or args.get("cameras")
    snapshot = _get(output, "snapshot_id")
    head = f"Inspecting {_cameras_phrase(cameras)}"
    if snapshot:
        head += f" (snapshot {str(snapshot)[:8]})"
    state = _dict_field(output, "state")
    arms = state.get("arms") if isinstance(state.get("arms"), dict) else {}
    measured = []
    for name, arm in arms.items():
        if not isinstance(arm, dict):
            continue
        cp = arm.get("control_pose")
        pos = cp.get("position") if isinstance(cp, dict) else cp
        part = f"{_arm(name)} TCP {_xyz(pos) or '?'}"
        gap = _num((arm.get("metadata") or {}).get("gripper_opening_m"))
        if gap is not None:
            part += f" gap {gap} m"
        elif (grip := _num(arm.get("gripper"), 2)) is not None:
            part += f" grip={grip}"
        measured.append(part)
    if measured:
        return f"{head}; measured {', '.join(measured)}."
    steps = as_int(state.get("native_steps"))
    return f"{head}" + (f"; state at step {steps}." if steps is not None else ".")


def _trace_locate(args: dict, output: Any) -> str:
    method = args.get("method") or _get(output, "method")
    # Triangulation names its cameras per observation, not as a single camera.
    camera = args.get("camera") or (_get(output, "camera") if method != "triangulate" else None)
    geometry = _dict_field(output, "geometry")
    where = f" in {camera}" if camera else ""
    if method == "pixels":
        count = len(args.get("points") or _get(output, "input_pixels") or [])
        valid = as_int(geometry.get("valid_count"))
        text = f"Projecting {count} image pixel{'s' if count != 1 else ''}{where} via calibrated RGB-D → 3D world coords"
        if valid is not None and valid != count:
            text += f" ({valid}/{count} with valid depth)"
        coords = _xyz_list(geometry.get("points_xyz"))
        return f"{text}: {coords}." if coords else f"{text}."
    if method == "segment":
        query = f"'{args['prompt']}'" if args.get("prompt") else f"point {compact_json(args.get('point'), 40)}"
        text = f"Segmenting {query}{where}"
        if _get(output, "found") is False:
            return f"{text} → not found ({_get(output, 'reason') or 'no match'})."
        details = [f"score={s}" for s in [_num(_get(output, "score"), 2)] if s]
        if (median := _xyz(geometry.get("median_xyz"))):
            details.append(f"median xyz {median}")
        if _get(output, "geometry_valid") is False:
            details.append("geometry flagged invalid")
        return f"{text} → {', '.join(details)}." if details else f"{text}."
    if method == "triangulate":
        batch = _get(output, "points")
        if isinstance(batch, list):
            coords = _xyz_list([(p.get("geometry") or {}).get("point_xyz") for p in batch if isinstance(p, dict)])
            text = f"Triangulating {len(batch)} multi-view correspondence{'s' if len(batch) != 1 else ''}"
        else:
            observations = args.get("observations") or _get(output, "observations") or []
            cams = [o.get("camera") for o in observations if isinstance(o, dict)]
            coords = _xyz(geometry.get("point_xyz")) or ""
            text = f"Triangulating 1 point across {_cameras_phrase(cams)}"
        if _get(output, "table_plane") is not None:
            text += " and fitting the table plane"
        return f"{text} → 3D world coords: {coords}." if coords else f"{text}."
    return f"Localizing with method={method or '?'}{where}."


def _trace_move(args: Any, feedback: dict[str, Any]) -> str:
    args = args if isinstance(args, dict) else {}
    goals = []
    for target in _targets(args):
        xyz = _xyz(target.get("pose") or target.get("position"))
        name = _arm(target.get("arm"))
        goal = f"{name + ' ' if name else ''}TCP to {xyz}" if xyz else f"{name or 'arm'} TCP"
        opening = _num(target.get("gripper_opening_m"))
        if opening is not None:
            goal += f" with gripper {opening} m"
        elif (grip := _num(target.get("gripper"), 2)) is not None:
            goal += f" (grip={grip})"
        goals.append(goal)
    options = []
    if args.get("profile") or "targets" in args:
        options.append(f"profile={args.get('profile') or 'standard'}")
    tolerance = _num(args.get("position_tolerance_m")) or next(
        (_num(v.get("position_tolerance_m")) for v in (feedback.get("arms") or {}).values()
         if v.get("position_tolerance_m") is not None), None)
    if tolerance:
        options.append(f"tol={tolerance}m")
    text = "Commanding " + (" and ".join(goals) if goals else "arm motion")
    if options:
        text += f" ({', '.join(options)})"
    results = [r for r in [_outcome(feedback)] if r]
    if (error := _per_arm(feedback, "position_error_m", 4, "m")):
        results.append(f"pos_err={error}")
    if feedback.get("executed_native_steps") is not None:
        results.append(f"{feedback['executed_native_steps']} steps")
    return f"{text} → {', '.join(results)}." if results else f"{text}."


def _trace_gripper(name: str, args: Any, feedback: dict[str, Any], gripper_label: str) -> str:
    names = [_arm(t.get("arm")) for t in _targets(args)] or [_arm(a) for a in (feedback.get("arms") or {})]
    who = " + ".join(n for n in names if n)
    plural = "s" if len(names) > 1 else ""
    text = f"Adjusting {who + ' ' if who else ''}{gripper_label} opening{plural} ({name})"
    arms = feedback.get("arms") or {}
    parts = []
    for arm, values in arms.items():
        items = []
        if (target := _num(values.get("target_opening_m"))) is not None:
            items.append(f"target={target} m")
        if (actual := _num(values.get("actual_opening_m"))) is not None:
            items.append(f"measured={actual} m")
        status = values.get("opening_status")
        if status:
            items.append(f"opening {status}")
        elif values.get("opening_reached") is not None:
            items.append("opening reached" if values["opening_reached"] else "opening missed")
        if items:
            parts.append((f"{_arm(arm)}: " if len(arms) > 1 else "") + ", ".join(items))
    if not parts and isinstance(args, dict):
        requested = [_num(t.get("opening_m")) for t in _targets(args)]
        requested = [r for r in requested if r is not None]
        if requested:
            parts.append("target=" + "/".join(requested) + " m")
    stop = feedback.get("stop_reason")
    if stop and not any(str(stop) in p for p in parts):
        parts.append(str(stop))
    if feedback.get("executed_native_steps") is not None:
        parts.append(f"{feedback['executed_native_steps']} steps")
    return f"{text} → {'; '.join(parts)}." if parts else f"{text}."


def _trace_skill(name: str, args: dict, output: Any, robot: str | None) -> str:
    purpose = f" for {robot} frame & control conventions" if robot else ""
    if name == "list_skills":
        entries = _get(output, "entries")
        count = f" ({len(entries)} skill files)" if isinstance(entries, list) else ""
        return f"Consulting the skill index{count}{purpose}."
    target = args.get("path") or args.get("name") or args.get("resource") or _get(output, "path")
    label = f"skill {target}" if name == "read_skill" and target else (str(target) if target else "robot resources")
    return f"Consulting {label}{purpose}."


def planner_trace(call: Call, feedback: dict[str, Any], *, robot: str | None = None,
                  gripper_label: str = "gripper", final_message: str | None = None) -> str:
    """One factual sentence restating a call's arguments and receipt."""
    name = call.name or "tool"
    args = call.args if isinstance(call.args, dict) else {}
    output = parse_maybe_json(call.output)
    if name == "capture_scene":
        text = _trace_capture(args, output)
    elif name == "locate":
        text = _trace_locate(args, output)
    elif name == "move":
        text = _trace_move(args, feedback)
    elif name in GRIPPER_TOOLS:
        text = _trace_gripper(name, args, feedback, gripper_label)
    elif name in SKILL_TOOLS:
        text = _trace_skill(name, args, output, robot)
    elif name == "hold":
        steps = feedback.get("executed_native_steps", args.get("steps"))
        text = f"Holding all arms in place for {steps} steps." if steps is not None else "Holding all arms in place."
    elif name == "view_env_state":
        text = f"Reviewing recorded env state (step {args.get('step', -1)})."
    elif name == "finish":
        summary = str(args.get("summary") or final_message or "").strip()
        status = f"status={args['status']}" if args.get("status") else ""
        text = "Completing episode" + (f" ({status})" if status else "") + (f": {summary}" if summary else ".")
    else:
        outcome = _outcome(feedback)
        text = f"Calling {signature(name, call.args)}" + (f" → {outcome}." if outcome else ".")
    error = feedback.get("error") or call.error or (feedback.get("text") if call.success is False else None)
    if error:
        text = f"{text.rstrip('.')} → rejected: {str(error)[:160]}."
    return text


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

    integration = str(result.get("integration") or parser.session.get("integration") or "")
    robot, gripper_label = ROBOT_LABELS.get(integration, (None, "gripper"))
    events: list[dict] = []
    for index, (call, (start, end)) in enumerate(zip(calls, ranges)):
        feedback = receipt_feedback(call.output)
        if call.error and "error" not in feedback:
            feedback["error"] = call.error[:300]
        turn = call.turn or 0
        trace = planner_trace(call, feedback, robot=robot, gripper_label=gripper_label,
                              final_message=result.get("agent_message"))
        events.append({
            "step_start": start,
            "step_end": end,
            "stage": f"turn_{turn:02d}",
            "kind": "tool_call",
            "line_no": None,
            "code": signature(call.name, call.args),
            # Recorded model text stays verbatim; the factual trace fills encrypted-CoT gaps.
            "thought": call.thought or trace,
            "thought_source": "model" if call.thought else "trace",
            "trace": trace,
            # The command half, shown while the motion plays before its receipt is known.
            "trace_command": trace.split(" → ", 1)[0].rstrip("."),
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
            "thought_source": "model", "tool_name": None, "tool_args": "", "summary": "Final agent message", "telemetry": {},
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
            "traced_calls": sum(1 for e in events if e.get("thought_source") == "trace"),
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
          f"{source['thoughts']} thoughts, {source['traced_calls']} traced calls, total_steps={timeline['total_steps']} (steps from {source['step_source']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
