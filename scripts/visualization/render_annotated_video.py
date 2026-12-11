#!/usr/bin/env python3
"""Render a CoDL trajectory episode as an annotated, synchronized 1600x900 MP4.

The video composes the HDF5 camera streams (base + both wrists) with a
mode-adaptive side panel:

* ``privileged`` timelines show the collection script with the currently
  executing line highlighted, the active stage and live privileged readouts.
* ``direct`` timelines show the model's reasoning, the active tool call, its
  execution progress and the feedback of recent calls.

Inputs follow ``cross_eef_sim/trajectory/v1`` HDF5 files with sibling
``<stem>.metadata.json`` and ``<stem>.timeline.json`` (``codl/timeline/v1``).
Frames are composed with Pillow and piped as raw RGB into ffmpeg (H.264,
yuv420p, faststart). A ``<output>.render.json`` sidecar records the
video-time -> episode-step mapping used by ``build_showcase_page.py``.

Examples::

    python scripts/visualization/render_annotated_video.py \\
        --hdf5 data/CanSortDual_seed0.hdf5 --output videos/CanSortDual_seed0.mp4 \\
        --preview-frame videos/CanSortDual_seed0.preview.png

    python scripts/visualization/render_annotated_video.py --self-test /tmp/codl_showcase_selftest
"""

from __future__ import annotations

import argparse
import json
import keyword
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─── Layout & palette ────────────────────────────────────────────────────────

WIDTH, HEIGHT = 1600, 900
HEADER_H = 64

BASE_BOX = (16, 80, 928, 512)
WRIST_L_BOX = (16, 524, 466, 756)
WRIST_R_BOX = (478, 524, 928, 756)
TELE_BOX = (16, 768, 928, 884)

STAGE_BOX = (944, 80, 1584, 224)
CODE_BOX = (944, 236, 1584, 740)
HIST_BOX = (944, 752, 1584, 884)

TURN_BOX = (944, 80, 1584, 200)
THINK_BOX = (944, 212, 1584, 560)
TOOL_BOX = (944, 572, 1584, 884)

BG = (14, 17, 23)
HEADER_BG = (17, 21, 29)
PANEL = (21, 25, 34)
PANEL_DARK = (12, 15, 21)
BORDER = (36, 43, 56)
TRACK = (31, 37, 49)
TEXT = (230, 234, 242)
SOFT = (196, 203, 216)
MUTED = (139, 148, 165)
DIM = (88, 97, 114)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
GREEN = (34, 197, 94)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
LEFT_ARM = (129, 140, 248)
RIGHT_ARM = (251, 146, 60)

STAGE_COLORS = [
    (56, 189, 248), (52, 211, 153), (167, 139, 250), (251, 191, 36),
    (244, 114, 182), (45, 212, 191), (129, 140, 248), (251, 146, 60),
]

SYNTAX = {
    "keyword": (198, 120, 221), "const": (209, 154, 102), "number": (209, 154, 102),
    "string": (152, 195, 121), "comment": (106, 115, 134), "call": (97, 175, 239),
    "defname": (97, 175, 239), "builtin": (86, 182, 194), "self": (224, 108, 117),
    "type": (229, 192, 123), "decorator": (229, 192, 123), "op": (150, 160, 178),
    "name": (204, 210, 222), "space": (204, 210, 222),
}

CAMERAS = (
    ("base_camera", "BASE CAMERA", BASE_BOX),
    ("left_wrist_camera", "LEFT WRIST", WRIST_L_BOX),
    ("right_wrist_camera", "RIGHT WRIST", WRIST_R_BOX),
)

DEFAULT_MODEL_LABEL = "GPT-6.2 Astra"
# Short per-turn freeze: Direct episodes can issue 60+ calls, each of which may hold.
DIRECT_THINK_HOLD_S = 0.35


# ─── Small helpers ───────────────────────────────────────────────────────────

def lerp(a: tuple, b: tuple, t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))  # type: ignore[return-value]


def pulse(frame_idx: int, period: float = 24.0) -> float:
    return 0.5 + 0.5 * math.sin(2 * math.pi * frame_idx / period)


def as_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def humanize(stage: str | None) -> str:
    if not stage:
        return "—"
    words = re.split(r"[_\-\s]+", str(stage).strip())
    return " ".join(w if w.isupper() else w[:1].upper() + w[1:] for w in words if w)


def canonical_task(name: str | None) -> str:
    text = str(name or "")
    lowered = text.lower()
    for task, needles in (("CanSortDual", ("cansort", "can_sort")), ("Handover", ("handover",)),
                          ("LaptopCleanup", ("laptop",)), ("LiftTray", ("lifttray", "lift_tray", "tray"))):
        if any(n in lowered for n in needles):
            return task
    text = re.sub(r"-v\d+$", "", text)
    return text.removeprefix("Bimanual") or "Episode"


def sibling(path: Path, suffix: str) -> Path:
    """``data/ep.hdf5`` + ``.timeline.json`` -> ``data/ep.timeline.json``."""
    return path.with_name(path.with_suffix("").name + suffix)


def load_json(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"[render] warning: cannot read {path}: {error}", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


def normalize_events(events: Any, total_steps: int) -> list[dict]:
    """Clamp event ranges into [0, total_steps] and stable-sort by start step.

    ``build_showcase_page.py`` applies the identical rule so event indices in the
    render sidecar refer to the same events on the page.
    """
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


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not math.isfinite(v):
            return str(v)
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:.1f}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_value(v) for v in value[:6]) + (", …" if len(value) > 6 else "") + "]"
    return str(value)


def parse_args_obj(tool_args: Any) -> Any:
    if isinstance(tool_args, str):
        text = tool_args.strip()
        if text[:1] in "{[":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return tool_args
    return tool_args


def short_signature(name: str | None, tool_args: Any, limit: int = 2) -> str:
    args = parse_args_obj(tool_args)
    name = name or "tool"
    if isinstance(args, dict) and args:
        parts = []
        for key, value in list(args.items())[:limit]:
            if isinstance(value, (dict, list)):
                value = "…"
            elif isinstance(value, str):
                value = f'"{value}"' if len(value) <= 14 else f'"{value[:12]}…"'
            else:
                value = format_value(value)
            parts.append(f"{key}={value}")
        more = ", …" if len(args) > limit else ""
        return f"{name}({', '.join(parts)}{more})"
    return f"{name}()"


# ─── Fonts ───────────────────────────────────────────────────────────────────

FONT_DIRS = [
    "/System/Library/Fonts", "/Library/Fonts", str(Path.home() / "Library/Fonts"),
    "/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
    str(Path.home() / ".local/share/fonts"), "C:/Windows/Fonts",
]

FONT_CANDIDATES = {
    "sans": ["HelveticaNeue.ttc", "Helvetica.ttc", "Inter-Regular.ttf", "Inter-Regular.otf", "Arial.ttf",
             "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf", "arial.ttf"],
    "bold": ["HelveticaNeue.ttc", "Helvetica.ttc", "Inter-Bold.ttf", "Inter-SemiBold.ttf", "Arial Bold.ttf",
             "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf", "arialbd.ttf"],
    "mono": ["Menlo.ttc", "SFNSMono.ttf", "SF-Mono-Regular.otf", "JetBrainsMono-Regular.ttf", "Monaco.ttf",
             "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "UbuntuMono-R.ttf",
             "NotoSansMono-Regular.ttf", "consola.ttf"],
    "mono_bold": ["Menlo.ttc", "SF-Mono-Bold.otf", "SF-Mono-Semibold.otf", "JetBrainsMono-Bold.ttf",
                  "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "NotoSansMono-Bold.ttf", "consolab.ttf"],
    "cjk": ["PingFang.ttc", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc", "NotoSansCJK-Regular.ttc",
            "NotoSansCJKsc-Regular.otf", "NotoSansSC-Regular.otf", "wqy-microhei.ttc", "msyh.ttc"],
}

# Private-use code point no text face maps; it renders as the font's .notdef glyph.
_NOTDEF_PROBE = "\U0010fffd"
GLYPH_FALLBACKS = {
    "→": "->", "←": "<-", "≈": "~", "×": "x", "…": "...", "–": "-", "—": "-", "‘": "'", "’": "'",
    "“": '"', "”": '"', "≤": "<=", "≥": ">=", "±": "+/-", "°": " deg", "•": "-", "·": "|",
}

_CJK_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")


def _index_font_files() -> dict[str, str]:
    found: dict[str, str] = {}
    for root in FONT_DIRS:
        if not os.path.isdir(root):
            continue
        for directory, _, files in os.walk(root):
            for name in files:
                if name.lower().endswith((".ttf", ".ttc", ".otf")):
                    found.setdefault(name.lower(), os.path.join(directory, name))
    return found


def _pick_face(path: str, bold: bool) -> tuple[str, int] | None:
    for index in range(24):
        try:
            font = ImageFont.truetype(path, 16, index=index)
        except (OSError, ValueError):
            break
        style = (font.getname()[1] or "").lower()
        is_bold = "bold" in style or "heavy" in style or "black" in style
        is_slanted = "italic" in style or "oblique" in style
        if is_slanted or ("condensed" in style):
            continue
        if bold == is_bold and ("light" not in style and "thin" not in style and "ultra" not in style):
            return path, index
        if not path.lower().endswith(".ttc"):
            # Single-face files: accept the face when no better match is possible.
            return (path, index) if (bold == is_bold or not bold) else None
    return None


class Fonts:
    """Resolve installed system fonts once, with environment overrides and safe fallbacks."""

    def __init__(self) -> None:
        index = _index_font_files()
        self.faces: dict[str, tuple[str, int]] = {}
        for kind, names in FONT_CANDIDATES.items():
            override = os.environ.get(f"CODL_FONT_{kind.upper()}")
            candidates = ([override] if override else []) + [index[n.lower()] for n in names if n.lower() in index]
            for path in candidates:
                face = _pick_face(path, bold=kind in ("bold", "mono_bold"))
                if face is not None:
                    self.faces[kind] = face
                    break
        self._cache: dict[tuple[str, int], Any] = {}
        self._missing: dict[tuple[int, str], bool] = {}
        self.substituted = 0

    def get(self, kind: str, size: int):
        key = (kind, size)
        if key not in self._cache:
            fallback = {"bold": "sans", "mono_bold": "mono", "cjk": "sans", "mono": "sans"}
            face = self.faces.get(kind)
            probe = kind
            while face is None and probe in fallback:
                probe = fallback[probe]
                face = self.faces.get(probe)
            if face is not None:
                font = ImageFont.truetype(face[0], size, index=face[1])
            else:
                try:
                    font = ImageFont.load_default(size=size)
                except TypeError:
                    font = ImageFont.load_default()
            self._cache[key] = font
        return self._cache[key]

    def for_text(self, kind: str, size: int, text: str):
        if "cjk" in self.faces and _CJK_RE.search(text or ""):
            return self.get("cjk", size)
        return self.get(kind, size)

    def _glyph_image(self, font, char: str) -> tuple:
        box = font.getbbox(char)
        image = Image.new("L", (max(1, box[2] - box[0] + 2), max(1, box[3] - box[1] + 2)))
        ImageDraw.Draw(image).text((1 - box[0], 1 - box[1]), char, font=font, fill=255)
        return box, image.tobytes()

    def missing(self, font, char: str) -> bool:
        """True when ``font`` would draw ``char`` as its .notdef box."""
        if ord(char) < 128 or char.isspace():
            return False
        key = (id(font), char)
        if key not in self._missing:
            notdef = self._glyph_image(font, _NOTDEF_PROBE)
            self._missing[key] = self._glyph_image(font, char) == notdef
        return self._missing[key]

    def safe(self, font, text: str) -> str:
        """Replace glyphs the font lacks with ASCII equivalents so no □ boxes are drawn."""
        if text.isascii():
            return text
        out = []
        for char in text:
            if self.missing(font, char):
                out.append(GLYPH_FALLBACKS.get(char, "?"))
                self.substituted += 1
            else:
                out.append(char)
        return "".join(out)

    def describe(self) -> dict[str, str]:
        return {kind: f"{Path(path).name}#{idx}" for kind, (path, idx) in self.faces.items()}


# ─── Text utilities ──────────────────────────────────────────────────────────

def ellipsize(font, text: str, max_w: float) -> str:
    if font.getlength(text) <= max_w:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.getlength(text[:mid] + "…") <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


_WRAP_TOKEN = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]|\S+\s*|\s+")


def wrap_text(font, text: str, max_w: float) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        current = ""
        for token in _WRAP_TOKEN.findall(paragraph):
            candidate = current + token
            if font.getlength(candidate.rstrip()) <= max_w:
                current = candidate
                continue
            if current.strip():
                lines.append(current.rstrip())
                current = token.lstrip()
            else:
                current = token
            while font.getlength(current.rstrip()) > max_w and len(current) > 1:
                cut = len(current)
                while cut > 1 and font.getlength(current[:cut]) > max_w:
                    cut -= 1
                lines.append(current[:cut])
                current = current[cut:]
        lines.append(current.rstrip())
    while lines and not lines[-1]:
        lines.pop()
    return lines


def draw_tracked(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill,
                 tracking: float = 1.2, anchor: str = "lm") -> float:
    """Draw letter-spaced label text; returns the drawn width."""
    x, y = xy
    width = sum(font.getlength(c) for c in text) + tracking * max(0, len(text) - 1)
    if anchor[0] == "r":
        x -= width
    for char in text:
        draw.text((x, y), char, font=font, fill=fill, anchor="l" + anchor[1])
        x += font.getlength(char) + tracking
    return width


def draw_pill(draw: ImageDraw.ImageDraw, x: float, y: float, h: int, text: str, font, fg, bg,
              border=None, pad: int = 10, icon: str | None = None, icon_color=None,
              align: str = "left") -> tuple[int, int]:
    icon_w = int(h * 0.5) + 6 if icon else 0
    w = int(font.getlength(text) + pad * 2 + icon_w)
    x0 = int(x - w) if align == "right" else int(x)
    draw.rounded_rectangle((x0, int(y), x0 + w, int(y) + h), radius=h // 2, fill=bg, outline=border, width=1)
    cx = x0 + pad
    if icon:
        size = h * 0.5
        draw_icon(draw, icon, cx + size / 2, y + h / 2, size, icon_color or fg)
        cx += icon_w
    draw.text((cx, y + h / 2), text, font=font, fill=fg, anchor="lm")
    return x0, x0 + w


def draw_icon(draw: ImageDraw.ImageDraw, kind: str, cx: float, cy: float, size: float, color) -> None:
    s = size
    if kind == "check":
        width = max(2, int(round(s / 5)))
        draw.line([(cx - s * 0.42, cy + s * 0.02), (cx - s * 0.12, cy + s * 0.32), (cx + s * 0.45, cy - s * 0.34)],
                  fill=color, width=width, joint="curve")
    elif kind == "cross":
        width = max(2, int(round(s / 5)))
        r = s * 0.34
        draw.line([(cx - r, cy - r), (cx + r, cy + r)], fill=color, width=width)
        draw.line([(cx - r, cy + r), (cx + r, cy - r)], fill=color, width=width)
    elif kind == "play":
        draw.polygon([(cx - s * 0.36, cy - s * 0.45), (cx - s * 0.36, cy + s * 0.45), (cx + s * 0.46, cy)], fill=color)
    elif kind == "dot":
        r = s * 0.3
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    elif kind == "ring":
        r = s * 0.32
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=max(1, int(s / 7)))


# ─── Lightweight Python syntax coloring ──────────────────────────────────────

_BUILTINS = {
    "print", "len", "range", "enumerate", "zip", "dict", "list", "tuple", "set", "float", "int", "str",
    "bool", "min", "max", "abs", "sum", "round", "isinstance", "sorted", "map", "filter", "any", "all",
    "open", "super", "getattr", "setattr", "hasattr", "type", "np", "math",
}
_TOKEN_RE = re.compile(
    r"(?P<comment>#.*$)"
    r"|(?P<number>\b(?:0[xX][0-9a-fA-F_]+|\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)\b)"
    r"|(?P<decorator>@[\w.]+)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<space>\s+)"
    r"|(?P<op>.)"
)
_STRING_START = re.compile(r"(?:[rRbBfFuU]{1,2})?('''|\"\"\"|'|\")")


def tokenize_python(lines: list[str]) -> list[list[tuple[str, str]]]:
    """Tokenize source lines into (kind, text) runs, tracking triple-quoted strings."""
    result: list[list[tuple[str, str]]] = []
    in_triple: str | None = None
    for raw in lines:
        line = raw.expandtabs(4)
        tokens: list[tuple[str, str]] = []
        pos = 0
        if in_triple:
            end = line.find(in_triple)
            if end < 0:
                result.append([("string", line)])
                continue
            tokens.append(("string", line[: end + 3]))
            pos = end + 3
            in_triple = None
        prev_name = ""
        while pos < len(line):
            match = _STRING_START.match(line, pos)
            if match and (match.start() == pos):
                quote = match.group(1)
                start_body = match.end()
                if len(quote) == 3:
                    end = line.find(quote, start_body)
                    if end < 0:
                        tokens.append(("string", line[pos:]))
                        in_triple = quote
                        pos = len(line)
                        break
                    tokens.append(("string", line[pos:end + 3]))
                    pos = end + 3
                    continue
                i = start_body
                while i < len(line) and line[i] != quote:
                    i += 2 if line[i] == "\\" else 1
                tokens.append(("string", line[pos:min(len(line), i + 1)]))
                pos = min(len(line), i + 1)
                continue
            match = _TOKEN_RE.match(line, pos)
            if not match:
                break
            kind = match.lastgroup or "op"
            text = match.group()
            if kind == "name":
                rest = line[match.end():].lstrip()
                if text in ("True", "False", "None"):
                    kind = "const"
                elif keyword.iskeyword(text):
                    kind = "keyword"
                elif prev_name in ("def", "class"):
                    kind = "defname"
                elif text in ("self", "cls"):
                    kind = "self"
                elif rest.startswith("("):
                    kind = "builtin" if text in _BUILTINS else "call"
                elif text in _BUILTINS:
                    kind = "builtin"
                elif text[:1].isupper() and not text.isupper():
                    kind = "type"
                prev_name = text
            elif kind != "space":
                prev_name = ""
            tokens.append((kind, text))
            pos = match.end()
        result.append(tokens)
    return result


# ─── Episode data ────────────────────────────────────────────────────────────

def _as_uint8_rgb(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 3:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim == 4 and arr.shape[1] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.size and float(np.nanmax(arr)) <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(np.nan_to_num(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def read_hdf5(path: Path) -> dict[str, Any]:
    try:
        import h5py
    except ImportError as error:  # pragma: no cover - depends on environment
        raise SystemExit("h5py is required to read trajectories: pip install h5py") from error

    out: dict[str, Any] = {"cameras": {}, "qvel": {}, "qpos": {}, "objects": {}, "extras": {},
                           "actions": None, "success": None, "rewards": None}
    with h5py.File(path, "r") as handle:
        name = "traj_0" if "traj_0" in handle else next((k for k in handle.keys() if k.startswith("traj")), None)
        if name is None:
            raise ValueError(f"{path}: no traj_* group found")
        group = handle[name]

        def dataset(key: str):
            node = group.get(key)
            return np.asarray(node[()]) if isinstance(node, h5py.Dataset) else None

        out["actions"] = dataset("actions")
        out["success"] = dataset("success")
        out["rewards"] = dataset("rewards")
        sensors = group.get("obs/sensor_data")
        if isinstance(sensors, h5py.Group):
            for cam in sensors.keys():
                node = sensors[cam]
                if isinstance(node, h5py.Group) and isinstance(node.get("rgb"), h5py.Dataset):
                    out["cameras"][cam] = _as_uint8_rgb(node["rgb"][()])
        agent = group.get("obs/agent")
        if isinstance(agent, h5py.Group):
            for side in ("left", "right"):
                for kind in ("qvel", "qpos"):
                    node = agent.get(f"{side}_{kind}")
                    if isinstance(node, h5py.Dataset):
                        out[kind][side] = np.asarray(node[()], dtype=np.float32).reshape(len(node), -1)
        objects = group.get("privileged_info/objects")
        if isinstance(objects, h5py.Group):
            for obj in objects.keys():
                node = objects[obj]
                if isinstance(node, h5py.Group) and isinstance(node.get("pos"), h5py.Dataset):
                    out["objects"][obj] = np.asarray(node["pos"][()], dtype=np.float32).reshape(len(node["pos"]), -1)
        extras = group.get("privileged_info/extras")
        if isinstance(extras, h5py.Group):
            for key in extras.keys():
                node = extras[key]
                if isinstance(node, h5py.Dataset) and node.shape and node.dtype.kind in "biuf":
                    values = np.asarray(node[()], dtype=np.float64).reshape(node.shape[0], -1)
                    out["extras"][key] = values[:, 0]
    return out


@dataclass
class EpisodeData:
    hdf5_path: Path | None
    total_steps: int
    control_freq: float
    task: str
    native_task: str
    mode: str
    seed: Any
    success_final: bool | None
    model_label: str
    cameras: dict[str, np.ndarray]
    actions: np.ndarray | None
    success: np.ndarray | None
    qvel: dict[str, np.ndarray]
    objects: dict[str, np.ndarray]
    extras: dict[str, np.ndarray]
    metadata: dict
    timeline: dict
    events: list[dict]

    def frame(self, name: str, t: int) -> np.ndarray | None:
        arr = self.cameras.get(name)
        if arr is None or len(arr) == 0:
            return None
        return arr[min(max(t, 0), len(arr) - 1)]


def infer_mode(timeline: dict, metadata: dict) -> str:
    mode = str(timeline.get("mode") or "").lower()
    if mode in ("direct", "privileged"):
        return mode
    source = str(metadata.get("source_type") or "").lower()
    return "direct" if ("direct" in source or "agent" in source) else "privileged"


def load_episode(hdf5_path: Path, timeline_path: Path | None = None, metadata_path: Path | None = None,
                 model_label: str | None = None) -> EpisodeData:
    hdf5_path = Path(hdf5_path)
    timeline = load_json(timeline_path or sibling(hdf5_path, ".timeline.json"))
    metadata = load_json(metadata_path or sibling(hdf5_path, ".metadata.json"))
    raw = read_hdf5(hdf5_path)
    episodes = metadata.get("episodes")
    episode0 = episodes[0] if isinstance(episodes, list) and episodes and isinstance(episodes[0], dict) else {}
    lengths = [len(raw["actions"])] if raw["actions"] is not None else []
    lengths += [len(raw["success"])] if raw["success"] is not None else []
    lengths += [len(v) for v in raw["cameras"].values()]
    total = as_int(timeline.get("total_steps")) or (lengths[0] if lengths else 0) or \
        as_int(episode0.get("elapsed_steps"), 1) or 1
    env_id = str((metadata.get("env_info") or {}).get("env_id") or "")
    native = str(timeline.get("native_task") or env_id or "")
    task = str(timeline.get("task") or canonical_task(native or hdf5_path.stem))
    seed = timeline.get("seed", ((episode0.get("reset_kwargs") or {}).get("seed")))
    success_final = timeline.get("success", episode0.get("success"))
    if raw["success"] is not None and len(raw["success"]):
        success_final = bool(np.asarray(raw["success"]).astype(bool).any()) if success_final is None else success_final
    control_freq = float(timeline.get("control_freq") or (metadata.get("env_info") or {}).get("control_freq") or 20.0)
    label = model_label or timeline.get("model_label") or DEFAULT_MODEL_LABEL
    return EpisodeData(
        hdf5_path=hdf5_path, total_steps=int(total), control_freq=control_freq, task=task,
        native_task=native, mode=infer_mode(timeline, metadata), seed=seed,
        success_final=None if success_final is None else bool(success_final), model_label=str(label),
        cameras=raw["cameras"], actions=raw["actions"], success=raw["success"], qvel=raw["qvel"] or {},
        objects=raw["objects"], extras=raw["extras"], metadata=metadata, timeline=timeline,
        events=normalize_events(timeline.get("events"), int(total)),
    )


# ─── Frame schedule ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FrameSpec:
    step: int
    event: int | None = None        # forced active event (think/call hold)
    hold_phase: float | None = None  # progress through the hold, 0..1
    final: bool = False


def build_schedule(events: list[dict], total_steps: int, fps: float, control_freq: float, speed: float,
                   think_hold_s: float, hold_end_s: float) -> tuple[list[FrameSpec], list[list]]:
    """Return per-frame specs and piecewise segments ``[t0, t1, s0, s1, event]``.

    Play segments map video time linearly onto steps ``[s0, s1)``; hold segments
    keep ``s0 == s1`` and freeze the robot while a Direct-agent turn is shown.
    """
    total_steps = max(1, total_steps)
    rate = max(1e-6, speed * control_freq / fps)  # steps per frame
    frames: list[FrameSpec] = []
    segments: list[list] = []
    holds: dict[int, list[tuple[int, float]]] = {}
    if think_hold_s > 0:
        previous_thought = None
        for index, event in enumerate(events):
            thought = str(event.get("thought") or "").strip()
            zero = event["step_end"] <= event["step_start"]
            fresh = bool(thought) and thought != previous_thought
            if thought:
                previous_thought = thought
            if zero or fresh:
                factor = min(2.0, max(0.6, 0.6 + len(thought) / 500.0)) if fresh else 0.6
                step = min(event["step_start"], total_steps - 1)
                holds.setdefault(step, []).append((index, think_hold_s * factor))

    def add_play(a: int, b: int) -> None:
        if b <= a:
            return
        n = max(1, int(round((b - a) / rate)))
        t0 = len(frames) / fps
        for k in range(n):
            frames.append(FrameSpec(step=min(b - 1, a + int(k * (b - a) / n))))
        segments.append([round(t0, 4), round(len(frames) / fps, 4), a, b, -1])

    def add_hold(step: int, event: int | None, seconds: float, final: bool = False) -> None:
        n = max(1, int(round(seconds * fps)))
        t0 = len(frames) / fps
        for k in range(n):
            frames.append(FrameSpec(step=step, event=event, hold_phase=(k + 1) / n, final=final))
        segments.append([round(t0, 4), round(len(frames) / fps, 4), step, step,
                         -2 if final else (event if event is not None else -1)])

    cursor = 0
    for step in sorted(holds):
        add_play(cursor, step)
        cursor = max(cursor, step)
        for index, seconds in holds[step]:
            add_hold(step, index, seconds)
    add_play(cursor, total_steps)
    if hold_end_s > 0:
        add_hold(total_steps - 1, None, hold_end_s, final=True)
    return frames, segments


# ─── Renderer ────────────────────────────────────────────────────────────────

class AnnotatedRenderer:
    def __init__(self, episode: EpisodeData, fonts: Fonts) -> None:
        self.ep = episode
        self.fonts = fonts
        self.T = max(1, episode.total_steps)
        self.mode = episode.mode
        self.accent = CYAN if self.mode == "direct" else EMERALD
        self.events = episode.events
        self._mask_cache: dict[tuple[int, int], Image.Image] = {}
        self._thought_cache: dict[tuple[int, bool], tuple[list, int, int]] = {}
        # Factual traces stand in for encrypted reasoning; label the panel accordingly.
        sources = {e.get("thought_source") for e in self.events}
        self.trace_titles = "trace" in sources
        if self.trace_titles:
            self.panel_title = "MODEL OUTPUT & TRACE" if "model" in sources else "PLANNER TRACE"
        else:
            self.panel_title = "MODEL REASONING"
        self._scroll: float | None = None
        self._success_frame: int | None = None
        self.think_hold_enabled = False
        fade = Image.linear_gradient("L").resize((1, 28)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self._fade_mask = fade.resize((THINK_BOX[2] - THINK_BOX[0] - 40, 28))
        self._prepare_series()
        self._prepare_stages()
        if self.mode == "privileged":
            self._prepare_source()
        self._camera_layout = self._layout_cameras()
        self.static = self._build_static()

    # ── precomputation ──
    def _prepare_series(self) -> None:
        ep = self.ep
        self.success_onset: int | None = None
        if ep.success is not None and len(ep.success):
            hits = np.flatnonzero(np.asarray(ep.success).astype(bool))
            self.success_onset = int(hits[0]) if hits.size else None
        elif ep.success_final:
            self.success_onset = self.T - 1

        self.gripper: dict[str, np.ndarray] = {}
        self.gripper_raw: dict[str, np.ndarray] = {}
        actions = ep.actions
        if actions is not None and actions.ndim == 2 and actions.shape[1] >= 16:
            for side, col in (("left", 7), ("right", 15)):
                values = actions[:, col].astype(np.float64)
                lo, hi = float(values.min()), float(values.max())
                if hi - lo < 1e-6:
                    lo, hi = (0.0, 1.0) if 0.0 <= lo <= 1.0 else (lo - 1.0, lo)
                self.gripper[side] = np.clip((values - lo) / (hi - lo), 0, 1)
                self.gripper_raw[side] = values

        self.speed: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            if side in ep.qvel and len(ep.qvel[side]):
                self.speed[side] = np.linalg.norm(ep.qvel[side][:, :7], axis=1)
            elif actions is not None and actions.ndim == 2 and actions.shape[1] >= 16:
                cols = slice(0, 7) if side == "left" else slice(8, 15)
                diffs = np.diff(actions[:, cols], axis=0, prepend=actions[:1, cols])
                self.speed[side] = np.linalg.norm(diffs, axis=1) * ep.control_freq
        peak = max([float(v.max()) for v in self.speed.values() if len(v)] + [1e-6])
        self.speed_peak = peak

    def _prepare_stages(self) -> None:
        segments: list[dict] = []
        self.event_segment: list[int] = []
        for index, event in enumerate(self.events):
            stage = str(event.get("stage") or event.get("tool_name") or event.get("kind") or "event")
            if segments and segments[-1]["stage"] == stage:
                seg = segments[-1]
                seg["end"] = max(seg["end"], event["step_end"])
                seg["events"].append(index)
            else:
                segments.append({"stage": stage, "start": event["step_start"], "end": event["step_end"],
                                 "events": [index], "summary": event.get("summary") or ""})
            self.event_segment.append(len(segments) - 1)
        order: dict[str, int] = {}
        for seg in segments:
            order.setdefault(seg["stage"], len(order))
            seg["color"] = STAGE_COLORS[order[seg["stage"]] % len(STAGE_COLORS)]
        self.segments = segments

    def _prepare_source(self) -> None:
        source = self.ep.timeline.get("script_source") or []
        if isinstance(source, str):
            source = source.splitlines()
        source = [str(line) for line in source]
        self.source_label = Path(str(self.ep.timeline.get("script_path") or "script.py")).name
        if not source:
            codes: list[str] = []
            for event in self.events:
                code = str(event.get("code") or "").strip()
                if code and code not in codes:
                    codes.append(code)
            source = codes or ["# no script source recorded"]
            self.source_label = "(event code)"
            for event in self.events:
                code = str(event.get("code") or "").strip()
                event["_line"] = codes.index(code) + 1 if code in codes else None
        else:
            stripped = [line.strip() for line in source]
            for event in self.events:
                line = as_int(event.get("line_no"))
                if not line or line > len(source):
                    code = str(event.get("code") or "").strip()
                    line = None
                    if code:
                        line = next((i + 1 for i, s in enumerate(stripped) if s == code), None) or \
                            next((i + 1 for i, s in enumerate(stripped) if code in s), None)
                event["_line"] = line
        self.source = source
        self.tokens = tokenize_python(source)
        self.line_starts = [(e["step_start"], e.get("_line")) for e in self.events if e.get("_line")]

    def _layout_cameras(self) -> dict[str, tuple[int, int, int, int] | None]:
        layout: dict[str, tuple[int, int, int, int] | None] = {}
        available = list(self.ep.cameras.keys())
        self.camera_source: dict[str, str | None] = {}
        for name, _, box in CAMERAS:
            source = name if name in self.ep.cameras else None
            if source is None:
                hint = name.split("_")[0]
                source = next((k for k in available if hint in k and k not in self.camera_source.values()), None)
            self.camera_source[name] = source
            if source is None:
                layout[name] = None
                continue
            h, w = self.ep.cameras[source].shape[1:3]
            x0, y0, x1, y1 = box
            inner_w, inner_h = (x1 - x0) - 12, (y1 - y0) - 12
            scale = min(inner_w / w, inner_h / h)
            dw, dh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            ox = x0 + ((x1 - x0) - dw) // 2
            oy = y0 + ((y1 - y0) - dh) // 2
            layout[name] = (ox, oy, dw, dh)
        return layout

    def _mask(self, size: tuple[int, int], radius: int = 8) -> Image.Image:
        if size not in self._mask_cache:
            s = 4
            big = Image.new("L", (size[0] * s, size[1] * s), 0)
            ImageDraw.Draw(big).rounded_rectangle((0, 0, size[0] * s - 1, size[1] * s - 1), radius=radius * s, fill=255)
            self._mask_cache[size] = big.resize(size, Image.Resampling.LANCZOS)
        return self._mask_cache[size]

    # ── static layer ──
    def _px(self, step: float, x0: float, x1: float) -> float:
        return x0 + (x1 - x0) * (step / max(1, self.T - 1))

    def _build_static(self) -> Image.Image:
        s = 2
        big = Image.new("RGB", (WIDTH * s, HEIGHT * s), BG)
        d = ImageDraw.Draw(big)
        d.rectangle((0, 0, WIDTH * s, HEADER_H * s), fill=HEADER_BG)
        d.line((0, HEADER_H * s - 1, WIDTH * s, HEADER_H * s - 1), fill=BORDER, width=s)

        def panel(box, fill=PANEL, radius=12):
            d.rounded_rectangle(tuple(v * s for v in box), radius=radius * s, fill=fill, outline=BORDER, width=s)

        for _, _, box in CAMERAS:
            panel(box, fill=PANEL_DARK)
        panel(TELE_BOX)
        boxes = (STAGE_BOX, CODE_BOX, HIST_BOX) if self.mode == "privileged" else (TURN_BOX, THINK_BOX, TOOL_BOX)
        for box in boxes:
            panel(box)
        if self.mode == "direct":
            x0, y0, _, y1 = THINK_BOX
            d.rounded_rectangle(((x0 + 8) * s, (y0 + 14) * s, (x0 + 11) * s, (y1 - 14) * s), radius=2 * s, fill=self.accent)
        else:
            x0, y0, x1, _ = CODE_BOX
            d.line(((x0 + 1) * s, (y0 + 36) * s, (x1 - 1) * s, (y0 + 36) * s), fill=BORDER, width=s)
            for i, color in enumerate(((237, 106, 94), (245, 191, 79), (97, 197, 84))):
                cx, cy = (x0 + 20 + i * 16) * s, (y0 + 18) * s
                d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=lerp(color, PANEL, 0.25))

        # Joint-speed sparkline (static polyline; the cursor is dynamic).
        sx0, sy0, sx1, sy1 = 472, 796, 912, 828
        d.rounded_rectangle((sx0 * s, sy0 * s, sx1 * s, sy1 * s), radius=4 * s, fill=PANEL_DARK)
        for side, color in (("left", LEFT_ARM), ("right", RIGHT_ARM)):
            series = self.speed.get(side)
            if series is None or len(series) < 2:
                continue
            xs = np.linspace(sx0 + 2, sx1 - 2, len(series))
            ys = sy1 - 3 - (sy1 - sy0 - 6) * np.clip(series / self.speed_peak, 0, 1)
            d.line([(float(x) * s, float(y) * s) for x, y in zip(xs, ys)], fill=lerp(color, PANEL, 0.25), width=s * 1 + 1)

        img = big.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(img)
        self._draw_static_header(d)
        self._draw_static_labels(d)
        return img

    def _draw_static_header(self, d: ImageDraw.ImageDraw) -> None:
        f = self.fonts
        d.text((24, 32), "CoDL", font=f.get("bold", 15), fill=self.accent, anchor="lm")
        d.line((76, 18, 76, 46), fill=BORDER, width=1)
        title_font = f.get("bold", 22)
        d.text((90, 24), self.ep.task, font=title_font, fill=TEXT, anchor="lm")
        sub = self.ep.native_task or "cross_eef_sim · SAPIEN"
        sub_font = f.get("sans", 12)
        sub = ellipsize(sub_font, sub, 300)
        d.text((90, 46), sub, font=sub_font, fill=MUTED, anchor="lm")
        x = 90 + max(title_font.getlength(self.ep.task), sub_font.getlength(sub)) + 22
        if self.mode == "direct":
            label = f"DIRECT · {self.ep.model_label.upper()}"
        else:
            label = "PRIVILEGED PLANNER"
        pill_font = f.get("bold", 12)
        _, x = draw_pill(d, x, 19, 26, label, pill_font, self.accent, lerp(self.accent, HEADER_BG, 0.86),
                         border=lerp(self.accent, HEADER_BG, 0.45), pad=12, icon="dot", icon_color=self.accent)
        if self.ep.seed is not None:
            draw_pill(d, x + 10, 19, 26, f"SEED {self.ep.seed}", pill_font, SOFT, (28, 33, 44), border=BORDER, pad=11)

    def _draw_static_labels(self, d: ImageDraw.ImageDraw) -> None:
        f = self.fonts
        label = f.get("bold", 11)
        draw_tracked(d, (32, 782), "GRIPPER", label, MUTED)
        draw_tracked(d, (472, 782), "JOINT SPEED", label, MUTED)
        draw_tracked(d, (32, 844), "PROGRESS", label, MUTED)
        small = f.get("mono", 11)
        for row, (side, color) in enumerate((("left", LEFT_ARM), ("right", RIGHT_ARM))):
            y = 801 + row * 18
            d.text((32, y), side[0].upper(), font=f.get("mono_bold", 12), fill=color, anchor="lm")
            d.rounded_rectangle((48, y - 4, 330, y + 4), radius=4, fill=TRACK)
        legend_x = 600
        for side, color in (("left", LEFT_ARM), ("right", RIGHT_ARM)):
            d.line((legend_x, 782, legend_x + 14, 782), fill=color, width=2)
            d.text((legend_x + 19, 782), side, font=small, fill=MUTED, anchor="lm")
            legend_x += 64
        # Progress bar base with dimmed stage segments and stage ticks.
        bx0, bx1, by0, by1 = 32, 912, 858, 866
        d.rounded_rectangle((bx0, by0, bx1, by1), radius=4, fill=TRACK)
        for seg in self.segments:
            if seg["end"] <= seg["start"]:
                continue
            a, b = self._px(seg["start"], bx0, bx1), self._px(seg["end"], bx0, bx1)
            d.rectangle((a, by0, max(a + 1, b), by1), fill=lerp(seg["color"], PANEL, 0.72))
        for seg in self.segments[1:]:
            x = self._px(seg["start"], bx0, bx1)
            d.line((x, by0 - 4, x, by1 + 4), fill=lerp(MUTED, PANEL, 0.4), width=1)
        total_s = self.T / self.ep.control_freq
        d.text((bx1, 844), f"/ {total_s:5.2f} s", font=small, fill=DIM, anchor="rm")

        if self.mode == "privileged":
            x0, y0, x1, _ = STAGE_BOX
            draw_tracked(d, (x0 + 20, y0 + 20), "ACTIVE STAGE", label, MUTED)
            x0, y0, x1, _ = CODE_BOX
            d.text((x0 + 76, y0 + 18), self.source_label, font=f.get("mono", 12), fill=SOFT, anchor="lm")
            x0, y0, x1, _ = HIST_BOX
            draw_tracked(d, (x0 + 20, y0 + 20), "STAGE HISTORY", label, MUTED)
        else:
            x0, y0, x1, _ = TURN_BOX
            draw_tracked(d, (x0 + 20, y0 + 20), "AGENT TURN", label, MUTED)
            x0, y0, x1, _ = THINK_BOX
            draw_tracked(d, (x0 + 22, y0 + 22), f"{self.panel_title} · {self.ep.model_label.upper()}", label, self.accent)
            x0, y0, x1, _ = TOOL_BOX
            draw_tracked(d, (x0 + 20, y0 + 22), "TOOL CALL", label, MUTED)
            d.line((x0 + 16, y0 + 172, x1 - 16, y0 + 172), fill=BORDER, width=1)
            draw_tracked(d, (x0 + 20, y0 + 190), "RECENT CALLS", label, MUTED)

    # ── per-frame composition ──
    def active_event(self, step: int, forced: int | None) -> int | None:
        if forced is not None and 0 <= forced < len(self.events):
            return forced
        running = latest = None
        for index, event in enumerate(self.events):
            if event["step_start"] > step:
                break
            latest = index
            if event["step_end"] > step:
                running = index
        return running if running is not None else latest

    def render(self, spec: FrameSpec, frame_idx: int) -> Image.Image:
        img = self.static.copy()
        d = ImageDraw.Draw(img)
        t = min(max(spec.step, 0), self.T - 1)
        active = self.active_event(t, spec.event)
        self._draw_cameras(img, d, t, spec)
        self._draw_header(d, t, spec, frame_idx)
        self._draw_telemetry(d, t, active)
        if self.mode == "privileged":
            self._draw_privileged(img, d, t, active, frame_idx)
        else:
            self._draw_direct(img, d, t, active, spec, frame_idx)
        return img

    def _draw_cameras(self, img: Image.Image, d: ImageDraw.ImageDraw, t: int, spec: FrameSpec) -> None:
        f = self.fonts
        for name, label, box in CAMERAS:
            layout = self._camera_layout.get(name)
            source = self.camera_source.get(name)
            if layout is None or source is None:
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                d.text((cx, cy - 8), "NO SIGNAL", font=f.get("bold", 14), fill=DIM, anchor="mm")
                d.text((cx, cy + 12), label.lower(), font=f.get("mono", 11), fill=DIM, anchor="mm")
                continue
            ox, oy, dw, dh = layout
            arr = self.ep.frame(source, t)
            if arr is None:
                continue
            frame = Image.fromarray(arr)
            if frame.size != (dw, dh):
                frame = frame.resize((dw, dh), Image.Resampling.BICUBIC)
            img.paste(frame, (ox, oy), self._mask((dw, dh)))
            h, w = arr.shape[:2]
            label_font = f.get("bold", 11)
            res_font = f.get("mono", 10)
            res = f"{w}×{h}"
            pw = int(label_font.getlength(label) + res_font.getlength(res) + 30)
            d.rounded_rectangle((ox + 10, oy + 10, ox + 10 + pw, oy + 32), radius=11, fill=(10, 12, 17), outline=(48, 56, 72))
            d.text((ox + 21, oy + 21), label, font=label_font, fill=TEXT, anchor="lm")
            d.text((ox + 21 + label_font.getlength(label) + 8, oy + 21), res, font=res_font, fill=MUTED, anchor="lm")
            if name == "base_camera" and spec.final:
                success = bool(self.ep.success_final)
                color = GREEN if success else RED
                text = "EPISODE COMPLETE · TASK SUCCESS" if success else "EPISODE COMPLETE · TASK NOT SOLVED"
                bf = f.get("bold", 15)
                bw = int(bf.getlength(text) + 64)
                bx = ox + (dw - bw) // 2
                by = oy + dh - 58
                d.rounded_rectangle((bx, by, bx + bw, by + 38), radius=19, fill=lerp(color, (8, 10, 14), 0.78), outline=color, width=2)
                draw_icon(d, "check" if success else "cross", bx + 24, by + 19, 16, color)
                d.text((bx + 40, by + 19), text, font=bf, fill=TEXT, anchor="lm")

    def _draw_header(self, d: ImageDraw.ImageDraw, t: int, spec: FrameSpec, frame_idx: int) -> None:
        f = self.fonts
        succeeded = self.success_onset is not None and t >= self.success_onset
        badge_font = f.get("bold", 13)
        right = WIDTH - 24
        if succeeded:
            if self._success_frame is None:
                self._success_frame = frame_idx
            # Brief celebratory glow after the success onset, then a steady badge.
            glow = max(0.0, 1.0 - (frame_idx - self._success_frame) / 30.0) * (0.6 + 0.4 * pulse(frame_idx, 10))
            border = lerp(GREEN, (220, 255, 230), glow)
            x0, _ = draw_pill(d, right, 17, 30, "SUCCESS", badge_font, (6, 24, 14), GREEN, border=border,
                              pad=14, icon="check", icon_color=(6, 24, 14), align="right")
            if glow > 0.05:
                pad = int(3 + 3 * glow)
                d.rounded_rectangle((x0 - pad, 17 - pad, right + pad, 47 + pad), radius=15 + pad,
                                    outline=lerp(HEADER_BG, GREEN, 0.35 + 0.4 * glow), width=2)
        elif spec.final and self.ep.success_final is False:
            x0, _ = draw_pill(d, right, 17, 30, "NOT SOLVED", badge_font, RED, lerp(RED, HEADER_BG, 0.85),
                              border=lerp(RED, HEADER_BG, 0.4), pad=14, icon="cross", align="right")
        else:
            dot = lerp(self.accent, HEADER_BG, 0.55 * pulse(frame_idx, 20))
            x0, _ = draw_pill(d, right, 17, 30, "RUNNING", badge_font, SOFT, (26, 31, 42), border=BORDER,
                              pad=14, icon="dot", icon_color=dot, align="right")
        right_text = x0 - 22
        width = len(str(self.T))
        counter = f"STEP {t + 1:0{max(3, width)}d} / {self.T}"
        d.text((right_text, 25), counter, font=f.get("mono_bold", 19), fill=TEXT, anchor="rm")
        seconds = t / self.ep.control_freq
        d.text((right_text, 47), f"t = {seconds:5.2f} s · {self.ep.control_freq:g} Hz", font=f.get("mono", 11),
               fill=MUTED, anchor="rm")
        fill_x = WIDTH * (t + 1) / self.T
        d.rectangle((0, HEADER_H - 2, fill_x, HEADER_H), fill=self.accent)

    def _draw_telemetry(self, d: ImageDraw.ImageDraw, t: int, active: int | None) -> None:
        f = self.fonts
        mono = f.get("mono", 11)
        for row, (side, color) in enumerate((("left", LEFT_ARM), ("right", RIGHT_ARM))):
            y = 801 + row * 18
            series = self.gripper.get(side)
            if series is None:
                d.text((340, y), "n/a", font=mono, fill=DIM, anchor="lm")
                continue
            value = float(series[min(t, len(series) - 1)])
            raw = float(self.gripper_raw[side][min(t, len(series) - 1)])
            x1 = 48 + (330 - 48) * value
            if x1 > 50:
                d.rounded_rectangle((48, y - 4, x1, y + 4), radius=4, fill=color)
            state = "OPEN" if value >= 0.5 else "CLOSED"
            d.text((342, y), f"{value * 100:3.0f}%", font=f.get("mono_bold", 11), fill=TEXT, anchor="lm")
            d.text((382, y), f"{state} {raw:+.2f}", font=mono, fill=MUTED, anchor="lm")

        sx0, sy0, sx1, sy1 = 472, 796, 912, 828
        if self.speed:
            x = sx0 + 2 + (sx1 - sx0 - 4) * (t / max(1, self.T - 1))
            d.line((x, sy0 + 1, x, sy1 - 1), fill=lerp(TEXT, PANEL, 0.35), width=1)
            readout = []
            for side, color in (("left", LEFT_ARM), ("right", RIGHT_ARM)):
                series = self.speed.get(side)
                if series is None or not len(series):
                    continue
                v = float(series[min(t, len(series) - 1)])
                y = sy1 - 3 - (sy1 - sy0 - 6) * min(1.0, v / self.speed_peak)
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
                readout.append(f"{side[0].upper()} {v:4.2f}")
            d.text((sx1, 782), "  ".join(readout) + " rad/s", font=mono, fill=SOFT, anchor="rm")

        bx0, bx1, by0, by1 = 32, 912, 858, 866
        x = self._px(t, bx0, bx1)
        if x > bx0 + 1:
            d.rounded_rectangle((bx0, by0, x, by1), radius=4, fill=(92, 101, 118))
        for seg in self.segments:
            if seg["start"] >= t + 1 or seg["end"] <= seg["start"]:
                continue
            a = self._px(seg["start"], bx0, bx1)
            b = min(x, self._px(seg["end"], bx0, bx1))
            if b > a:
                d.rectangle((a, by0, b, by1), fill=seg["color"])
        if self.success_onset is not None:
            sx = self._px(self.success_onset, bx0, bx1)
            color = GREEN if t >= self.success_onset else lerp(GREEN, PANEL, 0.5)
            d.polygon([(sx, by0 - 9), (sx + 5, by0 - 4), (sx, by0 + 1), (sx - 5, by0 - 4)], fill=color)
        d.ellipse((x - 6, (by0 + by1) / 2 - 6, x + 6, (by0 + by1) / 2 + 6), fill=TEXT, outline=self.accent, width=2)

        stage_x = 120
        if active is not None:
            seg = self.segments[self.event_segment[active]]
            text = humanize(seg["stage"])
            draw_icon(d, "dot", stage_x, 844, 14, seg["color"])
            d.text((stage_x + 10, 844), ellipsize(f.get("bold", 12), text, 520), font=f.get("bold", 12),
                   fill=TEXT, anchor="lm")
        else:
            d.text((stage_x, 844), "waiting for first event", font=f.get("sans", 12), fill=DIM, anchor="lm")
        d.text((bx1 - 64, 844), f"{t / self.ep.control_freq:5.2f} s", font=f.get("mono_bold", 11), fill=SOFT, anchor="rm")

    # ── privileged panel ──
    def _readouts(self, t: int, event: dict | None) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        telemetry = (event or {}).get("telemetry") or {}
        if isinstance(telemetry, dict):
            for key, value in telemetry.items():
                if isinstance(value, (int, float, bool, str)) or value is None:
                    items.append((str(key), format_value(value)))
        for name, pos in self.ep.objects.items():
            if pos.shape[1] >= 3:
                items.append((f"{name}.z", f"{float(pos[min(t, len(pos) - 1), 2]):.3f} m"))
        for key, series in self.ep.extras.items():
            items.append((key, f"{float(series[min(t, len(series) - 1)]):.3f}"))
        return items

    def _draw_chips(self, d: ImageDraw.ImageDraw, items: list[tuple[str, str]], x0: int, y: int, x_max: int) -> None:
        key_font = self.fonts.get("mono", 11)
        val_font = self.fonts.get("mono_bold", 12)
        x = x0
        for key, value in items:
            key = key if len(key) <= 26 else key[:25] + "…"
            w = int(key_font.getlength(key) + val_font.getlength(value) + 26)
            if x + w > x_max:
                break
            d.rounded_rectangle((x, y, x + w, y + 24), radius=6, fill=(28, 33, 44), outline=BORDER)
            d.text((x + 9, y + 12), key, font=key_font, fill=MUTED, anchor="lm")
            d.text((x + 17 + key_font.getlength(key), y + 12), value, font=val_font, fill=TEXT, anchor="lm")
            x += w + 8

    def _draw_privileged(self, img: Image.Image, d: ImageDraw.ImageDraw, t: int, active: int | None,
                         frame_idx: int) -> None:
        f = self.fonts
        event = self.events[active] if active is not None else None
        x0, y0, x1, y1 = STAGE_BOX
        seg_idx = self.event_segment[active] if active is not None else -1
        if self.segments:
            d.text((x1 - 20, y0 + 20), f"STAGE {seg_idx + 1} / {len(self.segments)}" if seg_idx >= 0 else
                   f"0 / {len(self.segments)}", font=f.get("mono", 11), fill=MUTED, anchor="rm")
        if event is not None:
            seg = self.segments[seg_idx]
            color = lerp(seg["color"], PANEL, 0.35 * pulse(frame_idx, 16))
            d.ellipse((x0 + 20, y0 + 40, x0 + 32, y0 + 52), fill=color)
            name_font = f.get("bold", 22)
            d.text((x0 + 42, y0 + 47), ellipsize(name_font, humanize(seg["stage"]), x1 - x0 - 70), font=name_font,
                   fill=TEXT, anchor="lm")
            summary = str(event.get("summary") or seg.get("summary") or "")
            sf = f.for_text("sans", 14, summary)
            d.text((x0 + 20, y0 + 76), ellipsize(sf, summary, x1 - x0 - 40), font=sf, fill=SOFT, anchor="lm")
        else:
            d.text((x0 + 20, y0 + 47), "Initializing…", font=f.get("bold", 20), fill=DIM, anchor="lm")
        self._draw_chips(d, self._readouts(t, event), x0 + 20, y0 + 100, x1 - 16)
        self._draw_code(img, d, t, event, frame_idx)
        self._draw_history(d, seg_idx, t, frame_idx)

    def _draw_code(self, img: Image.Image, d: ImageDraw.ImageDraw, t: int, event: dict | None, frame_idx: int) -> None:
        f = self.fonts
        x0, y0, x1, y1 = CODE_BOX
        line = event.get("_line") if event else None
        if line:
            d.text((x1 - 18, y0 + 18), f"line {line}", font=f.get("mono_bold", 12), fill=self.accent, anchor="rm")
            draw_icon(d, "play", x1 - 18 - f.get("mono_bold", 12).getlength(f"line {line}") - 12, y0 + 18, 10, self.accent)
        body = (x0 + 1, y0 + 44, x1 - 1, y1 - 10)
        bw, bh = body[2] - body[0], body[3] - body[1]
        lh = 25
        visible = bh / lh
        target = (line - 1) if line else (self._scroll if self._scroll is not None else 0.0)
        max_center = max(visible / 2 - 0.5, len(self.source) - visible / 2 - 0.5)
        target = min(max(target, visible / 2 - 0.5), max_center)
        if self._scroll is None or abs(target - self._scroll) > 40:
            self._scroll = float(target)
        else:
            self._scroll += (target - self._scroll) * 0.32
            if abs(target - self._scroll) < 0.02:
                self._scroll = float(target)
        top_index = self._scroll - (visible / 2 - 0.5)
        sub = Image.new("RGB", (bw, bh), PANEL)
        sd = ImageDraw.Draw(sub)
        mono = f.get("mono", 14)
        mono_bold = f.get("mono_bold", 14)
        num_font = f.get("mono", 12)
        gutter = 62
        max_w = bw - gutter - 14
        executed = {ln for start, ln in self.line_starts if start <= t}
        first = max(0, int(math.floor(top_index)) - 1)
        last = min(len(self.source), int(math.ceil(top_index + visible)) + 1)
        for i in range(first, last):
            y = (i - top_index) * lh
            cy = y + lh / 2
            current = line is not None and i == line - 1
            if current:
                glow = 0.80 + 0.06 * pulse(frame_idx, 18)
                sd.rectangle((0, y, bw, y + lh - 1), fill=lerp(self.accent, PANEL, glow))
                sd.rectangle((0, y, 3, y + lh - 1), fill=self.accent)
                draw_icon(sd, "play", 14, cy, 11, self.accent)
            elif (i + 1) in executed:
                sd.ellipse((12, cy - 2, 16, cy + 2), fill=lerp(self.accent, PANEL, 0.55))
            sd.text((gutter - 12, cy), str(i + 1), font=num_font, fill=TEXT if current else DIM, anchor="rm")
            x = gutter
            for kind, text in self.tokens[i]:
                if not text:
                    continue
                font = mono_bold if current and kind in ("call", "defname", "keyword") else mono
                width = font.getlength(text)
                color = SYNTAX.get(kind, SYNTAX["name"])
                if not current:
                    color = lerp(color, PANEL, 0.18)
                if x + width > gutter + max_w:
                    clipped = ellipsize(font, text, gutter + max_w - x)
                    sd.text((x, cy), clipped, font=font, fill=color, anchor="lm")
                    break
                if kind != "space":
                    sd.text((x, cy), text, font=font, fill=color, anchor="lm")
                x += width
        img.paste(sub, (body[0], body[1]))
        if not line and event is not None and event.get("code"):
            code = str(event.get("code"))
            d.text((x0 + 20, y1 - 22), ellipsize(mono, code, x1 - x0 - 40), font=mono, fill=SOFT, anchor="lm")

    def _draw_history(self, d: ImageDraw.ImageDraw, seg_idx: int, t: int, frame_idx: int) -> None:
        f = self.fonts
        x0, y0, x1, y1 = HIST_BOX
        done = sum(1 for i, seg in enumerate(self.segments) if i < seg_idx or (seg["end"] <= t and i != seg_idx))
        d.text((x1 - 20, y0 + 20), f"{done} completed", font=f.get("mono", 11), fill=MUTED, anchor="rm")
        rows = 4
        n = len(self.segments)
        start = max(0, min(seg_idx - 1, n - rows)) if seg_idx >= 0 else 0
        for row, i in enumerate(range(start, min(n, start + rows))):
            seg = self.segments[i]
            y = y0 + 44 + row * 22
            active = i == seg_idx
            completed = i < seg_idx
            if active:
                d.rounded_rectangle((x0 + 12, y - 1, x1 - 12, y + 20), radius=6, fill=lerp(self.accent, PANEL, 0.86))
                color = lerp(self.accent, PANEL, 0.35 * pulse(frame_idx, 16))
                draw_icon(d, "dot", x0 + 28, y + 10, 16, color)
                text_color = TEXT
            elif completed:
                draw_icon(d, "check", x0 + 28, y + 10, 13, EMERALD)
                text_color = SOFT
            else:
                draw_icon(d, "ring", x0 + 28, y + 10, 14, DIM)
                text_color = DIM
            font = f.get("bold" if active else "sans", 13)
            d.text((x0 + 44, y + 10), ellipsize(font, humanize(seg["stage"]), 380), font=font, fill=text_color, anchor="lm")
            d.text((x1 - 24, y + 10), f"{seg['start']:>4d} → {seg['end']:<4d}", font=f.get("mono", 11),
                   fill=MUTED if (active or completed) else DIM, anchor="rm")

    # ── direct panel ──
    def _panel_blocks(self, event: dict, pending: bool) -> list[tuple[str, str]]:
        """Return ``[(kind, text)]``: verbatim model text and/or the factual planner trace."""
        text = str(event.get("thought") or "").strip()
        trace = str(event.get("trace") or "").strip()
        if pending and event.get("trace_command"):
            # Receipt values are not known until the motion has played.
            trace = f"{event['trace_command']} → executing…"
        if event.get("thought_source") == "trace":
            return [("trace", trace or text)]
        blocks = [("model", text)] if text else []
        if trace and trace != text:
            blocks.append(("trace", trace))
        return blocks

    def _style_font(self, style: str, text: str):
        if style == "label":
            return self.fonts.get("bold", 11)
        if style == "trace":
            return self.fonts.get("mono", 13)
        return self.fonts.for_text("bold" if style == "head" else "sans", 15, text)

    def _thought_layout(self, index: int, width: int, pending: bool = False) -> tuple[list[tuple], int, int]:
        key = (index, pending)
        if key in self._thought_cache:
            return self._thought_cache[key]
        layout: list[tuple] = []  # (y, style, text, indent, start_char)
        y = 0
        chars = 0

        def add(style: str, content: str, indent: int, height: int) -> None:
            nonlocal y, chars
            font = self._style_font(style, content)
            content = self.fonts.safe(font, content)
            for k, line in enumerate(wrap_text(font, content, width - indent)):
                layout.append((y, style if k == 0 or style != "bullet" else "bullet_cont", line, indent, chars))
                chars += len(line) + 1
                y += height

        for kind, text in self._panel_blocks(self.events[index], pending):
            if layout:
                y += 10
            if self.trace_titles:
                # Label blocks whenever the episode mixes model text with derived traces.
                add("label", "PLANNER TRACE" if kind == "trace" else "MODEL OUTPUT", 0, 20)
            if kind == "trace":
                add("trace", text, 0, 20)
                continue
            for para in re.split(r"\n+", text):
                p = para.strip()
                if not p:
                    continue
                match = re.fullmatch(r"#*\s*\*\*(.+?)\*\*:?|#+\s+(.+)", p)
                if match:
                    style, content, indent = "head", (match.group(1) or match.group(2)), 0
                elif re.match(r"^([-*•]|\d+[.)])\s+", p):
                    style, content, indent = "bullet", re.sub(r"^([-*•]|\d+[.)])\s+", "", p), 16
                else:
                    style, content, indent = "body", p, 0
                if layout and layout[-1][1] != "label":
                    y += 6
                add(style, content.replace("**", "").replace("`", ""), indent, 22)
        self._thought_cache[key] = (layout, y, chars)
        return self._thought_cache[key]

    def _call_status(self, event: dict) -> tuple[str, tuple]:
        feedback = event.get("feedback") or {}
        ok = feedback.get("pose_reached") if isinstance(feedback, dict) else None
        if ok is None and isinstance(feedback, dict):
            ok = feedback.get("targets_reached")
        if ok is None:
            ok = event.get("call_success")
        if ok is True:
            return "check", GREEN
        if ok is False:
            return "cross", RED
        return "dot", MUTED

    def _draw_direct(self, img: Image.Image, d: ImageDraw.ImageDraw, t: int, active: int | None,
                     spec: FrameSpec, frame_idx: int) -> None:
        f = self.fonts
        event = self.events[active] if active is not None else None
        # Turn card.
        x0, y0, x1, y1 = TURN_BOX
        tool_calls = [e for e in self.events if e.get("tool_name")]
        if event is not None:
            call_no = sum(1 for e in self.events[: active + 1] if e.get("tool_name"))
            d.text((x1 - 20, y0 + 20), f"CALL {call_no} / {len(tool_calls)}", font=f.get("mono", 11), fill=MUTED, anchor="rm")
            turn = event.get("turn")
            title = f"Turn #{turn}" if turn is not None else humanize(event.get("stage"))
            tf = f.get("bold", 22)
            d.text((x0 + 20, y0 + 50), title, font=tf, fill=TEXT, anchor="lm")
            if event.get("tool_name"):
                sig = short_signature(event.get("tool_name"), event.get("tool_args"))
                mf = f.get("mono_bold", 15)
                sx = x0 + 34 + tf.getlength(title)
                d.text((sx, y0 + 51), ellipsize(mf, sig, x1 - sx - 20), font=mf, fill=self.accent, anchor="lm")
            summary = str(event.get("summary") or "")
            sf = f.for_text("sans", 14, summary)
            summary = f.safe(sf, summary)
            d.text((x0 + 20, y0 + 86), ellipsize(sf, summary, x1 - x0 - 40), font=sf, fill=SOFT, anchor="lm")
        else:
            d.text((x0 + 20, y0 + 50), "Waiting for the first model turn…", font=f.get("bold", 18), fill=DIM, anchor="lm")

        # Reasoning panel.
        x0, y0, x1, y1 = THINK_BOX
        inner = (x0 + 22, y0 + 42, x1 - 18, y1 - 14)
        iw, ih = inner[2] - inner[0], inner[3] - inner[1]
        sub = Image.new("RGB", (iw, ih), PANEL)
        sd = ImageDraw.Draw(sub)
        reveal = 1.0
        if event is not None:
            if spec.hold_phase is not None and spec.event == active:
                reveal = min(1.0, spec.hold_phase / 0.75)
            elif spec.event is None and not self.think_hold_enabled:
                duration = max(1, event["step_end"] - event["step_start"])
                reveal = min(1.0, (t - event["step_start"] + 1) / max(1.0, duration * 0.45))
        pending = (event is not None and event["step_end"] > event["step_start"] and not spec.final
                   and t < event["step_end"])
        layout, total_h, total_chars = self._thought_layout(active, iw, pending) if event is not None else ([], 0, 0)
        if not layout:
            message = "No reasoning text recorded for this call." if event is not None else "Model is reading the scene…"
            sd.text((0, 12), message, font=f.get("sans", 15), fill=DIM, anchor="lm")
        else:
            shown = int(total_chars * reveal)
            drawn: list[tuple] = []
            for y, style, text, indent, start in layout:
                if start >= shown and reveal < 1.0:
                    break
                visible_text = text if reveal >= 1.0 else text[: max(0, shown - start)]
                drawn.append((y, style, visible_text, indent))
            bottom = (drawn[-1][0] + 22) if drawn else 0
            offset = max(0, bottom - ih)
            caret = None
            for y, style, text, indent in drawn:
                yy = y - offset + 11
                if yy < -22:
                    continue
                font = self._style_font(style, text)
                if style == "label":
                    width = draw_tracked(sd, (indent, yy), text, font, MUTED)
                    caret = (indent + width + 3, yy)
                    continue
                color = TEXT if style in ("head", "trace") else SOFT
                if style == "bullet":
                    sd.ellipse((4, yy - 2, 8, yy + 2), fill=self.accent)
                sd.text((indent, yy), text, font=font, fill=color, anchor="lm")
                caret = (indent + font.getlength(text) + 3, yy)
            if reveal < 1.0 and caret is not None and (frame_idx // 6) % 2 == 0:
                sd.rectangle((caret[0], caret[1] - 8, caret[0] + 7, caret[1] + 8), fill=self.accent)
            if offset > 0:
                fade = Image.new("RGB", (iw, 28), PANEL)
                region = sub.crop((0, 0, iw, 28))
                sub.paste(Image.composite(fade, region, self._fade_mask), (0, 0))
        img.paste(sub, (inner[0], inner[1]))
        if event is not None and reveal < 1.0:
            dots = int(frame_idx / 5) % 4
            verb = "tracing" if event.get("thought_source") == "trace" else "thinking"
            d.text((x1 - 20, y0 + 22), verb + "." * dots, font=f.get("mono", 11), fill=self.accent, anchor="rm")
        elif event is not None and event.get("turn") is not None:
            d.text((x1 - 20, y0 + 22), f"turn #{event.get('turn')}", font=f.get("mono", 11), fill=MUTED, anchor="rm")

        self._draw_tool_panel(d, t, active, event, spec, frame_idx)

    def _draw_tool_panel(self, d: ImageDraw.ImageDraw, t: int, active: int | None, event: dict | None,
                         spec: FrameSpec, frame_idx: int) -> None:
        f = self.fonts
        x0, y0, x1, y1 = TOOL_BOX
        badge_font = f.get("bold", 11)
        if event is not None and event.get("tool_name"):
            zero = event["step_end"] <= event["step_start"]
            in_hold = spec.event == active and spec.hold_phase is not None
            right = x1 - 16
            if (in_hold and not zero) or (in_hold and zero and spec.hold_phase < 0.5):
                draw_pill(d, right, y0 + 11, 22, "ISSUING CALL", badge_font, self.accent,
                          lerp(self.accent, PANEL, 0.86), border=lerp(self.accent, PANEL, 0.5), pad=10,
                          icon="dot", icon_color=lerp(self.accent, PANEL, 0.5 * pulse(frame_idx, 12)), align="right")
            elif not zero and not spec.final and t < event["step_end"]:
                frac = (t - event["step_start"] + 1) / max(1, event["step_end"] - event["step_start"])
                bx1 = right
                bx0 = bx1 - 90
                d.rounded_rectangle((bx0, y0 + 19, bx1, y0 + 25), radius=3, fill=TRACK)
                d.rounded_rectangle((bx0, y0 + 19, bx0 + max(6, 90 * min(1, frac)), y0 + 25), radius=3, fill=self.accent)
                draw_pill(d, bx0 - 10, y0 + 11, 22, f"EXECUTING  {event['step_start']}..{event['step_end']}",
                          badge_font, self.accent, lerp(self.accent, PANEL, 0.86), border=lerp(self.accent, PANEL, 0.5),
                          pad=10, icon="play", align="right")
            else:
                self._feedback_badges(d, event, right, y0 + 11)
            self._draw_signature(d, event, x0 + 20, y0 + 44, x1 - 20, y0 + 164)
        else:
            message = "Agent finished · final message, no tool call." if event is not None else "No tool call yet."
            d.text((x0 + 20, y0 + 60), message, font=f.get("sans", 14), fill=DIM, anchor="lm")

        # Recent completed calls, newest first.
        history: list[int] = []
        upto = active if active is not None else -1
        for index in range(upto - 1, -1, -1):
            if self.events[index].get("tool_name"):
                history.append(index)
            if len(history) == 4:
                break
        mono = f.get("mono", 12)
        for row, index in enumerate(history):
            e = self.events[index]
            y = y0 + 214 + row * 24
            icon, color = self._call_status(e)
            draw_icon(d, icon, x0 + 28, y, 13, color)
            call_no = sum(1 for ev in self.events[: index + 1] if ev.get("tool_name"))
            d.text((x0 + 44, y), f"#{call_no:02d}", font=mono, fill=DIM, anchor="lm")
            sig = short_signature(e.get("tool_name"), e.get("tool_args"), limit=1)
            d.text((x0 + 84, y), ellipsize(f.get("mono_bold", 12), sig, 260), font=f.get("mono_bold", 12),
                   fill=SOFT, anchor="lm")
            feedback = e.get("feedback") or {}
            note = str(feedback.get("stop_reason") or "") if isinstance(feedback, dict) else ""
            d.text((x0 + 360, y), ellipsize(mono, note, 140), font=mono, fill=MUTED, anchor="lm")
            d.text((x1 - 20, y), f"{e['step_start']}→{e['step_end']}", font=mono, fill=DIM, anchor="rm")
        if not history:
            d.text((x0 + 20, y0 + 214), "—", font=mono, fill=DIM, anchor="lm")

    def _feedback_badges(self, d: ImageDraw.ImageDraw, event: dict, right: float, y: float) -> None:
        f = self.fonts
        font = f.get("bold", 11)
        feedback = event.get("feedback") if isinstance(event.get("feedback"), dict) else {}
        badges: list[tuple[str, tuple, str | None]] = []
        pose = feedback.get("pose_reached")
        if pose is True:
            badges.append(("POSE REACHED", GREEN, "check"))
        elif pose is False:
            badges.append(("POSE MISSED", RED, "cross"))
        elif event.get("call_success") is False:
            badges.append(("CALL FAILED", RED, "cross"))
        elif event.get("call_success") is True:
            badges.append(("OK", GREEN, "check"))
        if feedback.get("stop_reason"):
            badges.append((str(feedback["stop_reason"]).upper().replace("_", " ")[:22], AMBER, None))
        executed = feedback.get("executed_native_steps")
        if executed is not None:
            badges.append((f"+{executed} STEPS", MUTED, None))
        x = right
        for text, color, icon in badges:
            x0, _ = draw_pill(d, x, y, 22, text, font, color, lerp(color, PANEL, 0.85),
                              border=lerp(color, PANEL, 0.5), pad=9, icon=icon, align="right")
            x = x0 - 6

    def _draw_signature(self, d: ImageDraw.ImageDraw, event: dict, x0: int, y0: int, x1: int, y1: int) -> None:
        f = self.fonts
        mono = f.get("mono", 13)
        bold = f.get("mono_bold", 13)
        lh = 19
        name = str(event.get("tool_name") or "tool")
        args = parse_args_obj(event.get("tool_args"))
        lines: list[list[tuple[str, tuple]]] = []
        if isinstance(args, dict) and args:
            lines.append([(name, SYNTAX["call"]), ("(", SYNTAX["op"])])
            for key, value in args.items():
                if isinstance(value, str):
                    rendered, color = json.dumps(value, ensure_ascii=False), SYNTAX["string"]
                elif isinstance(value, (dict, list)):
                    rendered, color = json.dumps(_round_floats(value), ensure_ascii=False, separators=(", ", ": ")), SYNTAX["number"]
                elif isinstance(value, bool) or value is None:
                    rendered, color = json.dumps(value), SYNTAX["const"]
                else:
                    rendered, color = format_value(value), SYNTAX["number"]
                lines.append([("    " + str(key), SYNTAX["type"]), (" = ", SYNTAX["op"]), (rendered + ",", color)])
            lines.append([(")", SYNTAX["op"])])
        else:
            text = "" if args in (None, {}, "") else str(args)
            lines.append([(name, SYNTAX["call"]), ("(" + text + ")", SYNTAX["string"] if text else SYNTAX["op"])])
        max_lines = (y1 - y0) // lh
        if len(lines) > max_lines:
            lines = lines[: max_lines - 2] + [[("    …", DIM)], lines[-1]]
        d.rounded_rectangle((x0 - 6, y0 - 4, x1 + 6, y0 + len(lines) * lh + 4), radius=8, fill=PANEL_DARK)
        for row, parts in enumerate(lines):
            x = x0 + 4
            y = y0 + row * lh + lh / 2
            for k, (text, color) in enumerate(parts):
                font = bold if (row == 0 and k == 0) else mono
                avail = x1 - x
                if font.getlength(text) > avail:
                    text = ellipsize(font, text, avail)
                d.text((x, y), text, font=font, fill=color, anchor="lm")
                x += font.getlength(text)


def _round_floats(value: Any, digits: int = 3) -> Any:
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [_round_floats(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: _round_floats(v, digits) for k, v in value.items()}
    return value


# ─── Video output ────────────────────────────────────────────────────────────

def find_ffmpeg() -> str | None:
    override = os.environ.get("CODL_FFMPEG") or os.environ.get("IMAGEIO_FFMPEG_EXE")
    if override and Path(override).exists():
        return override
    try:
        import imageio_ffmpeg

        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and Path(path).exists():
            return path
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    return shutil.which("ffmpeg")


class VideoWriter:
    """Pipe raw RGB frames into ffmpeg's libx264 encoder."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], crf: int = 18, preset: str = "medium") -> None:
        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found: pip install imageio-ffmpeg, install ffmpeg, or set CODL_FFMPEG")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = self.path.with_name(f".{self.path.stem}.partial.mp4")
        command = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-movflags", "+faststart", "-r", f"{fps:g}", str(self.temp),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, image: Image.Image) -> None:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(image.tobytes())
        except BrokenPipeError as error:
            stderr = self.process.stderr.read().decode(errors="replace") if self.process.stderr else ""
            raise RuntimeError(f"ffmpeg exited early: {stderr.strip()}") from error

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode(errors="replace") if self.process.stderr else ""
        code = self.process.wait()
        if code != 0:
            self.temp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed ({code}): {stderr.strip()}")
        os.replace(self.temp, self.path)


def render_episode(episode: EpisodeData, output: Path | None, *, fps: float = 20.0, speed: float = 1.0,
                   max_frames: int | None = None, preview: Path | None = None, think_hold: float | None = None,
                   hold_end: float = 1.5, crf: int = 18, preset: str = "medium", quiet: bool = False) -> dict:
    fonts = Fonts()
    if think_hold is None:
        think_hold = DIRECT_THINK_HOLD_S if episode.mode == "direct" else 0.0
    renderer = AnnotatedRenderer(episode, fonts)
    renderer.think_hold_enabled = think_hold > 0
    frames, segments = build_schedule(episode.events, renderer.T, fps, episode.control_freq, speed, think_hold, hold_end)
    if max_frames:
        frames = frames[:max_frames]
    if not frames:
        raise RuntimeError("Nothing to render")
    preview_index = _preview_index(frames, episode, renderer)
    started = time.time()
    if output is None:
        # Preview only: warm up the scroll state on the preceding frames' event.
        image = renderer.render(frames[preview_index], preview_index)
        if preview:
            preview.parent.mkdir(parents=True, exist_ok=True)
            image.save(preview)
        return {"frames": 0, "preview": str(preview) if preview else None}
    writer = VideoWriter(output, fps, (WIDTH, HEIGHT), crf=crf, preset=preset)
    try:
        report_every = max(1, len(frames) // 10)
        for index, spec in enumerate(frames):
            image = renderer.render(spec, index)
            writer.write(image)
            if preview and index == preview_index:
                preview.parent.mkdir(parents=True, exist_ok=True)
                image.save(preview)
            if not quiet and (index % report_every == 0 or index == len(frames) - 1):
                print(f"[render] {output.name}: frame {index + 1}/{len(frames)} "
                      f"({(index + 1) / max(1e-6, time.time() - started):.1f} fps)", file=sys.stderr)
    except BaseException:
        writer.process.kill()
        writer.temp.unlink(missing_ok=True)
        raise
    writer.close()
    duration = len(frames) / fps
    sidecar = {
        "schema": "codl/render/v1",
        "video": output.name,
        "width": WIDTH, "height": HEIGHT, "fps": fps, "speed": speed,
        "control_freq": episode.control_freq, "total_steps": renderer.T,
        "frames": len(frames), "duration_s": round(duration, 3),
        "think_hold_s": think_hold, "hold_end_s": hold_end,
        "mode": episode.mode, "task": episode.task, "seed": episode.seed,
        "segments": [seg for seg in segments if seg[0] < duration],
        "segment_format": "[t0_s, t1_s, step_start, step_end_exclusive, event_index | -1 play | -2 end hold]",
        "fonts": fonts.describe(),
        "glyph_substitutions": fonts.substituted,
        "rendered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    sidecar_path = output.with_suffix(".render.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    if not quiet:
        print(f"[render] wrote {output} ({len(frames)} frames, {duration:.1f}s, "
              f"{output.stat().st_size / 1e6:.2f} MB) in {time.time() - started:.1f}s", file=sys.stderr)
    return sidecar


def _preview_index(frames: list[FrameSpec], episode: EpisodeData, renderer: AnnotatedRenderer) -> int:
    """Prefer a mid-episode frame where an event is running and reasoning is fully shown."""
    target = int(len(frames) * 0.55)
    for offset in range(len(frames)):
        for index in (target + offset, target - offset):
            if 0 <= index < len(frames):
                spec = frames[index]
                if spec.final or (spec.hold_phase is not None and spec.hold_phase < 0.9):
                    continue
                if renderer.active_event(spec.step, spec.event) is not None:
                    return index
    return min(target, len(frames) - 1)


# ─── Self-test fixtures ──────────────────────────────────────────────────────

GEN_CAN_SORT_SOURCE = '''"""Privileged planner: sort red/blue cans into their bins with both arms."""
from codl.collect import PrivilegedRunner, lift, offset

RED_BIN = (-0.18, 0.12, 1.02)
BLUE_BIN = (0.18, 0.12, 1.02)
APPROACH_Z = 0.10  # metres above the grasp point


def sort_can(runner, arm, can, bin_xyz):
    """Pick one can with `arm` and drop it above `bin_xyz`."""
    grasp = runner.object_pose(can).grasp_from_side(arm)
    pre_grasp = offset(grasp, dz=APPROACH_Z)

    # 1) approach from above, gripper open
    runner.move_tcp(arm, pre_grasp, gripper=1.0)
    runner.move_tcp(arm, grasp, gripper=1.0, speed=0.5)

    # 2) close and verify contact
    runner.set_gripper(arm, 0.0)
    runner.wait_contact(arm, can, timeout=0.6)

    # 3) lift, transfer, release
    runner.move_tcp(arm, lift(grasp, 0.12), gripper=0.0)
    runner.move_tcp(arm, offset(bin_xyz, dz=0.08), gripper=0.0)
    runner.set_gripper(arm, 1.0)
    runner.move_tcp(arm, offset(bin_xyz, dz=0.16), gripper=1.0)


def main(seed: int = 0) -> bool:
    runner = PrivilegedRunner("BimanualCanSortDual", seed=seed)
    runner.reset()
    sort_can(runner, "right", "red_can", RED_BIN)
    sort_can(runner, "left", "blue_can", BLUE_BIN)
    runner.home(both=True)
    return runner.success()


if __name__ == "__main__":
    main()
'''


def _interp_path(keys: dict[int, tuple[float, float]], T: int) -> np.ndarray:
    steps = sorted(keys)
    xs = np.interp(np.arange(T), steps, [keys[s][0] for s in steps])
    ys = np.interp(np.arange(T), steps, [keys[s][1] for s in steps])
    # Smoothstep-like easing by blurring the piecewise-linear path.
    kernel = np.ones(5) / 5
    pad = lambda a: np.convolve(np.pad(a, 2, mode="edge"), kernel, mode="valid")  # noqa: E731
    return np.stack([pad(xs), pad(ys)], axis=1)


def _synthetic_frames(T: int, ee: dict[str, np.ndarray], grip: dict[str, np.ndarray],
                      objects: list[dict]) -> dict[str, np.ndarray]:
    base = np.zeros((T, 240, 320, 3), np.uint8)
    wrists = {side: np.zeros((T, 160, 160, 3), np.uint8) for side in ("left", "right")}
    bases = {"left": (40, 236), "right": (280, 236)}
    colors = {"left": LEFT_ARM, "right": RIGHT_ARM}
    for t in range(T):
        img = Image.new("RGB", (320, 240), (32, 36, 44))
        d = ImageDraw.Draw(img)
        for y in range(0, 240, 4):
            d.rectangle((0, y, 320, y + 4), fill=lerp((26, 30, 38), (44, 48, 56), y / 240))
        d.polygon([(40, 80), (280, 80), (318, 236), (2, 236)], fill=(118, 92, 70))
        d.polygon([(40, 80), (280, 80), (282, 84), (38, 84)], fill=(140, 112, 86))
        for obj in objects:
            x, y = obj["path"][t]
            if obj.get("shape") == "rect":
                w, h = obj["size"]
                d.rounded_rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), radius=4, fill=obj["color"],
                                    outline=lerp(obj["color"], (0, 0, 0), 0.4), width=2)
            else:
                r = obj["size"]
                d.ellipse((x - r + 2, y - r / 2 + 6, x + r + 2, y + r / 2 + 8), fill=(70, 54, 40))
                d.rounded_rectangle((x - r, y - r * 1.6, x + r, y + r / 3), radius=int(r * 0.6), fill=obj["color"],
                                    outline=lerp(obj["color"], (255, 255, 255), 0.3), width=1)
        for side in ("left", "right"):
            bx, by = bases[side]
            x, y = ee[side][t]
            elbow = ((bx + x) / 2 + (-30 if side == "left" else 30), (by + y) / 2 - 30)
            d.line([(bx, by), elbow, (x, y - 14)], fill=(196, 200, 210), width=9, joint="curve")
            d.line([(bx, by), elbow, (x, y - 14)], fill=colors[side], width=3, joint="curve")
            gap = 4 + 10 * float(grip[side][t])
            d.rectangle((x - gap - 3, y - 14, x - gap, y + 4), fill=(225, 228, 235))
            d.rectangle((x + gap, y - 14, x + gap + 3, y + 4), fill=(225, 228, 235))
        base[t] = np.asarray(img)
        for side in ("left", "right"):
            w = Image.new("RGB", (160, 160), (52, 44, 36))
            wd = ImageDraw.Draw(w)
            ex, ey = ee[side][t]
            for obj in objects:
                ox, oy = obj["path"][t]
                dx, dy = (ox - ex) * 3.0 + 80, (oy - ey) * 3.0 + 96
                r = (obj["size"] if obj.get("shape") != "rect" else obj["size"][1]) * 2.2
                wd.ellipse((dx - r, dy - r, dx + r, dy + r), fill=obj["color"])
            gap = 18 + 40 * float(grip[side][t])
            wd.polygon([(80 - gap - 14, 160), (80 - gap, 112), (80 - gap + 6, 160)], fill=(215, 218, 226))
            wd.polygon([(80 + gap + 14, 160), (80 + gap, 112), (80 + gap - 6, 160)], fill=(215, 218, 226))
            wrists[side][t] = np.asarray(w)
    return {"base_camera": base, "left_wrist_camera": wrists["left"], "right_wrist_camera": wrists["right"]}


def _write_fixture_hdf5(path: Path, T: int, cameras: dict[str, np.ndarray], grip: dict[str, np.ndarray],
                        success_from: int, objects: dict[str, np.ndarray], extras: dict[str, np.ndarray]) -> None:
    import h5py

    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, T)
    joints = {side: np.stack([np.sin(2 * np.pi * (t * (k + 1) * 0.5 + (0.3 if side == "left" else 0.0))) * 0.4
                              for k in range(7)], axis=1).astype(np.float32) for side in ("left", "right")}
    actions = np.concatenate([joints["left"], grip["left"][:, None], joints["right"], grip["right"][:, None]],
                             axis=1).astype(np.float32)
    with h5py.File(path, "w") as handle:
        handle.attrs["schema"] = "cross_eef_sim/trajectory/v1"
        g = handle.create_group("traj_0")
        g["actions"] = actions
        g["success"] = np.arange(T) >= success_from
        g["rewards"] = (np.arange(T) >= success_from).astype(np.float32)
        for side in ("left", "right"):
            qpos = np.concatenate([joints[side], grip[side][:, None]], axis=1)
            g[f"obs/agent/{side}_qpos"] = qpos.astype(np.float32)
            qvel = np.gradient(qpos, axis=0) * 20.0 + rng.normal(0, 0.01, qpos.shape)
            g[f"obs/agent/{side}_qvel"] = qvel.astype(np.float32)
        for name, arr in cameras.items():
            g.create_dataset(f"obs/sensor_data/{name}/rgb", data=arr, compression="gzip", compression_opts=1)
        for name, pos in objects.items():
            g[f"privileged_info/objects/{name}/pos"] = pos.astype(np.float32)
            g[f"privileged_info/objects/{name}/quat"] = np.tile(np.array([1, 0, 0, 0], np.float32), (T, 1))
        for key, values in extras.items():
            g[f"privileged_info/extras/{key}"] = values.astype(np.float32)


def _write_metadata(path: Path, env_id: str, seed: int, T: int, success: bool, source: str) -> None:
    path.write_text(json.dumps({
        "env_info": {"env_id": env_id, "control_freq": 20},
        "source_type": source,
        "episodes": [{"episode_id": 0, "reset_kwargs": {"seed": seed}, "elapsed_steps": T, "success": success}],
    }, indent=2), encoding="utf-8")


def _privileged_fixture(out: Path) -> Path:
    T = 120
    stem = out / "CanSortDual_privileged_seed0"
    right = _interp_path({0: (250, 200), 18: (205, 118), 28: (205, 140), 40: (205, 140), 52: (205, 100),
                          64: (110, 104), 72: (110, 118), 80: (110, 96), 119: (250, 200)}, T)
    left = _interp_path({0: (70, 200), 70: (70, 200), 84: (128, 128), 90: (128, 152), 96: (128, 152),
                         104: (200, 108), 110: (200, 120), 119: (70, 200)}, T)
    grip = {"right": np.where((np.arange(T) >= 34) & (np.arange(T) < 72), 0.0, 1.0),
            "left": np.where((np.arange(T) >= 94) & (np.arange(T) < 110), 0.0, 1.0)}
    red = np.array([(205, 152)] * T, float)
    red[34:72] = right[34:72] + [0, 12]
    red[72:] = red[71]
    blue = np.array([(128, 164)] * T, float)
    blue[94:110] = left[94:110] + [0, 12]
    blue[110:] = blue[109]
    objects = [{"path": red, "color": (220, 64, 64), "size": 9}, {"path": blue, "color": (64, 120, 230), "size": 9}]
    cameras = _synthetic_frames(T, {"left": left, "right": right}, grip, objects)
    to_world = lambda p: np.stack([(p[:, 0] - 160) / 600, (240 - p[:, 1]) / 600, 1.0 + (160 - p[:, 1]) / 900], 1)  # noqa: E731
    _write_fixture_hdf5(Path(f"{stem}.hdf5"), T, cameras, grip, 104,
                        {"red_can": to_world(red), "blue_can": to_world(blue)}, {})
    _write_metadata(Path(f"{stem}.metadata.json"), "BimanualCanSortDual-v1", 0, T, True, "privileged_planner")
    source = GEN_CAN_SORT_SOURCE.splitlines()

    def line(code: str) -> int | None:
        return next((i + 1 for i, text in enumerate(source) if text.strip() == code), None)

    plan = [
        (0, 4, "reset", "runner.reset()", "Reset scene with seed 0", {}),
        (4, 18, "approach_red_can", "runner.move_tcp(arm, pre_grasp, gripper=1.0)", "Right arm moves above the red can", {"arm": "right"}),
        (18, 30, "descend_red_can", "runner.move_tcp(arm, grasp, gripper=1.0, speed=0.5)", "Descend to side grasp", {"dist_to_target_m": 0.031}),
        (30, 36, "grasp_red_can", "runner.set_gripper(arm, 0.0)", "Close right gripper", {}),
        (36, 40, "verify_contact", "runner.wait_contact(arm, can, timeout=0.6)", "Contact detected on both pads", {"contact": True}),
        (40, 52, "lift_red_can", "runner.move_tcp(arm, lift(grasp, 0.12), gripper=0.0)", "Lift red can 12 cm", {}),
        (52, 66, "transfer_red_can", "runner.move_tcp(arm, offset(bin_xyz, dz=0.08), gripper=0.0)", "Carry red can over the red bin", {}),
        (66, 72, "release_red_can", "runner.set_gripper(arm, 1.0)", "Release into the red bin", {}),
        (72, 84, "approach_blue_can", "runner.move_tcp(arm, pre_grasp, gripper=1.0)", "Left arm moves above the blue can", {"arm": "left"}),
        (84, 94, "grasp_blue_can", "runner.set_gripper(arm, 0.0)", "Close left gripper", {}),
        (94, 108, "transfer_blue_can", "runner.move_tcp(arm, offset(bin_xyz, dz=0.08), gripper=0.0)", "Carry blue can over the blue bin", {}),
        (108, 112, "release_blue_can", "runner.set_gripper(arm, 1.0)", "Release into the blue bin", {}),
        (112, 120, "home", "runner.home(both=True)", "Both arms return home", {}),
    ]
    events = []
    for start, end, stage, code, summary, telemetry in plan:
        events.append({"step_start": start, "step_end": end, "stage": stage, "kind": "script_line",
                       "line_no": line(code), "code": code,
                       "summary": summary, "telemetry": telemetry})
    timeline = {
        "schema": "codl/timeline/v1", "mode": "privileged", "task": "CanSortDual",
        "native_task": "BimanualCanSortDual", "seed": 0, "control_freq": 20.0, "success": True,
        "total_steps": T, "script_path": "scripts/collect/gen_can_sort.py", "script_source": source,
        "events": events,
    }
    Path(f"{stem}.timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    return Path(f"{stem}.hdf5")


def _direct_fixture(out: Path) -> Path:
    T = 100
    stem = out / "LiftTray_direct_seed3"
    left = _interp_path({0: (70, 200), 8: (70, 200), 30: (110, 150), 42: (110, 150), 60: (110, 130),
                         66: (110, 130), 85: (110, 96), 99: (110, 96)}, T)
    right = _interp_path({0: (250, 200), 8: (250, 200), 30: (210, 150), 42: (210, 150), 60: (210, 136),
                          66: (210, 136), 85: (210, 96), 99: (210, 96)}, T)
    closed = np.arange(T) >= 34
    grip = {"left": np.where(closed, 0.0, 1.0), "right": np.where(closed, 0.0, 1.0)}
    tray = np.array([(160, 158)] * T, float)
    tray[36:] = (left[36:] + right[36:]) / 2 + [0, 8]
    objects = [{"path": tray, "color": (200, 200, 190), "size": (120, 22), "shape": "rect"},
               {"path": tray + [0, -6], "color": (230, 180, 60), "size": 6}]
    cameras = _synthetic_frames(T, {"left": left, "right": right}, grip, objects)
    tray_world = np.stack([(tray[:, 0] - 160) / 600, (240 - tray[:, 1]) / 600, 1.0 + (158 - tray[:, 1]) / 400], 1)
    _write_fixture_hdf5(Path(f"{stem}.hdf5"), T, cameras, grip, 86, {"tray": tray_world}, {})
    _write_metadata(Path(f"{stem}.metadata.json"), "BimanualLiftTray-v1", 3, T, True, "direct_agent")

    run_dir = out / "runs" / "LiftTray_direct_seed3"
    run_dir.mkdir(parents=True, exist_ok=True)
    clock = [1_765_000_000.0]
    seq = [0]

    def record(kind: str, **fields: Any) -> dict:
        seq[0] += 1
        clock[0] += 0.7
        return {"type": kind, "timestamp": clock[0], "event_seq": seq[0], "session_id": "selftest", **fields}

    def receipt(native: int, executed: int, pose: bool | None, stop: str | None) -> dict:
        feedback = {"pose_reached": pose, "stop_reason": stop, "executed_native_steps": executed}
        return {"call_ok": True, "state": {"native_steps": native, "ended": False},
                "feedback": {k: v for k, v in feedback.items() if v is not None}}

    rows = [record("SessionStart", integration="crosseef", model="gpt-6.2-astra", task="Lift the tray with both arms.",
                   tool_event_source="execution")]
    turns = [
        ("**Locating the tray**\nThe tray lies centered on the table with a handle on each side. "
         "Before moving I will capture the scene to get metric handle positions.",
         "capture_scene", {"cameras": ["base_camera"]}, receipt(0, 0, None, None)),
        ("**Pre-grasp alignment**\nLeft handle ≈ [-0.17, 0.14, 1.03], right handle ≈ [0.17, 0.14, 1.03]. "
         "I'll move both grasp sites 4 cm outside the handles with open grippers, keeping yaw aligned to the tray edge.",
         "move", {"arms": {"left": [-0.21, 0.14, 1.03, 3.142, 0.0, 1.571],
                           "right": [0.21, 0.14, 1.03, 3.142, 0.0, -1.571]}, "gripper": "open"},
         receipt(30, 30, True, "pose_reached")),
        # Encrypted-reasoning turns (e.g. CodingPlan) record no text; the extractor traces them.
        ("",
         "gripper", {"arms": ["left", "right"], "opening": 0.0}, receipt(42, 12, None, "opening_reached")),
        ("**Synchronized lift**\nLift both arms 12 cm simultaneously; the tray should stay level.",
         "move", {"arms": {"left": [-0.17, 0.14, 1.15], "right": [0.17, 0.14, 1.15]}, "relative": False},
         receipt(60, 18, False, "stalled")),
        ("The lift stalled at +5 cm: the right arm lagged. Retry the remaining 7 cm with a slower synchronized profile.",
         "move", {"arms": {"left": [-0.17, 0.14, 1.15], "right": [0.17, 0.14, 1.15]}, "speed": 0.5},
         receipt(85, 25, True, "pose_reached")),
        ("",
         "capture_scene", {"cameras": ["base_camera", "left_wrist_camera"]}, receipt(85, 0, None, None)),
    ]
    for turn, (thought, name, args, output) in enumerate(turns, start=1):
        call_id = f"call_{turn:02d}"
        if thought:
            rows.append(record("ReasoningSummary", text=thought))
        rows.append(record("ToolCallBatch", batch_id=f"batch_{turn}", tool_names=[name],
                           tool_calls=[{"call_id": call_id, "name": name, "arguments": args}]))
        rows.append(record("ToolCall", call_id=call_id, batch_id=f"batch_{turn}", tool_name=name, arguments=args, turn=turn))
        rows.append(record("ToolResult", call_id=call_id, batch_id=f"batch_{turn}", tool_name=name, arguments=args,
                           success=True, output=output, step=turn, turn=turn))
    rows.append(record("AssistantText", text="The tray is lifted and level; task complete.", turn=7))
    rows.append(record("SessionEnd", success=True, task_success=True, turns=7, steps=T, tool_calls=len(turns)))
    with (run_dir / "trajectory.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (run_dir / "result.json").write_text(json.dumps({
        "task_success": True, "steps": T, "model": "gpt-6.2-astra", "task": "LiftTray", "seed": 3,
        "integration": "crosseef", "agent_backend": "codex", "turns_used": 7,
        "instruction": "Lift the tray with both arms.",
    }, indent=2), encoding="utf-8")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extract_direct_timeline import extract_timeline, write_timeline  # noqa: PLC0415

    timeline = extract_timeline(run_dir, hdf5=Path(f"{stem}.hdf5"))
    write_timeline(timeline, Path(f"{stem}.timeline.json"))
    return Path(f"{stem}.hdf5")


def self_test(out_dir: Path, fps: float, speed: float) -> int:
    try:
        import h5py  # noqa: F401
    except ImportError:
        print("[self-test] h5py is required to write fixtures", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = [_privileged_fixture(out_dir), _direct_fixture(out_dir)]
    (out_dir / "replay_verify_report.json").write_text(json.dumps({
        "schema": "codl/replay_verify/v1",
        "episodes": [{"hdf5": p.name, "verified": True, "max_qpos_err": 2.4e-6, "success_match": True}
                     for p in fixtures],
    }, indent=2), encoding="utf-8")
    ffmpeg = find_ffmpeg()
    failures = 0
    for path in fixtures:
        episode = load_episode(path)
        stem = path.with_suffix("")
        preview = Path(f"{stem}.preview.png")
        output = Path(f"{stem}.mp4") if ffmpeg else None
        if ffmpeg is None:
            print("[self-test] ffmpeg unavailable: writing preview PNG only", file=sys.stderr)
        info = render_episode(episode, output, fps=fps, speed=speed, preview=preview)
        checks = {"preview_png": preview.is_file() and preview.stat().st_size > 0}
        if output is not None:
            head = output.read_bytes()[:12] if output.is_file() else b""
            checks["mp4"] = output.is_file() and b"ftyp" in head
            checks["sidecar"] = output.with_suffix(".render.json").is_file()
        status = "OK" if all(checks.values()) else "FAIL"
        failures += status != "OK"
        print(f"[self-test] {status} {path.name}: mode={episode.mode} steps={episode.total_steps} "
              f"events={len(episode.events)} frames={info.get('frames')} checks={checks}")
    print(f"[self-test] fonts: {Fonts().describe()}")
    print(f"[self-test] outputs in {out_dir}")
    return 1 if failures else 0


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hdf5", type=Path, help="Episode HDF5 (cross_eef_sim/trajectory/v1)")
    parser.add_argument("--timeline", type=Path, help="Override <stem>.timeline.json")
    parser.add_argument("--metadata", type=Path, help="Override <stem>.metadata.json")
    parser.add_argument("--output", type=Path, help="Output MP4 path (default: <stem>.mp4)")
    parser.add_argument("--fps", type=float, default=20.0, help="Output video frame rate (default 20)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed relative to control rate")
    parser.add_argument("--max-frames", type=int, default=None, help="Render at most N frames")
    parser.add_argument("--preview-frame", type=Path, help="Also save a mid-episode frame as PNG")
    parser.add_argument("--preview-only", action="store_true", help="Only write --preview-frame, no MP4")
    parser.add_argument("--think-hold", type=float, default=None,
                        help=f"Seconds to freeze on each new model thought or trace "
                             f"(default {DIRECT_THINK_HOLD_S} direct, 0 privileged)")
    parser.add_argument("--hold-end", type=float, default=1.5, help="Seconds to hold the final frame")
    parser.add_argument("--model-label", default=None, help=f"Direct-mode model label (default {DEFAULT_MODEL_LABEL!r})")
    parser.add_argument("--crf", type=int, default=18, help="x264 quality (lower is better, default 18)")
    parser.add_argument("--preset", default="medium", help="x264 preset (default medium)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--self-test", type=Path, metavar="OUT_DIR",
                        help="Generate privileged + direct fixtures and render them into OUT_DIR")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test(args.self_test, args.fps, args.speed)
    if not args.hdf5:
        parser.error("--hdf5 is required (or use --self-test)")
    if args.speed <= 0 or args.fps <= 0:
        parser.error("--fps and --speed must be positive")
    episode = load_episode(args.hdf5, args.timeline, args.metadata, args.model_label)
    output = None if args.preview_only else (args.output or Path(f"{args.hdf5.with_suffix('')}.mp4"))
    if args.preview_only and not args.preview_frame:
        parser.error("--preview-only requires --preview-frame")
    render_episode(episode, output, fps=args.fps, speed=args.speed, max_frames=args.max_frames,
                   preview=args.preview_frame, think_hold=args.think_hold, hold_end=args.hold_end,
                   crf=args.crf, preset=args.preset, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
