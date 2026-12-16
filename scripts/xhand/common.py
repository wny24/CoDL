"""Shared XHAND simulation, data and camera conventions."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS_TEXT = {
    "Handover": "Transfer the can from the starting bin to the target bin.",
    "CanSortDual": "Place both cans in the bins of matching colors.",
    "LaptopCleanup": "Put the mouse on the keyboard and close the laptop.",
    "LiftTray": "Lift the tray above the table.",
}
HORIZONS = {
    "Handover": 800,
    "CanSortDual": 1800,
    "LaptopCleanup": 1200,
    "LiftTray": 300,
}
# Frozen before training. Split complete trajectory families where identifiable.
RESERVED = {
    "Handover": ((12, 26, 27, 3, 8), (11, 2, 4)),
    "CanSortDual": ((9, 12, 24, 42), (1, 19)),
    "LaptopCleanup": ((4, 26, 29), (2, 10, 35)),
    "LiftTray": ((3, 16, 28), (2, 32)),
}
COUNTS = {"Handover": 27, "CanSortDual": 22, "LaptopCleanup": 18, "LiftTray": 13}
NAME = os.environ.get("XHAND_TASK", "Handover")
TASK = TASKS_TEXT[NAME]
RAW = ROOT / "datasets/data-xhand" / NAME
SLUG = NAME.lower()
DATA = ROOT / "datasets" / f"act-{SLUG}"
OUT = ROOT / "outputs/p1" if NAME == "Handover" else ROOT / "outputs/p2" / NAME
FPS = 20
W = int(os.environ.get("XHAND_WIDTH", "192"))
if W not in (192, 320) or (W == 320 and NAME != "LaptopCleanup"):
    raise ValueError("Unsupported XHAND camera size")
H = W * 3 // 4
BASE_DATA = DATA
if W == 320:
    SLUG += "-320"
    DATA = ROOT / "datasets" / f"act-{SLUG}"
RGB = "observation.images.base"
STATE = "observation.state"


def split_of(seed):
    val, test = RESERVED[NAME]
    return "val" if seed in val else "test" if seed in test else "train"


def manifest():
    rows = json.loads((BASE_DATA / "episodes.json").read_text())
    seeds = {row["seed"] for row in rows}
    if (
        len(rows) != COUNTS[NAME]
        or len(seeds) != len(rows)
        or not set(RESERVED[NAME][0] + RESERVED[NAME][1]).issubset(seeds)
        or any(split_of(r["seed"]) != r["split"] for r in rows)
    ):
        raise ValueError("Unexpected corpus or seed split")
    return rows
