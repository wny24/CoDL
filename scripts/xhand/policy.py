"""Official LeRobot ACT policy and processors, with local training-only stats."""

import json

import torch
from common import NAME, RGB, STATE
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors


def processors(model, path):
    stats = json.loads((path / "stats.json").read_text())
    stats = {
        key: {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in stats[key].items()
            if k in ("mean", "std")
        }
        for key in (STATE, RGB, "action")
    }
    return make_act_pre_post_processors(model.config, stats)


def load(path):
    setup = json.loads((path / "setup.json").read_text())
    if setup.get("task", "Handover") != NAME:
        raise ValueError("Checkpoint does not match XHAND_TASK")
    model = ACTPolicy.from_pretrained(path, local_files_only=True, strict=True)
    model.eval()
    return model, *processors(model, path)
