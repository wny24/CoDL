"""Validate bundled file hashes; optionally render all four tasks in subprocesses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from uni_robot_agent.integrations.crosseef.tasks import TASKS, native_root


def render(task: str) -> None:
    import numpy as np
    from uni_robot_agent.integrations.crosseef.server import prepare

    adapter = prepare(SimpleNamespace(task=task, native_root=None, max_steps=1200,
        seed=0, run_id='bundle-validation', depth=True, cameras=['front', 'top']))
    try:
        observation = adapter.capture()
        for name, frame in observation.cameras.items():
            assert frame.rgb.shape == (480, 640, 3), (task, name, frame.rgb.shape)
            assert frame.rgb.std() > 0, (task, name, 'blank RGB')
            assert frame.depth_m is not None and np.isfinite(frame.depth_m).all()
            assert np.any(frame.depth_m > 0), (task, name, 'empty depth')
        print(f'{task}: RGB/depth capture passed', flush=True)
    finally:
        adapter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--task', choices=list(TASKS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.task:
        render(args.task)
        return
    root = native_root()
    manifest = json.loads((root / 'SHA256SUMS.json').read_text())
    for name, expected in manifest.items():
        path = root / name
        assert path.is_file() and not path.is_symlink(), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    print(f'Validated {len(manifest)} bundled files in {root}', flush=True)
    if args.render:
        for task in TASKS:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--task', task], check=True)


if __name__ == '__main__':
    main()
