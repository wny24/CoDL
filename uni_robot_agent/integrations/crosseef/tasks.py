"""Public task names and their native, unchanged success predicates."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile

ROBOT = 'xarm7_g2_gripper'
TASKS = {
    'CanSortDual': ('BimanualCanSortDual', 'can_sort',
        'First use the right arm to grasp the red can around the middle of its body and '
        'place it in the red bin on the left. Release it and confirm it is resting inside '
        'the bin. Then use the left arm to grasp the blue can around the middle of its '
        'body and place it in the blue bin on the right. Do not reverse this order or '
        'manipulate both cans at the same time. Throughout the entire task, keep the line '
        'connecting the two contact pads of each gripper horizontal.'),
    'LaptopCleanup': ('BimanualLaptopCleanup', 'laptop_cleanup',
        'First close the laptop screen completely so the lid is flat, then grasp the mouse '
        'and place it cleanly on top of the closed laptop lid.'),
    'LiftTray': ('BimanualLiftTray', 'lift_tray',
        'Use both grippers to lift the tray by its handles so its bottom is more than 5 cm above the table.'),
    'Handover': ('BimanualTransport', 'transport',
        'Transfer the can from the start bin to the target bin using a handover between the arms. '
        'For this 50 mm rigid can, avoid slamming gripper=0.0 (which can pop it sideways): pre-close around '
        '0.55 then pinch gently around 0.50-0.52, keep the grip continuously closed during lift, carry, and '
        'handover (secure the receiving grasp before opening the giving gripper), and release inside the target bin.'),
}


def task_name(value: str) -> str:
    query = value.strip().casefold()
    aliases = {'cansort': 'CanSortDual', 'transport': 'Handover'}
    if query in aliases:
        return aliases[query]
    for name, (native, _, _) in TASKS.items():
        if query in (name.casefold(), native.casefold()):
            return name
    raise ValueError(f'Unknown Cross-EEF task {value!r}; choose {", ".join(TASKS)}')


def native_root(path=None) -> Path:
    root = (Path(path).expanduser() if path is not None else Path(__file__).parent / 'native').resolve(strict=True)
    required = ['src/cross_eef_sim/envs/base.py',
                'assets/robots/xarm7_g2_gripper/xarm7_with_gripper.urdf']
    required += [f'src/cross_eef_sim/envs/tasks/{item[1]}.py' for item in TASKS.values()]
    for relative in required:
        if not (root / relative).is_file():
            raise ValueError(f'Missing Cross-EEF source/asset: {relative}')
    return root


def load_native(path: str | Path | None = None) -> Path:
    """Select the bundled (or explicitly adopted) native source before importing it."""
    root = native_root(path)
    source = str(root / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    import cross_eef_sim
    if not Path(cross_eef_sim.__file__).resolve().is_relative_to(root):
        raise ValueError('A different Cross-EEF checkout was imported')
    return root


@contextmanager
def native_episode(task: str, seed: int, horizon: int, *, render: bool,
                   control_freq: float = 20.0, compensate_coriolis_centrifugal: bool = True):
    """A seeded PD episode for one collector/replay process, with private mesh scratch."""
    load_native()
    previous_render = os.environ.get('CROSS_EEF_SIM_NO_RENDER')
    with tempfile.TemporaryDirectory(prefix='crosseef-') as scratch:
        env = None
        try:
            if not render:
                os.environ['CROSS_EEF_SIM_NO_RENDER'] = '1'
            from cross_eef_sim.envs.factory import EnvironmentFactory
            env = EnvironmentFactory().create_env(
                TASKS[task_name(task)][0], robot_combination=ROBOT, left_robot_combination=ROBOT,
                right_robot_combination=ROBOT, controller_type='pd', horizon=horizon,
                control_freq=control_freq, compensate_coriolis_centrifugal=compensate_coriolis_centrifugal)
            # Native tiled-box meshes use a deterministic filename in gettempdir().
            previous_tmp = tempfile.tempdir
            try:
                tempfile.tempdir = scratch
                env.reset(seed=seed)
            finally:
                tempfile.tempdir = previous_tmp
            yield env
        finally:
            if env is not None:
                env.agent = None
                env.robots = []
                env.scene = None
            if previous_render is None:
                os.environ.pop('CROSS_EEF_SIM_NO_RENDER', None)
            else:
                os.environ['CROSS_EEF_SIM_NO_RENDER'] = previous_render
