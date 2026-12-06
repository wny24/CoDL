"""
PD joint position controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from gymnasium import spaces

from .base_controller import BaseController, ControllerConfig


@dataclass
class PDJointPosControllerConfig(ControllerConfig):
    """PD joint position controller config.

    ``normalize_action``: If True, the controller exposes a ``[-1, 1]`` action box and maps
    policy outputs to joint limits; requires finite low/high on every dimension.

    ``drive_modes``: Optional per-joint PhysX drive mode (``force`` or ``acceleration``).
    """

    lower: float | Sequence[float] | None = None
    upper: float | Sequence[float] | None = None
    flip_gripper: bool = False
    """Flip last (gripper) joint: target = lo+hi-action so larger action = more open."""
    gripper_kinematic: bool = False
    """Directly set gripper qpos each step (PD drive doesn't work for some prismatic joints)."""
    gripper_mimic_kinematic_only: bool = False
    """Use physical drive for the primary gripper joint and kinematically sync mimic joints only."""
    gripper_mimic_drive: bool = False
    """Drive mimic gripper joints with PD targets derived from the primary joint."""
    full_kinematic: bool = False
    """If True, use smoothed kinematic override for all controlled joints."""
    gripper_mimic_updates: list[tuple[int, int, float, float]] = ()
    """For kinematic gripper: (full_qpos_idx, primary_ctrl_idx, mult, offset) per mimic joint."""
    kinematic_max_qvel: float | Sequence[float] = 1.5
    """Per-joint max speed used by full_kinematic (rad/s or m/s)."""
    gripper_kinematic_max_qvel: float = 0.4
    """Max speed for kinematic gripper primary joint (rad/s or m/s)."""
    kinematic_update_qvel: bool = True
    """If True, set qvel from finite difference after kinematic qpos update."""
    stiffness: float | Sequence[float] = 1000.0
    damping: float | Sequence[float] = 10.0
    force_limit: float | Sequence[float] = 1e10
    friction: float | Sequence[float] = 0.0
    use_delta: bool = False
    use_target: bool = False
    interpolate: bool = False
    normalize_action: bool = False
    drive_modes: tuple[str, ...] | None = None


class PDJointPosController(BaseController):
    """PD joint position controller."""

    sets_target_qpos = True
    sets_target_qvel = False

    def __init__(self, config: PDJointPosControllerConfig, *args, **kwargs):
        self._target_qpos: np.ndarray | None = None
        self._start_qpos: np.ndarray | None = None
        self._step_size: np.ndarray | None = None
        self._step = 0
        super().__init__(config, *args, **kwargs)

    def _get_joint_limits(self) -> np.ndarray:
        """Get joint limits (n_joints, 2) as [low, high]."""
        try:
            qlimits = self.articulation.get_qlimits()
            if qlimits is not None:
                lim = np.asarray(qlimits)[self.active_joint_indices]
                if lim.ndim == 1:
                    lim = lim.reshape(-1, 2)
            else:
                lim = np.full(
                    (len(self.joints), 2), [-np.inf, np.inf], dtype=np.float32
                )
        except Exception:
            lim = np.full((len(self.joints), 2), [-np.inf, np.inf], dtype=np.float32)

        cfg = self.config
        if cfg.lower is not None:
            lim[:, 0] = np.broadcast_to(cfg.lower, len(self.joints))
        if cfg.upper is not None:
            lim[:, 1] = np.broadcast_to(cfg.upper, len(self.joints))
        return lim.astype(np.float32)

    def _initialize_action_space(self) -> None:
        limits = self._get_joint_limits()
        low = limits[:, 0]
        high = limits[:, 1]
        self.single_action_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def set_drive_property(self) -> None:
        cfg = self.config
        n = len(self.joints)
        stiffness = np.broadcast_to(cfg.stiffness, n)
        damping = np.broadcast_to(cfg.damping, n)
        force_limit = np.broadcast_to(cfg.force_limit, n)
        friction = np.broadcast_to(cfg.friction, n)
        full_kinematic = bool(cfg.full_kinematic)
        gripper_kinematic = bool(cfg.gripper_kinematic) and not full_kinematic
        mimic_only = bool(cfg.gripper_mimic_kinematic_only)
        gripper_ctrl_idx = (n - 1) if (gripper_kinematic and n > 0) else -1

        modes = cfg.drive_modes
        for i, joint in enumerate(self.joints):
            if full_kinematic or (i == gripper_ctrl_idx and not mimic_only):
                # Kinematic override updates qpos/qvel directly; disable PD force on these joints.
                joint.set_drive_property(0.0, 0.0, force_limit=0.0)
            else:
                md = "force"
                if modes is not None and i < len(modes):
                    md = str(modes[i])
                if md not in ("force", "acceleration"):
                    md = "force"
                joint.set_drive_property(
                    float(stiffness[i]),
                    float(damping[i]),
                    force_limit=float(force_limit[i]),
                    mode=md,
                )
            joint.set_friction(float(friction[i]))
        if bool(getattr(cfg, "gripper_mimic_drive", False)):
            self._set_mimic_drive_property(stiffness, damping, force_limit, friction)

    def _set_drive_targets(self, targets: np.ndarray) -> None:
        """Set drive targets on controlled joints."""
        targets = np.asarray(targets, dtype=np.float32).flatten()
        for i, joint in enumerate(self.joints):
            if i < len(targets):
                joint.set_drive_target(float(targets[i]))

    def reset(self) -> None:
        super().reset()
        self._step = 0
        q = self.qpos
        self._start_qpos = q.copy()
        self._target_qpos = q.copy()

    def set_action(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32).flatten()
        action = self._denormalize_action_if_needed(action)
        self._step = 0
        if self._target_qpos is not None:
            self._start_qpos = self._target_qpos.copy()
        else:
            self._start_qpos = self.qpos.copy()

        cfg = self.config
        if cfg.use_delta:
            if cfg.use_target and self._target_qpos is not None:
                self._target_qpos = self._target_qpos + action
            else:
                self._target_qpos = self._start_qpos + action
        else:
            self._target_qpos = action.copy()

        if cfg.flip_gripper and len(self._target_qpos) > 0:
            limits = self._get_joint_limits()
            for i, name in enumerate(cfg.joint_names):
                if not (
                    name == "drive_joint"
                    or name.endswith("_finger_joint")
                    or name.endswith("_knuckle_joint")
                ):
                    continue
                lo, hi = float(limits[i, 0]), float(limits[i, 1])
                if np.isfinite(lo) and np.isfinite(hi):
                    self._target_qpos[i] = lo + hi - self._target_qpos[i]

        # Sanitize: replace NaN/inf with current pose to prevent physics explosion
        bad = ~np.isfinite(self._target_qpos)
        if np.any(bad):
            self._target_qpos = np.where(bad, self._start_qpos, self._target_qpos)

        if cfg.interpolate:
            self._step_size = (self._target_qpos - self._start_qpos) / self._sim_steps
            bad_step = ~np.isfinite(self._step_size)
            if np.any(bad_step):
                self._step_size = np.where(bad_step, 0.0, self._step_size)
        else:
            self._set_drive_targets(self._target_qpos)
            if bool(getattr(cfg, "gripper_mimic_drive", False)):
                self._set_mimic_drive_targets(self._target_qpos)

    def before_simulation_step(self) -> None:
        self._step += 1
        cfg = self.config
        if cfg.interpolate and self._step_size is not None:
            targets = self._start_qpos + self._step_size * self._step
        else:
            targets = self._target_qpos
        if targets is None:
            return
        targets = np.asarray(targets, dtype=np.float32).flatten()
        # Sanitize targets to prevent physics explosion (robot disappearing)
        cur = self.qpos
        if len(cur) == len(targets):
            bad = ~np.isfinite(targets)
            if np.any(bad):
                targets = np.where(bad, cur, targets)
        if cfg.full_kinematic and len(targets) > 0:
            self._apply_full_kinematic(targets)
        elif getattr(cfg, "gripper_mimic_drive", False) and len(targets) > 0:
            self._set_drive_targets(targets)
            self._set_mimic_drive_targets(targets)
        elif cfg.gripper_kinematic and cfg.gripper_mimic_kinematic_only and len(targets) > 0:
            self._apply_kinematic_gripper_mimics_only(targets)
        elif cfg.gripper_kinematic and len(targets) > 0:
            self._apply_kinematic_gripper_only(targets)
        else:
            self._set_drive_targets(targets)

    def _limit_delta_by_qvel(
        self,
        current: np.ndarray,
        targets: np.ndarray,
        max_qvel: float | Sequence[float],
    ) -> np.ndarray:
        """Return velocity-limited qpos delta for one simulation step."""
        n = len(current)
        qvel_limit = np.broadcast_to(max_qvel, n).astype(np.float64)
        qvel_limit = np.maximum(qvel_limit, 0.0)
        dt = max(float(self._sim_timestep), 1e-6)
        max_step = qvel_limit * dt
        return np.clip(targets - current, -max_step, max_step)

    def _set_mimic_drive_property(
        self,
        stiffness: np.ndarray,
        damping: np.ndarray,
        force_limit: np.ndarray,
        friction: np.ndarray,
    ) -> None:
        """Give excluded mimic joints physical drives matching their primary joint."""
        if not self.config.gripper_mimic_updates:
            return
        all_joints = self.articulation.get_active_joints()
        modes = self.config.drive_modes
        for (
            mimic_full_idx,
            prim_ctrl_idx,
            _,
            _,
        ) in self.config.gripper_mimic_updates:
            if not (0 <= mimic_full_idx < len(all_joints)):
                continue
            if not (0 <= prim_ctrl_idx < len(self.joints)):
                continue
            md = "force"
            if modes is not None and prim_ctrl_idx < len(modes):
                md = str(modes[prim_ctrl_idx])
            if md not in ("force", "acceleration"):
                md = "force"
            joint = all_joints[mimic_full_idx]
            joint.set_drive_property(
                float(stiffness[prim_ctrl_idx]),
                float(damping[prim_ctrl_idx]),
                force_limit=float(force_limit[prim_ctrl_idx]),
                mode=md,
            )
            joint.set_friction(float(friction[prim_ctrl_idx]))

    def _set_mimic_drive_targets(self, targets: np.ndarray) -> None:
        """Set physical drive targets for excluded mimic joints."""
        if not self.config.gripper_mimic_updates:
            return
        all_joints = self.articulation.get_active_joints()
        targets = np.asarray(targets, dtype=np.float32).flatten()
        for (
            mimic_full_idx,
            prim_ctrl_idx,
            mult,
            offset,
        ) in self.config.gripper_mimic_updates:
            if not (0 <= mimic_full_idx < len(all_joints)):
                continue
            if not (0 <= prim_ctrl_idx < len(targets)):
                continue
            all_joints[mimic_full_idx].set_drive_target(
                float(targets[prim_ctrl_idx]) * float(mult) + float(offset)
            )

    def _apply_full_kinematic(self, targets: np.ndarray) -> None:
        """Smooth full-articulation kinematic override with speed limit."""
        full_qpos = np.array(self.articulation.get_qpos(), dtype=np.float64)
        prev_qpos = full_qpos.copy()

        idx = np.asarray(self.active_joint_indices, dtype=np.int32)
        cur = full_qpos[idx]
        tgt = np.asarray(targets, dtype=np.float64).flatten()[: len(idx)]
        delta = self._limit_delta_by_qvel(cur, tgt, self.config.kinematic_max_qvel)
        full_qpos[idx] = cur + delta
        for (
            mimic_full_idx,
            prim_ctrl_idx,
            mult,
            offset,
        ) in self.config.gripper_mimic_updates:
            if 0 <= prim_ctrl_idx < len(idx):
                full_qpos[mimic_full_idx] = float(
                    full_qpos[idx[prim_ctrl_idx]] * mult + offset
                )
        self.articulation.set_qpos(full_qpos)
        if self.config.kinematic_update_qvel:
            full_qvel = self.articulation.get_qvel()
            if full_qvel is not None:
                full_qvel = np.array(full_qvel, dtype=np.float64)
                dt = max(float(self._sim_timestep), 1e-6)
                full_qvel[idx] = (full_qpos[idx] - prev_qpos[idx]) / dt
                for mimic_full_idx, _, _, _ in self.config.gripper_mimic_updates:
                    full_qvel[mimic_full_idx] = (
                        full_qpos[mimic_full_idx] - prev_qpos[mimic_full_idx]
                    ) / dt
                self.articulation.set_qvel(full_qvel)

    def _apply_kinematic_gripper_only(self, targets: np.ndarray) -> None:
        """Use PD targets for arm joints and kinematic override only on the primary gripper joint."""
        self._set_drive_targets(targets)
        if len(targets) == 0:
            return

        full_qpos = np.array(self.articulation.get_qpos(), dtype=np.float64)
        prev_qpos = full_qpos.copy()

        prim_ctrl_idx = len(targets) - 1
        prim_full_idx = int(self.active_joint_indices[prim_ctrl_idx])
        cur = np.array([full_qpos[prim_full_idx]], dtype=np.float64)
        tgt = np.array([float(targets[prim_ctrl_idx])], dtype=np.float64)
        delta = self._limit_delta_by_qvel(
            cur, tgt, self.config.gripper_kinematic_max_qvel
        )
        full_qpos[prim_full_idx] = cur[0] + delta[0]

        for (
            mimic_full_idx,
            map_prim_ctrl_idx,
            mult,
            offset,
        ) in self.config.gripper_mimic_updates:
            if map_prim_ctrl_idx == prim_ctrl_idx:
                full_qpos[mimic_full_idx] = float(
                    full_qpos[prim_full_idx] * mult + offset
                )

        self.articulation.set_qpos(full_qpos)
        if self.config.kinematic_update_qvel:
            full_qvel = self.articulation.get_qvel()
            if full_qvel is not None:
                full_qvel = np.array(full_qvel, dtype=np.float64)
                dt = max(float(self._sim_timestep), 1e-6)
                full_qvel[prim_full_idx] = (
                    full_qpos[prim_full_idx] - prev_qpos[prim_full_idx]
                ) / dt
                for (
                    mimic_full_idx,
                    map_prim_ctrl_idx,
                    _,
                    _,
                ) in self.config.gripper_mimic_updates:
                    if map_prim_ctrl_idx == prim_ctrl_idx:
                        full_qvel[mimic_full_idx] = (
                            full_qpos[mimic_full_idx] - prev_qpos[mimic_full_idx]
                        ) / dt
                self.articulation.set_qvel(full_qvel)

    def _apply_kinematic_gripper_mimics_only(self, targets: np.ndarray) -> None:
        """Physically drive the primary gripper joint and sync mimic joints to its current qpos."""
        self._set_drive_targets(targets)
        if len(targets) == 0 or not self.config.gripper_mimic_updates:
            return

        full_qpos = np.array(self.articulation.get_qpos(), dtype=np.float64)
        prev_qpos = full_qpos.copy()
        prim_ctrl_idx = len(targets) - 1
        prim_full_idx = int(self.active_joint_indices[prim_ctrl_idx])
        primary_qpos = float(full_qpos[prim_full_idx])

        for (
            mimic_full_idx,
            map_prim_ctrl_idx,
            mult,
            offset,
        ) in self.config.gripper_mimic_updates:
            if map_prim_ctrl_idx == prim_ctrl_idx:
                full_qpos[mimic_full_idx] = primary_qpos * mult + offset

        self.articulation.set_qpos(full_qpos)
        if self.config.kinematic_update_qvel:
            full_qvel = self.articulation.get_qvel()
            if full_qvel is not None:
                full_qvel = np.array(full_qvel, dtype=np.float64)
                dt = max(float(self._sim_timestep), 1e-6)
                for (
                    mimic_full_idx,
                    map_prim_ctrl_idx,
                    _,
                    _,
                ) in self.config.gripper_mimic_updates:
                    if map_prim_ctrl_idx == prim_ctrl_idx:
                        full_qvel[mimic_full_idx] = (
                            full_qpos[mimic_full_idx] - prev_qpos[mimic_full_idx]
                        ) / dt
                self.articulation.set_qvel(full_qvel)

    def get_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if self.config.use_target and self._target_qpos is not None:
            state["target_qpos"] = self._target_qpos.copy()
        if self.config.interpolate:
            state["interpolate_step"] = int(self._step)
            if self._step_size is not None:
                state["step_size"] = self._step_size.copy()
            if self._start_qpos is not None:
                state["start_qpos"] = self._start_qpos.copy()
        return state

    def set_state(self, state: dict[str, Any]) -> None:
        if self.config.use_target and "target_qpos" in state:
            self._target_qpos = np.asarray(
                state["target_qpos"], dtype=np.float32
            ).copy()
        if self.config.interpolate:
            if "interpolate_step" in state:
                self._step = int(state["interpolate_step"])
            if "step_size" in state:
                self._step_size = np.asarray(
                    state["step_size"], dtype=np.float32
                ).copy()
            if "start_qpos" in state:
                self._start_qpos = np.asarray(
                    state["start_qpos"], dtype=np.float32
                ).copy()


# Bind controller class to config
PDJointPosControllerConfig.controller_cls = PDJointPosController
