# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for the D1H jump-and-spin skill.

The task is a fixed skill rather than a velocity-tracking task: the robot
stands, loads, jumps, spins about the yaw axis in the air and lands softly.
Instead of adding a custom command term, every term is gated by the episode
clock (``episode_length_buf * step_dt``), so the phase information the policy
needs is supplied by ``mdp.phase`` and the reward timeline is fully determined
by the env config.

All functions follow the Isaac Lab reward signature
``func(env, **params) -> torch.Tensor`` of shape ``(num_envs,)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _time(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Elapsed episode time in seconds, shape ``(num_envs,)``."""
    return env.episode_length_buf.float() * env.step_dt


def _in_window(env: ManagerBasedRLEnv, t_start: float, t_end: float) -> torch.Tensor:
    """1.0 while ``t_start <= t < t_end``, else 0.0."""
    t = _time(env)
    return ((t >= t_start) & (t < t_end)).float()


def _upright(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, threshold: float = 0.7
) -> torch.Tensor:
    """Soft upright factor in ``[0, 1]`` (1 when perfectly upright).

    ``threshold`` is the value of ``-projected_gravity_z`` at which the factor
    reaches one, i.e. the maximum tilt that is still considered upright. A
    tight threshold (e.g. 0.98, ~11 deg) is used for the crouch reward so the
    policy cannot "crouch" by folding forward until it falls.
    """
    gravity_z = env.scene[asset_cfg.name].data.projected_gravity_b[:, 2]
    return torch.clamp(-gravity_z, 0.0, threshold) / threshold


def _feet_contact_mask(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Per-foot contact mask, shape ``(num_envs, num_feet)``."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history
    contact = torch.norm(forces[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    return contact > threshold


def _feet_in_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """True when any foot body measured a contact force above ``threshold``."""
    return _feet_contact_mask(env, sensor_cfg, threshold).any(dim=1)


def _recent_landing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    min_air_time: float,
    max_contact_time: float,
) -> torch.Tensor:
    """True for a foot that just touched down after a real flight.

    ``last_air_time`` is only non-zero once a flight has ended, and
    ``current_contact_time`` grows once contact is re-established, so requiring
    both keeps the landing reward from being collected while standing still or
    while still airborne.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = _feet_contact_mask(env, sensor_cfg, threshold)
    last_air = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    fresh_landing = (last_air > min_air_time) & (contact_time < max_contact_time)
    return (in_contact & fresh_landing).any(dim=1)


def window_base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise base height error only inside a time window."""
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    return error * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def _has_flown(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_air_time: float = 0.15
) -> torch.Tensor:
    """True once some wheel-foot has completed a flight of ``min_air_time``.

    ``last_air_time`` is only set at touchdown, so this is a per-episode
    "the robot really left the ground" flag. It is used to gate the recovery
    rewards: without it, standing (or crouching) through the whole episode
    pays almost as much as a successful jump.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    return (last_air > min_air_time).any(dim=1)


def window_base_height_exp(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    t_start: float,
    t_end: float,
    upright_threshold: float = 0.7,
    gate_sensor_cfg: SceneEntityCfg | None = None,
    min_air_time: float = 0.15,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward holding the nominal height inside a time window.

    This is the only sustained positive reward available before the jump. It
    prevents the degenerate "fall over quickly to stop collecting penalties"
    optimum that a purely penalty-based stand phase would create.

    If ``gate_sensor_cfg`` is given the reward only pays after a real flight,
    which removes the "crouch and wait" local optimum in the recovery phase.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    reward = torch.exp(-error / std**2)
    reward = reward * _in_window(env, t_start, t_end) * _upright(env, asset_cfg, upright_threshold)
    if gate_sensor_cfg is not None:
        reward = reward * _has_flown(env, gate_sensor_cfg, min_air_time).float()
    return reward


def window_height_linear_reward(
    env: ManagerBasedRLEnv,
    base_height: float,
    max_height: float,
    t_start: float,
    t_end: float,
    upright_threshold: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear reward for raising the base between ``base_height`` and ``max_height``.

    A Gaussian height reward has a vanishing gradient far away from its target,
    so a policy that crouches deeply cannot feel it. This linear form keeps a
    constant "push up" gradient exactly inside the launch window.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2]
    reward = torch.clamp((height - base_height) / (max_height - base_height), 0.0, 1.0)
    return reward * _in_window(env, t_start, t_end) * _upright(env, asset_cfg, upright_threshold)


def window_flat_orientation_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise the horizontal gravity component inside a time window.

    Same quantity as the inherited ``flat_orientation_l2`` term, but restricted
    to the crouch/launch phase where a tilted torso must be strongly rejected.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b
    return torch.sum(torch.square(gravity[:, :2]), dim=1) * _in_window(env, t_start, t_end)


def upright_alive_reward(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    min_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Small dense survival reward between the stand and recovery phases.

    Without it, the only signal between the launch window and the landing
    window is negative, which makes "fall over and end the episode" the
    optimal behaviour. The reward is one when the base is upright and above
    ``min_height`` and fades smoothly as the robot tips.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 1.0)
    high_enough = (asset.data.root_pos_w[:, 2] > min_height).float()
    return upright * high_enough * _in_window(env, t_start, t_end)


def window_lin_vel_z_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise vertical base velocity inside a time window (ground phases).

    Uses the **world** frame: the body-frame z velocity also picks up motion
    caused by pitching/rolling, which is exactly the behaviour we do not want
    to reward or penalise by accident.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_w[:, 2]) * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def window_lin_vel_xy_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise horizontal base velocity inside a time window (recovery phase)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    return error * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def takeoff_velocity_reward(
    env: ManagerBasedRLEnv,
    min_speed: float,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward upward base velocity above ``min_speed`` during the launch window.

    Must use the world frame: with ``root_lin_vel_b`` a robot that pitches over
    while standing still produces a positive body-z velocity, and the policy
    learns to lean until it falls instead of pushing off the ground.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    upward_speed = torch.clamp(asset.data.root_lin_vel_w[:, 2] - min_speed, min=0.0)
    return upward_speed * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def apex_height_exp(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward reaching ``target_height`` near the apex, only while airborne."""
    asset: RigidObject = env.scene[asset_cfg.name]
    airborne = (~_feet_in_contact(env, sensor_cfg, threshold)).float()
    error = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    reward = torch.exp(-error / std**2)
    return reward * airborne * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def air_yaw_rate_reward(
    env: ManagerBasedRLEnv,
    target_rate: float,
    t_start: float,
    t_end: float,
    min_height: float,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward yaw rate in the air, normalised by ``target_rate``.

    The reward is only active when both feet are off the ground and the base is
    above ``min_height``, so it cannot be farmed by spinning on the wheels
    before takeoff. It saturates at ``target_rate``; a linear form (instead of a
    Gaussian) keeps a usable gradient while the robot is still far from the
    target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    airborne = (~_feet_in_contact(env, sensor_cfg, threshold)) & (asset.data.root_pos_w[:, 2] > min_height)
    yaw_rate = asset.data.root_ang_vel_w[:, 2].abs()
    reward = torch.clamp(yaw_rate / target_rate, max=1.0)
    return reward * airborne.float() * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def launch_velocity_reward(
    env: ManagerBasedRLEnv,
    up_gain: float,
    down_gain: float,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Asymmetric vertical-velocity reward for the push-off window.

    ``+up_gain * max(vz, 0)`` pays for the up-stroke only, while
    ``-down_gain * max(-vz, 0)`` punishes the down-stroke. A symmetric L2
    penalty cannot do this: it also punishes the very motion the push is made
    of. With the asymmetric pair, "raise the base slowly and hold" earns almost
    nothing (its velocity is tiny), a real leg extension earns a lot, and
    bouncing up and down nets out.

    Uses the world frame: with the body frame a robot that pitches over while
    standing still produces a positive body-z velocity, and the policy learns to
    lean until it falls instead of pushing off the ground.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    vz = asset.data.root_lin_vel_w[:, 2]
    reward = up_gain * torch.clamp(vz, min=0.0) - down_gain * torch.clamp(-vz, min=0.0)
    return reward * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def ground_yaw_rate_reward(
    env: ManagerBasedRLEnv,
    target_rate: float,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward building yaw rate on the ground before takeoff.

    D1H has no yaw joint and its wheel spin axis is lateral, so no yaw torque
    can be produced while airborne. The only way to spin in the air is to build
    the yaw rate with differential wheel drive while the wheels still have
    grip; with no external yaw torque in flight that rate is then conserved.
    This term therefore only pays while both feet are on the ground, and it
    saturates at ``target_rate`` (linear, so there is a gradient from zero).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    in_contact = _feet_in_contact(env, sensor_cfg, threshold)
    yaw_rate = asset.data.root_ang_vel_w[:, 2].abs()
    reward = torch.clamp(yaw_rate / target_rate, max=1.0)
    return reward * in_contact.float() * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def soft_landing_reward(
    env: ManagerBasedRLEnv,
    target_height: float,
    std_height: float,
    std_vel_z: float,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    min_air_time: float = 0.15,
    max_contact_time: float = 0.25,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward touching down softly after a real flight.

    ``last_air_time`` must exceed ``min_air_time`` (the robot actually left the
    ground) and the touchdown must be recent (``current_contact_time`` below
    ``max_contact_time``), so a policy that never jumps cannot collect this
    reward by standing still.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    height_error = torch.square(asset.data.root_pos_w[:, 2] - target_height) / std_height**2
    velocity_error = torch.square(asset.data.root_lin_vel_w[:, 2]) / std_vel_z**2
    reward = torch.exp(-(height_error + velocity_error))
    landed = _recent_landing(env, sensor_cfg, threshold, min_air_time, max_contact_time).float()
    return reward * landed * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def yaw_stop_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    sensor_cfg: SceneEntityCfg,
    min_air_time: float = 0.15,
    max_contact_time: float = 0.5,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise residual yaw rate right after a landing.

    Gating on a *recent* landing (instead of any contact) keeps the penalty
    from fighting a deliberate ground spin-up before takeoff, while still
    teaching the policy to brake the spin before touchdown.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    landed = _recent_landing(env, sensor_cfg, threshold, min_air_time, max_contact_time).float()
    return torch.square(asset.data.root_ang_vel_w[:, 2]) * landed * (_time(env) >= t_start).float()


def yaw_angle_reward(
    env: ManagerBasedRLEnv,
    target_angle: float,
    std: float,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    min_air_time: float = 0.10,
    max_contact_time: float = 0.60,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward the yaw angle reached *at touchdown*, i.e. the skill objective.

    The reset pose always has yaw = 0 (the jump task zeroes the reset yaw
    range), so the world yaw equals the yaw the skill has turned through. The
    kernel is ``exp(-wrap(yaw - target)^2 / std^2)``, which is periodic and
    sign agnostic (either spin direction is fine) and peaks only at the
    target, so it cannot be farmed by spinning past it.

    Gated on a *recent real landing* (``last_air_time > min_air_time``), not on
    plain contact: measured without that gate (run 2026-12-12_13-43-05) the
    policy simply spun on the ground until it faced 180 deg and stopped
    jumping - the apex collapsed from 0.53 m to 0.07 m in 400 iterations. The
    turn only counts if the robot leaves the ground and lands facing the
    target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    # yaw of the base in the world frame (reset yaw is zero for this task)
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    error = torch.remainder(yaw - target_angle + torch.pi, 2.0 * torch.pi) - torch.pi
    reward = torch.exp(-torch.square(error) / std**2)
    landed = _recent_landing(env, sensor_cfg, threshold, min_air_time, max_contact_time).float()
    return reward * landed * _in_window(env, t_start, t_end) * _upright(env, asset_cfg)


def joint_target_linear_reward(
    env: ManagerBasedRLEnv,
    start: float,
    end: float,
    t_start: float,
    t_end: float,
    joint_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear ramp of a joint angle from ``start`` (0) to ``end`` (1).

    The extension direction is spelled out by ``start``/``end`` instead of
    being inferred from the sign of the joint velocity: on D1H a *more
    negative* calf angle straightens the leg, so a velocity reward clamped at
    ``qdot > 0`` silently rewards folding the leg instead of extending it.
    A linear ramp (instead of a Gaussian on a target angle) keeps a usable
    gradient while the policy is still crouched far from the target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids, _ = asset.find_joints(joint_names)
    ramp = torch.clamp((asset.data.joint_pos[:, joint_ids] - start) / (end - start), 0.0, 1.0).mean(dim=1)
    return ramp * _in_window(env, t_start, t_end)


def airborne_reward(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    min_height: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward having both wheel-feet off the ground inside a time window.

    ``min_height`` is essential: "no foot contact" alone is also true when the
    robot collapses onto its knees, which lifts the wheels off the floor while
    the body is lying on it (measured: 935-1500 N on a non-foot body). Gating on
    the base height makes the reward only payable for a real jump.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    airborne = (~_feet_in_contact(env, sensor_cfg, threshold)) & (asset.data.root_pos_w[:, 2] > min_height)
    return airborne.float() * _in_window(env, t_start, t_end)


def base_height_floor(
    env: ManagerBasedRLEnv,
    min_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear penalty for letting the base sink below ``min_height``.

    Measured on the warm-started jump policy: without a floor, the cheapest way
    to build push-off velocity is to fold the legs at t = 0, let the body free
    fall ~0.24 m onto the wheels and then extend. That is not a controlled
    crouch (it slams the body down and is not reproducible on hardware), so the
    squat depth is capped by this term over the whole episode.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.clamp(min_height - asset.data.root_pos_w[:, 2], min=0.0)


def xy_drift_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise horizontal displacement from the env origin inside a window.

    A velocity penalty alone is too weak for an in-place skill: the policy can
    push off at an angle, land 0.3 m away and still pay almost nothing per
    step. This term measures the displacement itself.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    origin = env.scene.env_origins[:, :2]
    error = torch.sum(torch.square(asset.data.root_pos_w[:, :2] - origin), dim=1)
    return error * _in_window(env, t_start, t_end)


def yaw_angle_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise any accumulated yaw angle over the episode.

    The reset yaw of this task is zero, so the world yaw is the heading the
    skill has turned through. A yaw *rate* penalty is not enough for an in-place
    skill: a slow 0.2-0.3 rad/s drift is nearly free under it but still leaves
    the robot facing 30-40 deg away at the end of the episode (measured on run
    2026-12-12_20-39-21: 35 deg while the rate term was worth only -0.02/step).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.square(yaw)


def window_default_joint_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise deviation from the default leg pose inside a time window.

    "Locking" the legs to their nominal angles turns the wheel-legged biped into
    a plain two-wheel inverted pendulum while it stands: the only thing left to
    control is the wheel torque. Applied to the stance and recovery windows this
    is what makes "stand still, then load, then jump" trainable - without it the
    policy trades the stance away for a deeper squat and the robot never stands.

    The joint subset MUST be passed through ``params`` (see the callers); a
    ``joint_names`` list baked into the default argument is not resolved by the
    manager, ``joint_ids`` falls back to *all* joints and the accumulating wheel
    angle turns this term into a -700/step wall.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(q), dim=1) * _in_window(env, t_start, t_end)


def window_joint_vel_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise joint speed inside a window (used to make the legs absorb landings).

    A landing that is taken on stiff legs puts the whole impulse into the body;
    damping the joint speed in the touchdown window forces the legs to bend and
    ride the impact down instead.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(vel), dim=1) * _in_window(env, t_start, t_end)


def window_lr_symmetry_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise left/right leg asymmetry inside a window.

    Every other term in this skill is a whole-body quantity (height, tilt,
    vertical speed), so the difference between the FL and FR joint angles sits in
    the null space of the reward and is free to drift. Measured on run
    2026-12-13_02-14-44 the policy loaded on one leg only: thigh went 0.78 ->
    1.42 rad on the left while the right stayed at 0.79 rad, which is what tips
    the torso 5.7 deg and pushes the jump sideways.

    The wheel joints are deliberately excluded: the wheels MUST be able to run at
    different speeds, that is how the inverted pendulum is balanced.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    names = list(asset.joint_names)
    left, right = [], []
    for i, name in enumerate(names):
        if name.endswith("_foot_joint") or not name.startswith("FL_"):
            continue
        mirror = "FR_" + name[3:]
        if mirror in names:
            left.append(i)
            right.append(names.index(mirror))
    q = asset.data.joint_pos
    err = torch.sum(torch.square(q[:, left] - q[:, right]), dim=1)
    return err * _in_window(env, t_start, t_end)


def window_lin_vel_wxy_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise horizontal base velocity **in the world frame** inside a window.

    For an in-place skill the drift that matters is the one in the world, not
    in the body frame: a body-frame version also picks up ``v_z * sin(pitch)``
    during the in-flight torso tilt, which is not a translation of the robot.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.sum(torch.square(asset.data.root_lin_vel_w[:, :2]), dim=1)
    return error * _in_window(env, t_start, t_end)


def window_yaw_rate_l2(
    env: ManagerBasedRLEnv,
    t_start: float,
    t_end: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise residual yaw rate inside a time window.

    There is no yaw reward in the ``jump`` (spin-free) stage, and a *constant*
    differential wheel command costs nothing in ``action_rate_l2`` while the
    body spins at ~9 rad/s. That spin saturates the wheels and makes the
    balance problem much harder, so it is penalised during the vertical-jump
    stage.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_w[:, 2]) * _in_window(env, t_start, t_end)
