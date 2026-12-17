# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""D1H flat-ground jump-and-spin skill: stand -> load -> jump -> spin -> land.

Timeline (episode clock, ``episode_length_s = 3.0``)::

    0.00 - 0.50 s  stand at the natural height (~0.45 m)
    0.50 - 1.10 s  launch: straighten the legs and reward world-frame upward
                   velocity (downward velocity is penalised in the same window);
                   the same window pays for building yaw rate with the wheels
    0.55 - 1.60 s  flight: reward both wheel-feet being off the ground, the
                   apex height and the yaw rate carried over from the takeoff
    0.70 - 2.20 s  landing: reward a low vertical velocity right after touchdown
    2.20 - 3.00 s  brake the spin and settle back to the nominal height

A dense "upright and above ground" survival reward runs over the **whole**
episode (weight 0.6) and premature termination costs -15, so the policy cannot
lower its cost by falling over on purpose; every phase of the episode is
net-positive. The hard terminations themselves are switched off in every
training stage (see the ``STAGE`` blocks at the bottom of ``__post_init__``):
with them on, a resumed jump policy abandons the jump within 35 iterations
because -15 per termination outweighs the whole jump reward under any residual
tipping risk (measured, run 2026-12-12_13-09-14).

Feasibility note (important). D1H is a wheel-legged biped: hip abduction, thigh
pitch, calf pitch and a lateral wheel axis - there is **no yaw joint** and the
wheel spin axis is lateral, so the wheels can only exchange *pitch* angular
momentum, never yaw. Aerial yaw therefore has to be created *on the ground*:
differential wheel drive before takeoff (the wheel radius is 0.087 m and the
track is ~0.44 m, so several rad/s are easy) and, because no external yaw torque
acts in flight, that yaw rate is conserved while airborne. Hence the two-part
yaw reward (``ground_yaw_rate`` + ``air_yaw_rate``).

Height budget (offline forward kinematics of the URDF chain): the base height at
the default pose (thigh 0.80, calf -1.50) is 0.452 m, the knee can bend to
0.352 m (calf -2.00) and straighten to 0.542 m (calf -0.855), so in principle a
deep squat would buy ~0.19 m of push-off travel. In practice the squat is
limited by the leg actuators: at the ``rl_flat`` walking gains (kp = 40) the 24 kg
robot needs ~1 rad of knee error to carry its own weight, so the legs sag to the
joint limit and cannot push. The jump task therefore uses the real robot's
non-locomotion PD (hip 600, thigh/calf 400, kd 8, see ``assets/ddt_robot.py``)
and a fast extension from the nominal stance (0.45 -> 0.54 m), which delivered
a measured 0.19 m rise and 0.44 s of flight time (appendix E7).
"""

import math
import os

import ddt_lab.tasks.manager_based.locomotion.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .flat_env_cfg import D1HFlatEnvCfg

##
# Skill parameters. Change TARGET_YAW_DEG to rescale the difficulty; the yaw
# rate target is derived from the expected flight time, so a 180 deg target
# asks for ``pi / AIR_TIME_S`` rad/s (~6.3 rad/s).
##

EPISODE_LENGTH_S = 3.0
TARGET_YAW_DEG = 180.0
AIR_TIME_S = 0.5

STAND_END_S = 0.50
LOAD_WINDOW_S = (0.50, 0.85)
LAUNCH_WINDOW_S = (0.50, 1.10)
APEX_WINDOW_S = (0.60, 1.60)
AIR_WINDOW_S = (0.55, 1.60)
LANDING_WINDOW_S = (0.70, 2.20)
RECOVERY_START_S = 2.20
YAW_BRAKE_START_S = 1.20

# Ground yaw window. Measured on the converged jump policy (resume 900 -> 1200):
# with the original (0.55, 1.05) window the spin-up window started *after* the
# takeoff the policy had already learned (~0.60 s), so the robot was airborne
# exactly when the only yaw reward that can be earned with wheel grip was
# active: ``ground_yaw_rate`` stayed at 0.03 (1.5% of the reward) for 200
# iterations and the spin never appeared. Spinning up has to start while the
# wheels are still loaded, so the window now opens at 0.15 s and lasts until
# the takeoff window's end.
GROUND_YAW_WINDOW_S = (0.15, 1.00)

# Forward-kinematics of the D1H leg (offline, URDF chain): the base height at
# the default pose (thigh 0.80, calf -1.50) is 0.452 m; bending the knee to
# calf -2.00 lowers it to 0.352 m (a 10 cm squat) and the calf joint limit
# (-0.855) raises it to 0.542 m. So the load/push travel is ~0.15 m if the
# policy squats first, which is what makes a real hop possible.
NOMINAL_BASE_HEIGHT = 0.45
CROUCH_BASE_HEIGHT = 0.36

DEFAULT_CALF = -1.50
CROUCH_CALF = -2.05
EXTEND_CALF = -1.15

# Training stage. ``stand`` trains only the balance skill (hold the natural
# stance for the whole episode, no jump rewards); ``jump`` trains the jump but
# not the spin; ``full`` trains the complete jump + in-air yaw skill. All
# stages share the same observation/action layout, so a checkpoint can be
# resumed with ``--resume`` for the next stage.
STAGE = os.environ.get("DDT_JUMP_STAGE", "full")


@configclass
class D1HJumpSpinEnvCfg(D1HFlatEnvCfg):
    """Fixed-skill jump + in-air yaw spin + soft landing on flat ground."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # ---------------- episode / terrain ----------------
        self.episode_length_s = EPISODE_LENGTH_S
        # Flat terrain is inherited from D1HFlatEnvCfg (plane, no height scan,
        # no terrain curriculum).
        # Spawn exactly at the natural stance height. The asset default
        # (0.50 m) is ~6 cm above the pose's free-standing height, so every
        # reset used to start with a drop + bounce that toppled the robot by
        # 0.6 s, making the stand phase unlearnable.
        self.scene.robot.init_state.pos = (0.0, 0.0, NOMINAL_BASE_HEIGHT)

        # ---------------- commands ----------------
        # The skill is not velocity-conditioned; keep the command term alive so
        # the policy observation layout stays unchanged, but always command zero.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_heading_envs = 0.0

        # ---------------- observations ----------------
        # Episode phase (sin/cos) tells the policy where it is in the skill;
        # absolute base height gives it the information it needs to time the
        # leg extension and the landing.
        self.observations.policy.phase = ObsTerm(
            func=mdp.phase,
            params={"cycle_time": EPISODE_LENGTH_S},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        self.observations.policy.base_pos_z = ObsTerm(
            func=mdp.base_pos_z,
            noise=Unoise(n_min=-0.02, n_max=0.02),
            clip=(-100.0, 100.0),
            scale=2.0,
        )
        self.observations.critic.phase = ObsTerm(
            func=mdp.phase,
            params={"cycle_time": EPISODE_LENGTH_S},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        self.observations.critic.base_pos_z = ObsTerm(
            func=mdp.base_pos_z,
            clip=(-100.0, 100.0),
            scale=2.0,
        )

        # ---------------- events (repeatable resets) ----------------
        # A skill needs a repeatable start state: no random root pose/velocity,
        # no pushes. Keep only mild friction randomization for sim2real.
        self.events.reset_base.params = {
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        self.events.reset_robot_joints.params = {
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        }
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 1.2)
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.add_base_mass = None
        self.events.add_base_com = None
        self.events.randomize_actuator_gains = None

        # ---------------- rewards ----------------
        # Replace the velocity-tracking reward set: the task is a single
        # repeatable jump, not locomotion.
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.lin_vel_z_l2 = None
        self.rewards.base_height_l2 = None
        self.rewards.feet_distance_y = None
        self.rewards.flat_orientation_l2.weight = -3.0

        contact_cfg = SceneEntityCfg("contact_forces", body_names=[".*_foot"])

        # ground phases: hold the nominal pose, with a positive survival reward
        self.rewards.stand_height_early = RewTerm(
            func=mdp.window_base_height_l2,
            weight=-5.0,
            params={"target_height": NOMINAL_BASE_HEIGHT, "t_start": 0.0, "t_end": STAND_END_S},
        )
        self.rewards.stand_height_late = RewTerm(
            func=mdp.window_base_height_l2,
            weight=-5.0,
            params={"target_height": NOMINAL_BASE_HEIGHT, "t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.stand_reward_early = RewTerm(
            func=mdp.window_base_height_exp,
            weight=0.5,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std": 0.10,
                "t_start": 0.0,
                "t_end": STAND_END_S,
            },
        )
        self.rewards.stand_reward_late = RewTerm(
            func=mdp.window_base_height_exp,
            weight=1.5,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std": 0.10,
                "t_start": RECOVERY_START_S,
                "t_end": EPISODE_LENGTH_S,
                "gate_sensor_cfg": contact_cfg,
                "min_air_time": 0.10,
            },
        )
        self.rewards.ground_vel_z_early = RewTerm(
            func=mdp.window_lin_vel_z_l2,
            weight=-1.0,
            params={"t_start": 0.0, "t_end": STAND_END_S},
        )
        self.rewards.ground_vel_z_late = RewTerm(
            func=mdp.window_lin_vel_z_l2,
            weight=-1.0,
            params={"t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.ground_vel_xy_late = RewTerm(
            func=mdp.window_lin_vel_xy_l2,
            weight=-0.5,
            params={"t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )

        # Dense push-off reward. It is deliberately *asymmetric in vertical
        # velocity* instead of a static height target: a height target is a
        # freebie for "stand as tall as possible", which is exactly the local
        # optimum the policy falls into (measured: every iteration ended with
        # the legs fully straight and zero air time). A velocity reward cannot
        # be collected without actually extending the legs.
        self.rewards.launch_velocity = RewTerm(
            func=mdp.launch_velocity_reward,
            weight=1.0,
            params={
                "up_gain": 14.0,
                "down_gain": 6.0,
                "t_start": LAUNCH_WINDOW_S[0],
                "t_end": LAUNCH_WINDOW_S[1],
            },
        )

        # Dense "stay upright and balanced" reward for the **whole** episode.
        # Every phase must pay a positive baseline, otherwise the segment
        # between the launch and the landing window is net-negative and the
        # optimal behaviour is to fall over early and stop the penalty stream
        # (that is exactly the failure mode measured in the v7-v12 runs).
        self.rewards.alive = RewTerm(
            func=mdp.upright_alive_reward,
            weight=0.6,
            params={"t_start": 0.0, "t_end": EPISODE_LENGTH_S, "min_height": 0.30},
        )

        # penalise premature termination (base contact / tipping over) so the
        # policy does not trade the episode for a shorter penalty horizon.
        self.rewards.is_terminated = RewTerm(func=mdp.is_terminated, weight=-15.0)

        # jump
        self.rewards.flat_orientation_launch = RewTerm(
            func=mdp.window_flat_orientation_l2,
            weight=-4.0,
            params={"t_start": 0.0, "t_end": 1.40},
        )
        self.rewards.ground_vel_xy_mid = RewTerm(
            func=mdp.window_lin_vel_xy_l2,
            weight=-0.5,
            params={"t_start": LOAD_WINDOW_S[0], "t_end": LAUNCH_WINDOW_S[1]},
        )
        self.rewards.airborne = RewTerm(
            func=mdp.airborne_reward,
            weight=7.0,
            params={
                "t_start": AIR_WINDOW_S[0],
                "t_end": AIR_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
                # the base must be above the fully extended stance, otherwise
                # "collapse onto the knees" counts as flight
                "min_height": 0.43,
            },
        )

        self.rewards.apex_height = RewTerm(
            func=mdp.apex_height_exp,
            weight=2.0,
            params={
                # The base tops out at 0.542 m with the legs fully straight, so
                # 0.52 m is reachable by extension alone and anything above it
                # is real air time.
                "target_height": 0.60,
                "std": 0.08,
                "t_start": APEX_WINDOW_S[0],
                "t_end": APEX_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
            },
        )

        # In-air yaw spin. On D1H the wheel spin axis is lateral (y), so the
        # wheels cannot generate yaw torque *in flight*; yaw angular momentum
        # has to be built on the ground with differential wheel drive (0.40 s
        # before takeoff is enough for ~5 rad/s, i.e. ~180 deg/s) and is then
        # conserved while airborne because no external yaw torque acts on the
        # body. Hence the two-part yaw reward: spin up on the ground, keep it
        # in the air.
        self.rewards.ground_yaw_rate = RewTerm(
            func=mdp.ground_yaw_rate_reward,
            weight=8.0,
            params={
                "target_rate": math.radians(TARGET_YAW_DEG) / AIR_TIME_S,
                "t_start": GROUND_YAW_WINDOW_S[0],
                "t_end": GROUND_YAW_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
            },
        )
        self.rewards.air_yaw_rate = RewTerm(
            func=mdp.air_yaw_rate_reward,
            weight=4.0,
            params={
                "target_rate": math.radians(TARGET_YAW_DEG) / AIR_TIME_S,
                "t_start": AIR_WINDOW_S[0],
                "t_end": AIR_WINDOW_S[1],
                "min_height": 0.38,
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
            },
        )
        # Terminal objective: the skill is only complete if the robot has
        # turned through 180 deg *and* is standing when the episode ends.
        # Measured without this term (run 2026-12-12_13-26-09, 800 it): the
        # policy did learn to spin on the ground - 233 deg of accumulated yaw -
        # but it did so *after* touchdown (14 deg during the 0.34 s flight,
        # the rest in the recovery phase), because nothing paid for finishing
        # the turn before the landing. This term scores the yaw angle itself,
        # so a turn that happens after touchdown is worth nothing.
        self.rewards.yaw_angle = RewTerm(
            func=mdp.yaw_angle_reward,
            weight=6.0,
            params={
                "target_angle": math.pi,
                "std": 0.35,
                "t_start": 1.00,
                "t_end": EPISODE_LENGTH_S,
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.10,
                "max_contact_time": 0.60,
                "threshold": 1.0,
            },
        )

        # landing / recovery
        self.rewards.soft_landing = RewTerm(
            func=mdp.soft_landing_reward,
            weight=6.0,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std_height": 0.15,
                "std_vel_z": 1.0,
                "t_start": LANDING_WINDOW_S[0],
                "t_end": LANDING_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.10,
                "max_contact_time": 0.25,
                "threshold": 1.0,
            },
        )
        self.rewards.yaw_stop = RewTerm(
            func=mdp.yaw_stop_l2,
            weight=-0.2,
            params={
                "t_start": YAW_BRAKE_START_S,
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.15,
                "max_contact_time": 0.5,
                "threshold": 1.0,
            },
        )

        # undesired contacts already exist in the parent cfg; keep the foot
        # body set consistent with the new terms.
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["^(?!.*_foot).*"]
        )
        # the body must not rest on the floor: at -1.0 "kneel down" was the
        # cheapest way to lift the wheels off the ground. Stronger, but not so
        # strong that a single brush dominates the return.
        self.rewards.undesired_contacts.weight = -3.0

        # ---------------- terminations ----------------
        # A jump should end when the robot tips over. The limit is looser than
        # the 57 deg default to leave room for in-flight pitch excursions;
        # base_link contact with the ground is already covered by the inherited
        # ``base_contact`` term.
        self.terminations.bad_orientation = DoneTerm(
            func=mdp.bad_orientation,
            params={"limit_angle": 1.2},
        )
        # Any non-wheel body touching the floor ends the episode. Without this
        # the policy learns to "kneel down" (base at 0.33 m, 2000 N on a knee
        # link, wheels off the ground) and then push back up, which farmed both
        # ``airborne`` and ``launch_velocity`` and was worth far more than the
        # tiny ``undesired_contacts`` penalty.
        self.terminations.body_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["^(?!.*_foot).*"]),
                "threshold": 20.0,
            },
        )

        # ---------------- stand-only training stage ----------------
        # The wheel-legged biped is an inverted pendulum: it must actively
        # drive the wheels to hold the stance. Balance is the prerequisite for
        # everything else, so stage ``stand`` keeps only the stance rewards and
        # stretches them over the whole episode.
        if STAGE == "stand":
            # Learning-to-balance curriculum: no early terminations, otherwise the
            # very first (random-ish) leg commands end the episode after a few
            # steps and there is nothing to learn from.
            self.terminations.base_contact = None
            self.terminations.bad_orientation = None
            self.terminations.body_contact = None
            self.rewards.stand_height_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.stand_height_early.weight = -20.0
            self.rewards.stand_reward_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.stand_reward_early.weight = 3.0
            self.rewards.ground_vel_z_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.ground_vel_xy_late.params["t_start"] = 0.0
            for name in (
                "stand_height_late",
                "stand_reward_late",
                "ground_vel_z_late",
                "alive",
                "is_terminated",
                "flat_orientation_launch",
                "ground_vel_xy_mid",
                "launch_velocity",
                "airborne",
                "apex_height",
                "ground_yaw_rate",
                "air_yaw_rate",
                "yaw_angle",
                "soft_landing",
                "yaw_stop",
            ):
                setattr(self.rewards, name, None)

        # ``jump`` trains the vertical jump only; the yaw rewards are added on
        # top in stage ``full`` once the policy can leave the ground.
        # Early terminations are disabled while learning the jump: with a
        # working leg actuator the first exploratory commands tip the robot
        # within ~0.2 s, so every episode would end before any reward could be
        # collected (measured: mean episode length 13 of 150 steps).
        if STAGE == "jump":
            for name in ("ground_yaw_rate", "air_yaw_rate", "yaw_stop"):
                setattr(self.rewards, name, None)

        # ``stand``/``jump``/``full`` all learn with the hard terminations off.
        # Measured on this task: re-enabling them for ``full`` (resume from the
        # converged jump policy, model_900) made the policy drop the jump
        # entirely within 35 iterations - mean episode length fell 150 -> 22 and
        # ``airborne`` 1.83 -> 0.001, because a -15 termination is worth more
        # than the whole jump reward under any residual tipping risk. The fall
        # is instead discouraged by dense terms (``alive`` gated on uprightness
        # and height, ``undesired_contacts``, ``stand_height_late``), which is
        # what made the jump learnable in the first place.
        if STAGE in ("jump", "full"):
            self.terminations.base_contact = None
            self.terminations.bad_orientation = None
            self.terminations.body_contact = None



@configclass
class D1HJumpSpinEnvCfg_PLAY(D1HJumpSpinEnvCfg):
    """Playback variant: fewer envs, no observation noise, no physics randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
