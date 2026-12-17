# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""D1H in-place vertical jump skill: stand -> load -> push off -> fly -> absorb -> stand.

Timeline (episode clock, ``episode_length_s = 3.0``)::

    0.00 - 0.80 s  stand still at the natural height (~0.45 m), leg joints locked,
                   wheels do all the balancing
    0.80 - 1.30 s  load: controlled crouch down to ~0.36 m, wheels stay on the
                   ground (free fall onto the body is penalised)
    1.25 - 1.65 s  push-off: reward world-frame upward velocity (downward velocity
                   is penalised in the same window)
    1.40 - 2.20 s  flight: reward both wheel-feet off the ground and the apex
    1.85 - 2.30 s  absorb: legs bend to ~0.34 m right after touchdown, low joint
                   speed, low vertical velocity
    2.30 - 3.00 s  stand still again, leg joints locked

This is the spin-free variant of ``DDT-Jump-Spin-Flat-D1H-v0``. It reuses the
same observation/action layout (including the ``phase`` and ``base_pos_z``
terms) so a jump checkpoint from the spin task can warm-start it, but the
objective is a clean *in-place* jump: no yaw spin, no horizontal drift, and a
quiet stance at the end.

Lessons from the earlier D1H jump/spin runs that are baked into this config
(all of them were measured, see ``docs/d1h_jump_yaw_analysis_zh.md``):

1. Leg actuators must be the real robot's implicit PD. ``assets/ddt_robot.py``
   uses ``ImplicitActuatorCfg`` (hip 600, thigh/calf 400, kd 8); with the old
   ``DCMotorCfg`` the legs were unactuated and no policy could ever jump.
2. Hard terminations must stay **off** while learning the jump. A -15
   termination is worth more than the whole jump reward under any residual
   tipping risk, so the policy simply stops jumping (measured: mean episode
   length 150 -> 22 and ``airborne`` 1.83 -> 0.001 within 35 iterations).
   Falling is instead suppressed by dense terms (``alive`` gated on uprightness
   and height, ``undesired_contacts``, ``stand_height_late``).
3. Reset exactly at the natural stance height. The asset default (0.50 m) is
   ~6 cm above the pose's free-standing height, so every reset started with a
   drop + bounce that toppled the robot before the launch window.
4. Do not pay for a static height target as the push-off signal: "stand as
   tall as possible" is the cheapest local optimum (measured: every episode
   ended with straight legs and zero air time). ``launch_velocity`` is
   asymmetric in vertical velocity instead, so only a real extension pays.
5. ``airborne`` must be gated on the base height: "no foot contact" alone is
   also true when the robot collapses onto its knees (measured 935-1500 N on a
   knee link), which farms the flight reward without jumping.
6. Recovery rewards are gated on ``last_air_time``, otherwise crouching through
   the episode pays almost as much as a successful jump.
7. The reward timeline has to match the takeoff the policy actually learns
   (~0.6-0.75 s). The earlier spin task lost 200 iterations because the only
   wheel-grip window opened *after* the robot was already airborne.
8. On D1H the wheel spin axis is lateral, so yaw can only be produced by
   differential wheel drive on the ground. Spinning costs balance (measured:
   the sustained aerial yaw rate saturates at ~4.2 rad/s because the friction
   circle is shared with the inverted-pendulum stabilisation), so for an
   *in-place* jump any yaw motion is explicitly penalised instead of rewarded.
9. A jump wants the deepest possible squat, and the cheapest squat on a
   wheel-legged biped is to fold the legs, let the wheels unload and free fall
   ~0.24 m onto the body before extending (measured: base 0.45 -> 0.16 m at
   2.1 m/s of downward velocity, 2.16 kN on the base link). ``crouch_floor``
   caps the squat depth at 0.32 m; appendix E8 of
   ``docs/d1h_jump_yaw_analysis_zh.md`` records why fully removing that contact
   with dense penalties makes the policy land pitched and roll 0.7-1.2 m.
10. "In place" needs three different penalties, all measured: horizontal
    velocity (a slow push-off is nearly free otherwise), horizontal
    *displacement* (a one-shot drift survives a velocity penalty), and
    accumulated yaw *angle* (a 0.2 rad/s heading drift survives a rate
    penalty - it ended 35 deg off heading on run 2026-12-12_20-39-21).
"""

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
# Skill parameters. The timeline is deliberately generous: the robot has to
# stand still *first*, spend a third of a second loading the legs while the
# wheels stay on the ground, and only then extend. An earlier 2.5 s version
# started loading at 0.5 s, which is too early to stand and too fast to crouch
# without the wheels unloading, so the policy "loaded" by dropping its body onto
# the floor (see appendix E8 of docs/d1h_jump_yaw_analysis_zh.md).
##

EPISODE_LENGTH_S = 3.0

STAND_END_S = 0.80  # stand still, legs locked at the nominal pose
LOAD_WINDOW_S = (0.80, 1.30)  # controlled crouch down to LOAD_BASE_HEIGHT
LAUNCH_WINDOW_S = (1.25, 1.65)  # leg extension
AIR_WINDOW_S = (1.40, 2.20)
APEX_WINDOW_S = (1.45, 2.20)
LANDING_WINDOW_S = (1.85, 2.40)  # touchdown, vertical velocity must be small
ABSORB_WINDOW_S = (1.85, 2.30)  # the legs bend to eat the impact
RECOVERY_START_S = 2.30  # stand still again, legs locked
LOAD_BASE_HEIGHT = 0.36
ABSORB_BASE_HEIGHT = 0.34
# Geometric guarantee that the body cannot touch the floor: the base link is
# ~0.08 m tall, so a base height of 0.30 m keeps a 0.22 m clearance. ``crouch_floor``
# holds this bound over the whole episode; the load/absorb targets sit above it.
MIN_BASE_HEIGHT = 0.30

# Forward kinematics of the D1H leg (offline, URDF chain): the base height at
# the default pose (thigh 0.80, calf -1.50) is 0.452 m, the knee can bend to
# 0.352 m (calf -2.00) and straighten to 0.542 m (calf -0.855). The measured
# scripted jump (appendix E6) rose 0.25-0.29 m with 0.34-0.44 s of flight.
NOMINAL_BASE_HEIGHT = 0.45

# Training stage. ``stand`` trains only the balance skill (hold the natural
# stance, no jump rewards); ``jump`` is the full in-place jump skill. Both
# stages share the same observation/action layout, so a checkpoint can be
# resumed with ``--resume`` for the next stage.
STAGE = os.environ.get("DDT_JUMP_FLAT_STAGE", "jump")


@configclass
class D1HJumpFlatEnvCfg(D1HFlatEnvCfg):
    """In-place vertical jump with a soft landing on flat ground."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # ---------------- episode / terrain ----------------
        self.episode_length_s = EPISODE_LENGTH_S
        # Flat terrain is inherited from D1HFlatEnvCfg (plane, no height scan,
        # no terrain curriculum).
        # Lesson 3: spawn exactly at the natural stance height.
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
        # Same terms and order as the spin task, so its checkpoints warm-start
        # this task. Episode phase (sin/cos) tells the policy where it is in the
        # skill; absolute base height gives it the information it needs to time
        # the leg extension and the landing.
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
        # Keep the two wheel-legs apart through the hip (abduction) joint, see
        # ``hip_lock`` below. A ``feet_distance_y`` shaping term on top of it was
        # tried and the two signals fought each other: the policy kept the feet
        # apart but drifted 1.0 m and turned 61 deg.
        self.rewards.feet_distance_y = None
        self.rewards.flat_orientation_l2.weight = -3.0

        contact_cfg = SceneEntityCfg("contact_forces", body_names=[".*_foot"])
        # "Lock the legs": the hip/thigh/calf joints use implicit PD, so holding
        # them at the nominal angles makes the robot a plain two-wheel inverted
        # pendulum during the stance. This is the term that makes "stand still,
        # then load" possible at all - without it the policy gives up the stance
        # for a deeper squat.
        leg_cfg = SceneEntityCfg("robot", joint_names=[".*(hip|thigh|calf)_joint"])

        # ---------------- stance: stand still, legs locked ----------------
        self.rewards.leg_lock_early = RewTerm(
            func=mdp.window_default_joint_l2,
            weight=-12.0,
            params={"t_start": 0.0, "t_end": STAND_END_S, "asset_cfg": leg_cfg},
        )
        # The hip (abduction) joint is strongly restricted, not locked: the action
        # scale drops from 0.25 to 0.06 rad, so the feet can move inwards by at
        # most ~4 cm per side (~0.38 m separation out of the nominal 0.44 m).
        # Measured on the first working policy the separation collapsed to
        # 0.096 m during the push-off (legs came together like a human bringing
        # the feet in, with a leg-leg collision risk).
        # A fully locked hip (scale 0) was tried first and the skill never formed
        # at all: airborne stayed 0.000 for 500+ iterations, because the push-off
        # needs a little hip freedom to keep the reaction force over the wheels.
        self.actions.fl_leg_pos.scale[".*_hip_joint"] = 0.06
        self.actions.fr_leg_pos.scale[".*_hip_joint"] = 0.06

        # Current policy loads on one leg only: FL thigh 0.78 -> 1.42 rad while
        # FR stays at 0.79 rad, so the torso rolls 5.7 deg and the jump drifts
        # sideways. All other terms are whole-body quantities and cannot see the
        # left/right difference, so it is penalised explicitly here. The wheel
        # joints are excluded on purpose (differential wheel speed is how the
        # inverted pendulum is balanced).
        self.rewards.lr_symmetry = RewTerm(
            func=mdp.window_lr_symmetry_l2,
            weight=-2.5,
            params={"t_start": 0.0, "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.stand_height_early = RewTerm(
            func=mdp.window_base_height_l2,
            weight=-20.0,
            params={"target_height": NOMINAL_BASE_HEIGHT, "t_start": 0.0, "t_end": STAND_END_S},
        )
        self.rewards.stand_reward_early = RewTerm(
            func=mdp.window_base_height_exp,
            weight=1.5,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std": 0.08,
                "t_start": 0.0,
                "t_end": STAND_END_S,
            },
        )
        self.rewards.ground_vel_xy_early = RewTerm(
            func=mdp.window_lin_vel_xy_l2,
            weight=-1.0,
            params={"t_start": 0.0, "t_end": STAND_END_S},
        )

        # ---------------- load: crouch slowly, wheels stay down ----------------
        # A height target is the right signal *here* (unlike for the push-off):
        # it forces a specific, controlled crouch depth instead of letting the
        # policy free fall onto its body and call that "loading".
        self.rewards.load_height = RewTerm(
            func=mdp.window_base_height_exp,
            weight=2.5,
            params={
                "target_height": LOAD_BASE_HEIGHT,
                "std": 0.06,
                "t_start": LOAD_WINDOW_S[0],
                "t_end": LOAD_WINDOW_S[1],
            },
        )
        self.rewards.load_vel_z = RewTerm(
            func=mdp.window_lin_vel_z_l2,
            weight=-6.0,
            params={"t_start": LOAD_WINDOW_S[0], "t_end": LOAD_WINDOW_S[1]},
        )
        # Squat depth is set by ``load_height`` alone. Raising the target
        # (0.38 m, std 0.04) or adding a hard floor at 0.34 m both collapsed the
        # jump (airborne 1.27 -> 0.42 / 0.11 within 300-350 iterations): the
        # reward step is not absorbable by the value function mid-training.
        # The wheels must not leave the floor while loading: that is the free
        # fall that ends with the body on the ground.
        self.rewards.load_no_flight = RewTerm(
            func=mdp.airborne_reward,
            weight=-8.0,
            params={
                "t_start": LOAD_WINDOW_S[0],
                "t_end": LOAD_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
                "min_height": 0.33,
            },
        )

        # ---------------- recovery: stand still again, legs locked ----------------
        self.rewards.leg_lock_late = RewTerm(
            func=mdp.window_default_joint_l2,
            weight=-12.0,
            params={"t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S, "asset_cfg": leg_cfg},
        )
        self.rewards.stand_height_late = RewTerm(
            func=mdp.window_base_height_l2,
            weight=-10.0,
            params={"target_height": NOMINAL_BASE_HEIGHT, "t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S},
        )
        # Lesson 6: gated on a real flight, so "crouch and wait" earns nothing.
        self.rewards.stand_reward_late = RewTerm(
            func=mdp.window_base_height_exp,
            weight=2.0,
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

        # Dense push-off reward (lesson 4). Asymmetric in vertical velocity
        # instead of a static height target: a height target is a freebie for
        # "stand as tall as possible", which is exactly the local optimum the
        # policy falls into. A velocity reward cannot be collected without
        # actually extending the legs.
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
        # optimal behaviour is to fall over early and stop the penalty stream.
        self.rewards.alive = RewTerm(
            func=mdp.upright_alive_reward,
            weight=0.6,
            params={"t_start": 0.0, "t_end": EPISODE_LENGTH_S, "min_height": 0.30},
        )

        # penalise premature termination so the policy does not trade the
        # episode for a shorter penalty horizon.
        self.rewards.is_terminated = RewTerm(func=mdp.is_terminated, weight=-15.0)

        # jump
        self.rewards.flat_orientation_launch = RewTerm(
            func=mdp.window_flat_orientation_l2,
            weight=-4.0,
            params={"t_start": 0.0, "t_end": LAUNCH_WINDOW_S[1]},
        )
        self.rewards.ground_vel_xy_mid = RewTerm(
            func=mdp.window_lin_vel_xy_l2,
            weight=-0.5,
            params={"t_start": LOAD_WINDOW_S[0], "t_end": LAUNCH_WINDOW_S[1]},
        )
        # Lesson 5: the base must be above the fully extended stance, otherwise
        # "collapse onto the knees" counts as flight.
        self.rewards.airborne = RewTerm(
            func=mdp.airborne_reward,
            weight=7.0,
            params={
                "t_start": AIR_WINDOW_S[0],
                "t_end": AIR_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "threshold": 1.0,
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

        # landing / recovery
        self.rewards.soft_landing = RewTerm(
            func=mdp.soft_landing_reward,
            weight=10.0,
            params={
                "target_height": NOMINAL_BASE_HEIGHT,
                "std_height": 0.15,
                "std_vel_z": 1.6,
                "t_start": LANDING_WINDOW_S[0],
                "t_end": LANDING_WINDOW_S[1],
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.10,
                "max_contact_time": 0.25,
                "threshold": 1.0,
            },
        )

        # ---------------- in-place constraints (lesson 8) ----------------
        # The skill is "jump up and down on the spot", so any horizontal
        # translation, yaw rotation or residual spin is a defect, not a style
        # choice. Measured on the spin task, the wheels can sustain ~4.2 rad/s
        # of yaw and that spin is what makes the inverted-pendulum balance hard,
        # so for this task yaw is penalised over the whole episode.
        self.rewards.inplace_xy_vel = RewTerm(
            func=mdp.window_lin_vel_wxy_l2,
            weight=-0.8,
            params={"t_start": 0.0, "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.inplace_drift = RewTerm(
            func=mdp.xy_drift_l2,
            weight=-20.0,
            params={"t_start": LAUNCH_WINDOW_S[0], "t_end": EPISODE_LENGTH_S},
        )
        self.rewards.inplace_yaw_rate = RewTerm(
            func=mdp.window_yaw_rate_l2,
            weight=-0.4,
            params={"t_start": 0.0, "t_end": EPISODE_LENGTH_S},
        )
        # A yaw *rate* penalty cannot see a slow heading drift, and the heading
        # bonus below only pays for 0.6 s after the landing. Measured on run
        # 2026-12-12_20-39-21 the robot therefore finished 35 deg off heading.
        # The reset yaw is zero, so the accumulated yaw is a direct in-place
        # error.
        self.rewards.inplace_yaw_angle = RewTerm(
            func=mdp.yaw_angle_l2,
            weight=-5.0,
        )
        # Terminal heading check: the reset yaw is zero, so landing back on the
        # original heading is worth a bonus. Gated on a recent real landing, so
        # standing still cannot collect it.
        self.rewards.inplace_heading = RewTerm(
            func=mdp.yaw_angle_reward,
            weight=2.0,
            params={
                "target_angle": 0.0,
                "std": 0.30,
                "t_start": 0.0,
                "t_end": EPISODE_LENGTH_S,
                "sensor_cfg": contact_cfg,
                "min_air_time": 0.10,
                "max_contact_time": 0.60,
                "threshold": 1.0,
            },
        )
        # Hard requirement: the body must never touch the floor. The bound is
        # geometric (0.30 m base height keeps ~0.22 m of clearance under the base
        # link), so a strong one-sided penalty is enough - no termination, which
        # would spiral (see the ``jump`` stage note below).
        self.rewards.crouch_floor = RewTerm(
            func=mdp.base_height_floor,
            weight=-40.0,
            params={"min_height": MIN_BASE_HEIGHT},
        )
        # Impact absorption: after touchdown the legs must bend instead of
        # passing the impulse straight into the body, so the base height is
        # pulled down to ABSORB_BASE_HEIGHT right after the landing and only then
        # back up to the stance (``stand_reward_late`` starts at 2.30 s).
        self.rewards.absorb_height = RewTerm(
            func=mdp.window_base_height_exp,
            weight=5.0,
            params={
                "target_height": ABSORB_BASE_HEIGHT,
                "std": 0.07,
                "t_start": ABSORB_WINDOW_S[0],
                "t_end": ABSORB_WINDOW_S[1],
            },
        )
        # ... and the leg joints must not snap: penalise their speed while they
        # absorb the landing.
        self.rewards.absorb_joint_vel = RewTerm(
            func=mdp.window_joint_vel_l2,
            weight=-0.08,
            params={"t_start": ABSORB_WINDOW_S[0], "t_end": ABSORB_WINDOW_S[1], "asset_cfg": leg_cfg},
        )
        # Landing posture: the warm-started policy used to settle at a 22-24 deg
        # lean, which is not a finished skill. A *flat-orientation* penalty is
        # NOT usable here: ``projected_gravity_b[:, :2]`` is also zero when the
        # robot lies upside down, and with that term the policy learned to jump
        # and flip onto its back (measured, run 2026-12-12_19-44-52: tilt 165 deg
        # at the end of the episode). The survival reward is gated on
        # ``-gravity_z`` (an uprightness measure, not a symmetry), so it cannot
        # be farmed by flipping over.
        self.rewards.alive_late = RewTerm(
            func=mdp.upright_alive_reward,
            weight=3.0,
            params={"t_start": RECOVERY_START_S, "t_end": EPISODE_LENGTH_S, "min_height": 0.30},
        )
        # Landing posture. ``alive_late`` is linear in ``-gravity_z`` and is
        # already ~0.96 at a 16 deg tilt, so it leaves the final torso attitude
        # essentially unconstrained; the shipped policy settles around 15 deg of
        # tilt. Stronger posture terms were tried and rejected - see appendix E8
        # of docs/d1h_jump_yaw_analysis_zh.md: a *symmetric* flat-orientation
        # penalty is satisfied by lying upside down, ``1 + gravity_z`` is
        # satisfied by sitting on the folded legs, and pinning the leg joints to
        # their default angles made the policy jump forward instead.

        # undesired contacts already exist in the parent cfg; keep the foot
        # body set consistent with the new terms. The body must not rest on the
        # floor. -20 pushed the policy into a permanent forward roll after the
        # landing, so the weight stays moderate and the load phase is instead
        # shaped by ``load_height`` / ``load_no_flight`` / ``crouch_floor``.
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["^(?!.*_foot).*"]
        )
        self.rewards.undesired_contacts.weight = -12.0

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
        # the policy learns to "kneel down" and push back up, which farmed both
        # ``airborne`` and ``launch_velocity``.
        self.terminations.body_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["^(?!.*_foot).*"]),
                "threshold": 20.0,
            },
        )

        # ---------------- stand-only training stage ----------------
        # The wheel-legged biped is an inverted pendulum: it must actively drive
        # the wheels to hold the stance. Balance is the prerequisite for
        # everything else, so stage ``stand`` keeps only the stance rewards and
        # stretches them over the whole episode.
        if STAGE == "stand":
            # Learning-to-balance curriculum: no early terminations, otherwise the
            # very first (random-ish) leg commands end the episode after a few
            # steps and there is nothing to learn from.
            self.terminations.base_contact = None
            self.terminations.bad_orientation = None
            self.terminations.body_contact = None
            # Lock the legs for the whole episode and let the wheels do all the
            # balancing: this is exactly "stand still with the joints locked".
            # A stiff joint lock (-20) removes the "fold the legs and stand low"
            # shortcut - with the leg pose fixed the base height is fixed at the
            # nominal 0.45 m by geometry and the only learned DOF is wheel torque.
            self.rewards.leg_lock_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.leg_lock_early.weight = -20.0
            self.rewards.stand_height_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.stand_height_early.params["target_height"] = 0.43
            self.rewards.stand_height_early.weight = -20.0
            self.rewards.stand_reward_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.stand_reward_early.params["target_height"] = 0.43
            self.rewards.stand_reward_early.params["std"] = 0.10
            self.rewards.stand_reward_early.weight = 8.0
            self.rewards.ground_vel_z_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.ground_vel_xy_early.params["t_end"] = EPISODE_LENGTH_S
            self.rewards.ground_vel_xy_early.weight = -4.0
            self.rewards.ground_vel_xy_late.params["t_start"] = 0.0
            # Standing still is not only "stay at 0.43 m": the wheels must stop
            # walking around. With the in-place terms disabled the stance policy
            # held the height but crept 0.77 m and turned 47 deg in one episode.
            self.rewards.inplace_drift.params["t_start"] = 0.0
            self.rewards.inplace_xy_vel.weight = -2.0
            self.rewards.inplace_yaw_rate.weight = -1.5
            self.rewards.inplace_yaw_angle.weight = -6.0
            self.rewards.crouch_floor.params["min_height"] = 0.32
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
                "soft_landing",
                "inplace_heading",
                "alive_late",
                "leg_lock_late",
                "load_height",
                "load_vel_z",
                "load_no_flight",
                "absorb_height",
                "absorb_joint_vel",
            ):
                setattr(self.rewards, name, None)

        # Lesson 2: ``jump`` learns with the hard terminations off. Measured on
        # this task, enabling them (even from a converged jump policy) makes the
        # policy drop the jump entirely within 35 iterations, because -15 per
        # termination outweighs the whole jump reward under any residual tipping
        # risk. Falling is discouraged by dense terms instead.
        #
        # The *body contact* termination stays off as well. Enabling it (even
        # from a working policy) caused the classic termination death spiral:
        # once a few episodes end early the critic undervalues every state, the
        # policy degrades, more episodes end early, and within 200 iterations
        # every single episode terminates after 0.2 s with the robot standing
        # still (measured, run 2026-12-12_21-12-33: term_body_contact = 1.000,
        # episode length 10 of 125, airborne 0.000). The "belly flop" load (base
        # resting on the floor while the legs extend) is instead priced out by
        # dense penalties: ``undesired_contacts`` and ``crouch_floor``.
        if STAGE == "jump":
            self.terminations.base_contact = None
            self.terminations.bad_orientation = None
            self.terminations.body_contact = None


@configclass
class D1HJumpFlatEnvCfg_PLAY(D1HJumpFlatEnvCfg):
    """Playback variant: fewer envs, no observation noise, no physics randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
