"""The domain randomization of official SuperMimic (HybridRobotics/supermimic 5efbf11 on mjlab_research dd51a9f), on the T2.

Source: supermimic/tasks/env_cfgs.py keeps three of mjlab's tracking events (foot_friction, base_com, encoder_bias) and drops
push_robot; the start ranges are those of mjlab's motion command. It has no push, no change of mass or motor strength, and no
command delay. All draws are uniform and held for the episode.
"""

from types import SimpleNamespace

import mujoco
import numpy as np

from . import plant as plant_

FRICTION = .3, 1.2                               # foot friction, the same for both feet
COM = np.array([.025, .05, .05])                 # trunk centre of mass, m
ENCODER = .01                                    # joint encoder offset, rad: it shifts the readings and, through the drives, the targets
POSITION = np.array([.05, .05, .01])             # start of the root, m
TILT = np.array([.1, .1, .2])                    # roll, pitch, yaw about the world axes, rad
VELOCITY = np.array([.5, .5, .2])                # m/s, world frame
SPIN = np.array([.52, .52, .78])                 # rad/s, world frame
JOINT = .1                                       # rad, then clipped to the middle 90 % of the joint range
SOFT = .9
GRAVITY = .05                                    # noise on the measured gravity direction (estimator bench only)


# Condition `hardware` adds what a real robot does beyond that. The ranges are assumptions: they are what similar robots show. One draw per run.
LATENCY = 1, 5                                   # a command arrives this many 5 ms ticks late
JITTER = 0, 2                                    # and up to this many ticks more, drawn anew for every command; commands stay in order
AGE = 0, 2                                       # ticks that the sensor readings are old when they reach the controller
LOST = .005                                      # share of commands that never arrive
MOTOR = .85, 1.                                  # gains and torque of each motor, share of the nominal ones
DRAG = 0., 2.                                    # dry friction added to each joint, Nm
MASS = .08                                       # each body's mass and inertia, +- share
MOUNT = 1.5                                      # IMU mounted off about a horizontal axis, degrees at most
GYRO, ACCEL = .01, .1                            # constant offsets of the IMU, rad/s and m/s^2, +- per axis
SLOPE = 1.                                       # floor inclined about the start point, degrees at most
PUSH = .5                                        # one shove at a random moment, m/s at most


def hardware(model, rng, start):
    """Changes `model` in place and returns what the referee and the sensors need. `start`: xy of the root's first position."""
    motor = rng.uniform(*MOTOR, model.nu)
    model.actuator_gainprm[:, 0] *= motor
    model.actuator_biasprm[:, 1:3] *= motor[:, None]
    model.dof_frictionloss[6:] += rng.uniform(*DRAG, model.nu)
    scale = 1 + rng.uniform(-MASS, MASS, model.nbody)
    model.body_mass[:] *= scale
    model.body_inertia[:] *= scale[:, None]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    lean = lambda degrees: (lambda a, way: np.array([np.cos(a), np.sin(a) * np.cos(way), np.sin(a) * np.sin(way), 0.]))(
        np.deg2rad(rng.uniform(0, degrees)) / 2, rng.uniform(0, 2 * np.pi))
    floor, mount = model.geom("floor").id, np.zeros(9)
    slope, turn = lean(SLOPE), np.zeros(9)
    model.geom_quat[floor], model.geom_pos[floor, :2] = slope, start
    model.geom_sameframe[floor] = 0              # else MuJoCo takes the pose of the world body and the floor stays level
    mujoco.mju_quat2Mat(turn, slope)
    normal, start = turn[[2, 5, 8]], np.array(start)
    mujoco.mju_quat2Mat(mount, lean(MOUNT))
    whole = lambda ends: int(rng.integers(ends[0], ends[1] + 1))
    return SimpleNamespace(motor=motor, latency=whole(LATENCY), jitter=whole(JITTER), age=whole(AGE), push=rng.uniform(0, PUSH),
                           rise=lambda xy: -float(normal[:2] @ (xy - start)) / normal[2],  # height of the floor at xy
                           imu=SimpleNamespace(turn=mount.reshape(3, 3), gyro=rng.uniform(-GYRO, GYRO, 3), accel=rng.uniform(-ACCEL, ACCEL, 3)))


def plant(model, rng):
    """Changes `model` in place and returns the encoder offsets [nu]."""
    model.geom_friction[model.geom_priority == 1, 0] = rng.uniform(*FRICTION)
    model.body_ipos[model.body(plant_.TRUNK).id] += rng.uniform(-COM, COM)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return rng.uniform(-ENCODER, ENCODER, model.nu)


def start(model, data, rng):
    """Moves the start state in `data`, which holds the reference's first frame, off the reference."""
    matrix, world = np.zeros(9), np.zeros(3)
    mujoco.mju_quat2Mat(matrix, data.qpos[3:7])
    world[:] = matrix.reshape(3, 3) @ data.qvel[3:6]             # MuJoCo keeps the root's spin in the body frame
    data.qpos[:3] += rng.uniform(-POSITION, POSITION)
    half = rng.uniform(-TILT, TILT) / 2
    (cr, cp, cy), (sr, sp, sy) = np.cos(half), np.sin(half)
    turn = np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, turn, data.qpos[3:7])
    data.qpos[3:7] = quat
    mujoco.mju_quat2Mat(matrix, quat)
    data.qvel[:3] += rng.uniform(-VELOCITY, VELOCITY)
    data.qvel[3:6] = matrix.reshape(3, 3).T @ (world + rng.uniform(-SPIN, SPIN))
    middle, reach = model.jnt_range[1:].mean(1), np.ptp(model.jnt_range[1:], axis=1) / 2
    data.qpos[7:] = np.clip(data.qpos[7:] + rng.uniform(-JOINT, JOINT, model.nu), middle - SOFT * reach, middle + SOFT * reach)
