"""A dance written as code: every pose is a formula of time, no motion capture.   python demos/choreography.py

Arms and waist are set directly. The legs follow by inverse kinematics from where the feet stand, how low the pelvis is and which foot carries the
weight. Writes examples/dance.npz, 14 s at 120 beats a minute."""

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbwbt import motion, plant

FPS, SECONDS, BEAT = 50, 14, .5
t = np.arange(FPS * SECONDS + 1) / FPS
beat = 2 * np.pi * t / BEAT


def on(start, stop, ramp=.4):
    """Smoothly 0 -> 1 -> 0, 1 between start and stop."""
    s = lambda x: (lambda c: c * c * c * (c * (6 * c - 15) + 10))(np.clip(x, 0, 1))
    return s((t - start) / ramp + .5) * s((stop - t) / ramp + .5)


def swing(start, length):
    return np.sin(np.pi * np.clip((t - start) / length, 0, 1)) ** 2


q = np.tile(plant.DEFAULT_Q[7:], (len(t), 1))
index = lambda joint: plant.JOINTS.index(joint + "_joint")


def move(joint, weight, target):
    """Blend a joint towards `target` where `weight` is 1."""
    i = index(joint)
    q[:, i] += weight * (target - q[:, i])


# 1  groove (1-4 s): bounce on every beat, arms swing against the waist
groove, half = on(1, 4), np.sin(beat / 2)
move("waist_yaw", groove, .35 * half)
for side, s in (("left", 1), ("right", -1)):
    move(f"{side}_shoulder_pitch", groove, -.25 + s * .75 * half)
    move(f"{side}_shoulder_roll", groove, s * .3)
    move(f"{side}_elbow", groove, -1.45)
# 2  a wave runs from the left hand to the right hand and back (4-7 s)
wave = on(4.1, 7, .5)
for side, s in (("left", 1), ("right", -1)):
    run = lambda lag: np.sin(2 * np.pi * (t - 4) / 1.5 - lag)
    a, b, c = (0, .8, 1.6) if s > 0 else (4.0, 3.2, 2.4)
    move(f"{side}_shoulder_pitch", wave, 0.)
    move(f"{side}_shoulder_roll", wave, s * (1.5 + .33 * run(c)))
    move(f"{side}_shoulder_yaw", wave, -s * 1.57)
    move(f"{side}_elbow", wave, -.5 + .45 * run(b))
    move(f"{side}_wrist_pitch", wave, .3 * run(a))
move("waist_roll", wave, .12 * np.sin(2 * np.pi * (t - 4) / 1.5 - 2))
# 3  disco (7-9 s): one arm to the sky, then the other
for k in range(2):
    w, s = on(7.15 + k, 8.15 + k, .5), 1 if k else -1
    up, down = ("left", "right")[::s]
    move(f"{up}_shoulder_pitch", w, -2.5)
    move(f"{up}_shoulder_roll", w, s * .55)
    move(f"{up}_elbow", w, -.15)
    move(f"{down}_shoulder_pitch", w, .35)
    move(f"{down}_shoulder_roll", w, -s * .75)
    move(f"{down}_elbow", w, -1.5)
    move("waist_yaw", w, s * .4)
# 4  the crane (9.4-12.4 s): on one leg with open wings, then the kick
crane, kick = on(9.5, 12.3, .7), swing(11.1, .9)
for side, s in (("left", 1), ("right", -1)):
    move(f"{side}_shoulder_pitch", crane, 0.)
    move(f"{side}_shoulder_roll", crane, s * (1.75 - .9 * kick + .12 * np.sin(beat / 2)))
    move(f"{side}_shoulder_yaw", crane, -s * 1.57)
    move(f"{side}_elbow", crane, -.6 + .3 * kick)
# 5  finish (12.8 s on): low, both arms up
final = on(12.9, 99, .5)
for side, s in (("left", 1), ("right", -1)):
    move(f"{side}_shoulder_pitch", final, -2.45)
    move(f"{side}_shoulder_roll", final, s * .45)
    move(f"{side}_elbow", final, -.2)

# The legs: pelvis drop, weight shift (+ left), feet
drop = .03 + groove * .07 * (1 - np.cos(beat)) / 2 + wave * .02 + on(7.1, 9.1) * .05 * (1 - np.cos(beat)) / 2 + .15 * final
stand = on(9.6, 12.2, .8)                                           # all weight on the left foot
shift = .035 * groove * np.sin(beat / 4) + .03 * on(7.1, 9.1) * np.sin(beat / 2) + stand * .137
lift = on(10.1, 11.95, .7)                                          # the right foot leaves the floor
right_up, right_out = lift * (.22 + .16 * kick), lift * (.05 + .38 * kick)

model = plant.build()
data = mujoco.MjData(model)
data.qpos[:] = plant.DEFAULT_Q
mujoco.mj_forward(model, data)
feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
sole = min(data.geom_xpos[i][2] - model.geom_size[i][0] for i in range(model.ngeom) if model.geom_priority[i] == 1)
home = [data.xpos[i] - [0, 0, sole] for i in feet]
height, centre = data.qpos[2] - sole, data.subtree_com[0][:2] * [1, 0]
pose, qpos, legs = data.qpos.copy(), [], np.r_[6:18]
pose[2] = height
jac, rot, com, err = np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.zeros(3)
for k in range(len(t)):
    pose[7:] = np.r_[pose[7:19], q[k, 12:]]
    for _ in range(12):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        A, b = [], []
        for side, i in enumerate(feet):
            goal = home[side] + (np.array([right_out[k], 0, right_up[k]]) if side else 0)
            mujoco.mj_jacBody(model, data, jac, rot, i)
            tilt = data.xquat[i] * np.array([1, -1, -1, -1])
            if side:
                mujoco.mju_mulQuat(tilt, np.array([np.cos(.25 * kick[k]), 0, -np.sin(.25 * kick[k]), 0]), tilt.copy())
            mujoco.mju_quat2Vel(err, tilt, 1)
            loose = 1 - .6 * lift[k] if side else 1
            A += [10 * jac, 4 * loose * rot]
            b += [10 * (goal - data.xpos[i]), 4 * loose * err.copy()]
        mujoco.mj_jacSubtreeCom(model, data, com, 0)
        A.append(5 * com[:2])
        b.append(5 * (centre + [0, shift[k]] - data.subtree_com[0][:2]))
        level = np.zeros((4, model.nv))
        level[0, 2], level[1:, 3:6] = 3, 2 * np.eye(3)
        mujoco.mju_quat2Vel(err, pose[3:7] * [1, -1, -1, -1], 1)
        A.append(level)
        b.append(np.r_[3 * (height - drop[k] - pose[2]), 2 * err])
        rest = np.zeros((12, model.nv))
        rest[:, legs] = .05 * np.eye(12)
        A.append(rest)
        b.append(.05 * (plant.DEFAULT_Q[7:19] - pose[7:19]))
        A, b = np.vstack(A)[:, :18], np.concatenate(b)  # the pelvis and the legs move, the rest is given
        step = np.zeros(model.nv)
        step[:18] = np.linalg.solve(A.T @ A + 1e-6 * np.eye(18), A.T @ b)
        mujoco.mj_integratePos(model, pose, step, 1)
        pose[7:] = np.clip(pose[7:], model.jnt_range[1:, 0] + .02 * (model.jnt_range[1:, 1] - model.jnt_range[1:, 0]),
                           model.jnt_range[1:, 1] - .02 * (model.jnt_range[1:, 1] - model.jnt_range[1:, 0]))
    qpos.append(pose.copy())
qpos = np.array(qpos)

qvel = np.zeros((len(t), model.nv))
for k in range(len(t)):
    a, b = max(k - 1, 0), min(k + 1, len(t) - 1)
    mujoco.mj_differentiatePos(model, qvel[k], (b - a) / FPS, qpos[a], qpos[b])
state = []
for a, b in zip(qpos, qvel):
    data.qpos[:], data.qvel[:] = a, b
    mujoco.mj_forward(model, data)
    state.append(motion.body_state(model, data, range(1, model.nbody)))
pos, quat, lin, ang = (np.stack(x).astype(np.float32) for x in zip(*state))
out = ROOT / "examples/dance.npz"
np.savez_compressed(out, fps=FPS, joint_names=plant.JOINTS, body_names=[model.body(i).name for i in range(1, model.nbody)],
                    joint_pos=qpos[:, 7:].astype(np.float32), joint_vel=qvel[:, 6:].astype(np.float32),
                    body_pos_w=pos, body_quat_w=quat, body_lin_vel_w=lin, body_ang_vel_w=ang)
print(out, out.stat().st_size, "bytes; top joint speed over its limit %.2f" % np.abs(qvel[:, 6:35] / plant.SPEED[:29]).max(),
      "; lowest foot point %.3f m" % min(pos[:, i - 1, 2].min() for i in feet))
