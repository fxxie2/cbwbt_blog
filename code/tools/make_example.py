"""Writes examples/squat_and_reach.npz, a motion made by formula, so that the tests run without any recorded clip:
stand, two squats with the arms raised, a turn of the waist to each side with a wave, stand.   python tools/make_example.py"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbwbt import motion, plant

FPS, SECONDS = 50, 10
t = np.arange(FPS * SECONDS + 1) / FPS


def bump(start, length):
    """0 outside [start, start + length], 1 in the middle, smooth."""
    return np.sin(np.pi * np.clip((t - start) / length, 0, 1)) ** 2


squat = bump(1, 2) + bump(3, 2)
turn = bump(5.5, 1.8) - bump(7.3, 1.8)
wave = bump(5.5, 3.6)
q = np.tile(plant.DEFAULT_Q[7:], (len(t), 1))
add = lambda joint, x: q.__setitem__((slice(None), plant.JOINTS.index(joint + "_joint")), q[:, plant.JOINTS.index(joint + "_joint")] + x)
for side in ("left", "right"):
    add(side + "_hip_pitch", -.62 * squat)
    add(side + "_knee", 1.0 * squat)
    add(side + "_ankle_pitch", -.38 * squat)
    add(side + "_shoulder_pitch", -1.2 * squat)
add("waist_yaw", .5 * turn)
add("right_shoulder_pitch", -1.6 * wave)
add("right_elbow", -.5 * wave * (1 + .5 * np.sin(2 * np.pi * 1.2 * t)))

model = plant.build()
data = mujoco.MjData(model)
feet = [i for i in range(model.ngeom) if model.geom_priority[i] == 1]
qpos = np.concatenate([np.tile(plant.DEFAULT_Q[:7], (len(t), 1)), q], 1)
home = None
for row in qpos:  # keep the left foot where it stands and level: the rest of the body follows
    data.qpos[:] = row
    mujoco.mj_kinematics(model, data)
    foot = data.body("left_ankle_roll_link")
    if home is None:
        low = min(data.geom_xpos[i][2] - model.geom_size[i][0] for i in feet)
        home = foot.xpos - [0, 0, low], foot.xquat.copy()
    back, turnback = np.empty(4), np.empty(4)
    mujoco.mju_mulQuat(turnback, home[1], foot.xquat * [1, -1, -1, -1])
    mujoco.mju_mulQuat(back, turnback, row[3:7])
    shift = np.empty(3)
    mujoco.mju_rotVecQuat(shift, row[:3] - foot.xpos, turnback)
    row[:3], row[3:7] = home[0] + shift, back
qvel = np.zeros((len(t), model.nv))
for k in range(len(t)):
    a, b = max(k - 1, 0), min(k + 1, len(t) - 1)
    mujoco.mj_differentiatePos(model, qvel[k], (b - a) / FPS, qpos[a], qpos[b])
bodies = [model.body(i).name for i in range(1, model.nbody)]
state = []
for a, b in zip(qpos, qvel):
    data.qpos[:], data.qvel[:] = a, b
    mujoco.mj_forward(model, data)
    state.append(motion.body_state(model, data, range(1, model.nbody)))
pos, quat, lin, ang = (np.stack(x).astype(np.float32) for x in zip(*state))
out = ROOT / "examples/squat_and_reach.npz"
np.savez_compressed(out, fps=FPS, joint_names=plant.JOINTS, body_names=bodies, joint_pos=qpos[:, 7:].astype(np.float32),
                    joint_vel=qvel[:, 6:].astype(np.float32), body_pos_w=pos, body_quat_w=quat, body_lin_vel_w=lin, body_ang_vel_w=ang)
print(out, out.stat().st_size, "bytes; top joint speed over its limit %.2f" % np.abs(qvel[:, 6:35] / plant.SPEED[:29]).max())
