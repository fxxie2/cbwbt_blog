"""Writes examples/ROBOT.npz, a motion of 10 s made by formula: two squats with the arms raised, a turn of the waist, stand.
The joints are found from the model, so the same lines serve every robot.   python tools/make_example.py ROBOT"""
import os
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
os.environ["CBWBT_ROBOT"] = name = sys.argv[1]
sys.path[:0] = [str(HOME), str(HOME / "controller"), str(HOME / "tools")]
import mujoco
import numpy as np
from cbwbt import plant
from controller import WAIST_YAW, describe
from convert_motion import write

FPS, SECONDS = 50, 10
t = np.arange(FPS * SECONDS + 1) / FPS
bump = lambda start, length: np.sin(np.pi * np.clip((t - start) / length, 0, 1)) ** 2  # 0 outside, 1 in the middle, smooth
squat, turn = bump(1, 2) + bump(3, 2), bump(5.5, 1.8) - bump(7.3, 1.8)

model = plant.build()
robot, data = describe(model), mujoco.MjData(model)
qpos = np.tile(plant.DEFAULT_Q, (len(t), 1))
share = robot.thigh  # of the knee's angle that the hip takes, so that the hips stay above the feet
for b in range(2):
    qpos[:, 7 + robot.hip[b]] -= robot.sign_hip[b] * share * squat
    qpos[:, 7 + robot.knee[b]] += robot.sign_knee[b] * squat
    qpos[:, 7 + robot.ankle[b]] -= robot.sign_ankle[b] * (1 - share) * squat
    if robot.shoulder[b] >= 0:
        qpos[:, 7 + robot.shoulder[b]] -= robot.sign_shoulder[b] * 1.2 * squat
for j in range(robot.legs, len(plant.JOINTS)):
    if robot.kind[j] == WAIST_YAW:
        qpos[:, 7 + j] += .4 * turn
low, high = model.jnt_range[1:].T
qpos[:, 7:] = np.clip(qpos[:, 7:], low + .02, high - .02)

home = None
for row in qpos:  # the left foot stays where it stands: the rest of the body follows
    data.qpos[:] = row
    mujoco.mj_kinematics(model, data)
    foot = data.body(plant.TRACKED[3])
    if home is None:
        home = foot.xpos - [0, 0, min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in range(model.ngeom) if model.geom_priority[g] == 1)], foot.xquat.copy()
    turned, back, shift = np.empty(4), np.empty(4), np.empty(3)
    mujoco.mju_mulQuat(turned, home[1], foot.xquat * [1, -1, -1, -1])
    mujoco.mju_mulQuat(back, turned, row[3:7])
    mujoco.mju_rotVecQuat(shift, row[:3] - foot.xpos, turned)
    row[:3], row[3:7] = home[0] + shift, back
qvel = np.zeros((len(t), model.nv))
for k in range(len(t)):
    a, b = max(k - 1, 0), min(k + 1, len(t) - 1)
    mujoco.mj_differentiatePos(model, qvel[k], (b - a) / FPS, qpos[a], qpos[b])
(HOME / "examples").mkdir(exist_ok=True)
write(HOME / "examples" / f"{name}.npz", model, qpos, qvel)
print(f"examples/{name}.npz, top joint speed over its limit {np.abs(qvel[:, 6:] / plant.SPEED).max():.2f}")
