"""Rewrite a retargeted motion for a robot made by make_robot.py, and write a clip that only stands.

    CBWBT_ROBOT=NAME python tools/convert_motion.py SOURCE.npz OUT_DIR

The joint angles and the base's pose and velocity are kept. Body poses and velocities are computed again from them with the
robot's model, because make_robot.py turned the links' frames. `stand.npz` holds the table's standing pose for 10 s.
"""
import sys
from pathlib import Path
HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME)]
import mujoco
import numpy as np
from cbwbt import motion, plant


def write(path, model, qpos, qvel):
    data, n = mujoco.MjData(model), len(qpos)
    ids = list(range(1, model.nbody))
    out = [np.zeros((n, len(ids), k), np.float32) for k in (3, 4, 3, 3)]
    for k in range(n):
        data.qpos[:], data.qvel[:] = qpos[k], qvel[k]
        mujoco.mj_forward(model, data)
        for field, value in zip(out, motion.body_state(model, data, ids)):
            field[k] = value
    np.savez(path, fps=50, joint_names=np.array(plant.JOINTS), body_names=np.array([model.body(i).name for i in ids]),
             joint_pos=qpos[:, 7:].astype(np.float32), joint_vel=qvel[:, 6:].astype(np.float32),
             body_pos_w=out[0], body_quat_w=out[1], body_lin_vel_w=out[2], body_ang_vel_w=out[3])


if __name__ == "__main__":
    source, folder = Path(sys.argv[1]), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    model = plant.build()
    with np.load(source) as d:
        assert float(np.ravel(d["fps"])[0]) == 50 and d["body_names"][0] == model.body(1).name
        joints = [list(d["joint_names"]).index(n) for n in plant.JOINTS]
        quat = d["body_quat_w"][:, 0].astype(float)
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        qpos = np.concatenate((d["body_pos_w"][:, 0], quat, d["joint_pos"][:, joints]), 1).astype(float)
        qvel = np.concatenate((d["body_lin_vel_w"][:, 0], motion.rotate_inverse(quat, d["body_ang_vel_w"][:, 0].astype(float)), d["joint_vel"][:, joints]), 1).astype(float)
    write(folder / "run.npz", model, qpos, qvel)
    stand = np.tile(plant.DEFAULT_Q, (501, 1))
    write(folder / "stand.npz", model, stand, np.zeros((501, model.nv)))
    print("wrote", folder / "run.npz", len(qpos), "frames and", folder / "stand.npz")
