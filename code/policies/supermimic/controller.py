"""The learned policy of official SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0), trained for the X2 with 100,000 updates, in NumPy.

One network turns ten future reference frames (0.9 s) into 32 numbers. A second one turns these and the last ten sensor readings into 29 joint
targets. The policy reads the robot's sensors only (`SENSORS`), not the simulator's state.
"""

from pathlib import Path

import mujoco
import numpy as np
from scipy.special import erf

FRAMES = np.arange(10) * 5  # future reference frames, 20 ms each
TORSO = 7                   # its place among the tracked bodies


class Controller:
    SENSORS = True

    def __init__(self, model):
        with np.load(Path(__file__).with_name("supermimic_x2_100k.npz")) as f:
            self.w = {k: f[k] for k in f.files}
        self.model, self.data = model, mujoco.MjData(model)

    def network(self, name, x):
        """Four blocks of linear map, layer normalization and GELU, then a linear map."""
        w = self.w
        for i in range(5):
            x = w[f"{name}_{i}_weight"] @ x + w[f"{name}_{i}_bias"]
            if i < 4:
                x = (x - x.mean()) / np.sqrt(x.var() + 1e-5) * w[f"{name}_{i}_scale"] + w[f"{name}_{i}_shift"]
                x = .5 * x * (1 + erf(x * np.float32(.5 ** .5)))
        return x

    def joints(self, x, offset=0.):
        """The policy numbers and signs its joints in its own way."""
        return self.w["joint_sign"] * (x[..., self.w["joint_order"]] - offset)

    def goal(self, obs, preview):
        """Reference joints and joint speeds, and the reference torso's orientation seen from the robot's."""
        k = np.minimum(FRAMES, len(preview) - 1)
        q, dq = self.joints(preview.qpos[k, 7:], self.w["joint_offset"]), self.joints(preview.qvel[k, 6:])
        self.data.qpos[3:7], self.data.qpos[7:36] = obs.quat[0], obs.joint_pos[:29]
        mujoco.mj_kinematics(self.model, self.data)
        torso, turn, matrix, rotation = self.data.body("torso_link").xquat * [1, -1, -1, -1], np.empty(4), np.empty(9), []
        for quat in preview.quat[k, TORSO]:
            mujoco.mju_mulQuat(turn, torso, quat)
            mujoco.mju_quat2Mat(matrix, turn)
            rotation.append(matrix.reshape(3, 3)[:, :2].ravel())
        return np.concatenate([np.hstack([q, dq]).ravel(), *rotation])

    def reset(self, obs, preview):
        self.action, self.readings = np.zeros(29), None

    def act(self, obs, preview):
        w, normal = self.w, lambda x, name: ((x - w[name + "_mean"]) / w[name + "_std"]).astype(np.float32)
        now = np.concatenate([self.joints(obs.joint_pos, w["joint_offset"]) - w["default"], self.joints(obs.joint_vel),
                              obs.gyro[0], obs.gravity[0], obs.gyro[1], obs.gravity[1], self.action])
        self.readings = np.tile(now, (10, 1)) if self.readings is None else np.vstack([self.readings[1:], now])
        plan = np.tanh(self.network("encoder", normal(self.goal(obs, preview), "goal")))
        self.action = self.network("decoder", np.concatenate([plan, normal(self.readings, "reading").ravel()])).astype(float)
        target = np.zeros(29)
        target[w["joint_order"]] = w["joint_sign"] * (w["default"] + w["action_scale"] * self.action) + w["joint_offset"]
        return target
