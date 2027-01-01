"""What the real X2 measures, made from the simulator. Position, body velocity, contact, force and the command delay are not among the readings.

A controller with `SENSORS = "stream"` gets a packet every 20 ms with one row per 5 ms: the pelvis IMU (gyro, accelerometer, orientation) and the 31 joint
encoders (angle, rate), beside its own sent targets. Noise: joint angle +-0.01 rad plus a hidden fixed offset of up to +-0.01 rad, joint rate +-0.5 rad/s,
gyro +-0.2 rad/s (uniform), accelerometer 0.2 m/s^2 (Gaussian), roll and pitch +-0.05 rad, and a heading that drifts at a constant rate drawn for each run
(standard deviation 0.52 deg/s). At the start the measured heading is turned onto the reference's.

A controller with `SENSORS = True` gets the readings of SuperMimic's policy, once per 20 ms: joint encoders and the IMUs in pelvis and torso, with the noise
of the policy's own training. Their orientation, heading included, has no noise there.
"""

from types import SimpleNamespace

import mujoco
import numpy as np

from .plant import DT, SUBSTEPS

IMUS = "imu_0", "imu_1"  # pelvis, torso
JOINT_POS, JOINT_VEL, GYRO, GRAVITY = .01, .5, .2, .05  # half widths: rad, rad/s, rad/s, share of g


TRUE = SimpleNamespace(turn=np.eye(3), gyro=np.zeros(3), accel=np.zeros(3))  # an IMU mounted straight, without offsets


def read(model, data, bias, rng, step, imu=TRUE):
    noise = lambda half, *shape: rng.uniform(-half, half, shape)
    quat, gyro, gravity, v = np.empty((2, 4)), np.empty((2, 3)), np.empty((2, 3)), np.empty(6)
    for i, name in enumerate(IMUS):
        site = data.site(name)
        mujoco.mju_mat2Quat(quat[i], site.xmat if imu is TRUE else (site.xmat.reshape(3, 3) @ imu.turn).ravel())
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site.id, v, 1)
        gyro[i], gravity[i] = v[:3], -site.xmat[6:]
        if imu is not TRUE:
            gyro[i], gravity[i] = imu.turn.T @ gyro[i] + imu.gyro, imu.turn.T @ gravity[i]
    return SimpleNamespace(step=step, joint_pos=data.qpos[7:] + bias + noise(JOINT_POS, model.nu), joint_vel=data.qvel[6:] + noise(JOINT_VEL, model.nu),
                           quat=quat, gyro=gyro + noise(GYRO, 2, 3), gravity=gravity + noise(GRAVITY, 2, 3))


H = DT / SUBSTEPS
JOINT, RATE, ACCEL = .01, .5, .2  # half widths in rad and rad/s, standard deviation in m/s^2
WHITE, DRIFT = np.deg2rad([.137, .121, .150]), np.deg2rad(.519)
UP = np.array([0., 0., 9.81])


def matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rpy(q):
    w, x, y, z = q
    return np.array([np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
                     np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])


def quaternion(a):
    (cr, cp, cy), (sr, sp, sy) = np.cos(a / 2), np.sin(a / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


class Stream:
    """All readings between two decisions, one row every 5 ms, as a robot's drivers deliver them."""

    def __init__(self, model, rng, reference_quat, offset=0., tilt=0., imu=TRUE, held=0):
        self.imu, self.held = imu, held  # its mounting and offsets; the newest `held` rows have not arrived yet
        self.noise = lambda a, n: rng.uniform(-a, a, n)
        self.offset, self.tilt = offset, tilt  # hidden encoder offsets, and uniform noise on the measured gravity direction
        self.arm, self.rng = model.site("imu_0").pos.copy(), rng
        self.drift, self.age, self.turn = rng.normal() * DRIFT, 0., 0.
        self.heading, self.rows, self.before = rpy(reference_quat)[2], [], None

    def sample(self, data):
        """One reading of the state in `data` (qpos and qvel only). The specific force is the mean over the 5 ms before it."""
        r, q, v = self.rng, data.qpos, data.qvel
        R, w = matrix(q[3:7]), v[3:6]
        velocity, accel = v[:3] + R @ np.cross(w, self.arm), np.full(3, np.nan)
        if self.before is not None:
            self.age += H
            accel = self.before[0].T @ ((velocity - self.before[1]) / H + UP) + ACCEL * r.normal(size=3)
        self.before = R, velocity
        attitude = q[3:7]
        if self.imu is not TRUE:
            accel, attitude = self.imu.turn.T @ accel + self.imu.accel, np.empty(4)
            w = self.imu.turn.T @ w + self.imu.gyro
            mujoco.mju_mat2Quat(attitude, (R @ self.imu.turn).ravel())
        angles = rpy(attitude) + WHITE * r.normal(size=3)
        if self.tilt:
            angles[:2] += r.uniform(-self.tilt, self.tilt, 2)
        if len(self.rows) == 0 and self.age == 0:
            self.turn = self.heading - angles[2]
        angles[2] += self.turn + self.age * self.drift
        self.rows.append((w + self.noise(GYRO, 3), accel, quaternion(angles), q[7:] + self.offset + self.noise(JOINT, 31),
                          v[6:] + self.noise(RATE, 31)))

    def packet(self, step, issued):
        """All samples that arrived since the last packet, oldest first."""
        rows, self.rows = self.rows[:len(self.rows) - self.held], self.rows[len(self.rows) - self.held:]
        out = SimpleNamespace(step=step, issued=issued, **{k: np.array(x) for k, x in zip(
            ("gyro", "accel", "quat", "joint_pos", "joint_vel"), zip(*rows))})
        return out
