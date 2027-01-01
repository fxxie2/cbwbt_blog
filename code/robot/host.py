"""Between the X2's messages and the controller, without ROS, so that it can be tested in simulation.

Feed it every message as it arrives, call tick() every 5 ms, and send what tick() returns. Phases:

    wait     until every joint and the pelvis IMU have been heard
    ramp     the joints move to the first pose of the motion within `ramp` seconds
    hold     they stay there until start() is called
    track    the controller runs, one decision every 20 ms
    stopped  damping only: after the motion, after stop(), or when something is wrong (`reason` says what)
"""

from types import SimpleNamespace
import threading

import numpy as np

TICK, SUBSTEPS = .005, 4


def turn(yaw, q):
    """The orientation q (w, x, y, z), turned about the vertical."""
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    w, x, y, z = q
    return np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])


def heading(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def up(q):
    """The vertical in the frame of the IMU."""
    w, x, y, z = q
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class Host:
    def __init__(self, controller, reference, table, ramp=3., stale=.05, lean=.5):
        """table: the joints of assets/x2.json. stale: the longest silence of a sensor, s. lean: the largest tilt away from the reference, rad."""
        self.controller, self.reference, self.ramp, self.stale, self.lean = controller, reference, ramp, stale, lean
        self.kp, self.kd, effort = (np.array([j[k] for j in table]) for k in ("kp", "kd", "effort"))
        low, high = np.array([j["range"] for j in table]).T
        self.low, self.high = low - effort / self.kp, high + effort / self.kp  # farther targets give no more torque
        self.q, self.dq, self.heard = np.full(31, np.nan), np.zeros(31), np.full(31, -np.inf)
        self.quat = self.gyro = None
        self.accel, self.imu_heard = [], -np.inf
        self.lock = threading.Lock()  # messages arrive in another thread
        self.phase, self.reason, self.begun, self.halted = "wait", "", None, False

    def joints(self, now, index, position, velocity):
        with self.lock:
            self.q[index], self.dq[index], self.heard[index] = position, velocity, now

    def imu(self, now, quat, gyro, accel):
        """Pelvis IMU: orientation (w, x, y, z), angular rate (rad/s) and specific force (m/s^2, about +9.81 upward at rest), in its own frame."""
        with self.lock:
            self.quat, self.gyro, self.imu_heard = np.array(quat) / np.linalg.norm(quat), np.array(gyro), now
            self.accel.append(accel)

    def start(self):
        """Begin the motion. Returns an empty string or what speaks against it."""
        if self.halted or self.phase != "hold":
            return f"not ready, phase {self.phase}"
        with self.lock:
            quat, force = self.quat.copy(), np.mean(self.rest, 0) if self.rest else np.zeros(3)
        if np.linalg.norm(force - 9.81 * up(quat)) > 1.5:
            return f"accelerometer reads {force.round(1)} at rest, expected {(9.81 * up(quat)).round(1)}: check its axes and sign"
        if np.arccos(np.clip(up(quat) @ up(self.reference.qpos[0, 3:7]), -1, 1)) > .15:
            return "the pelvis leans more than 0.15 rad away from the first pose of the motion"
        self.turned = heading(self.reference.qpos[0, 3:7]) - heading(quat)
        self.issued, self.rows, self.count, self.last = [], [], 0, None
        self.controller.reset(None, self.reference.window(0, min(51, len(self.reference))))
        self.phase = "track"
        return ""

    def stop(self, reason="stopped by the operator"):
        """From any thread. The next tick, or the one that is running, switches to damping, and nothing but a new Host leaves it."""
        if not self.halted:
            self.reason, self.halted = reason, True

    def tick(self, now):
        """Every 5 ms. Returns (target, kp, kd) to send, or None while there is nothing to send."""
        with self.lock:
            q, dq, quat, gyro = self.q.copy(), self.dq.copy(), self.quat, self.gyro
            silent = now - min(self.heard.min(), self.imu_heard)
            accel, self.accel = np.mean(self.accel, 0) if self.accel else None, []
        if self.phase == "wait":
            if self.halted or silent > self.stale:
                return None
            self.phase, self.begun, self.first, self.rest = "ramp", now, q, []
        if silent > self.stale:
            self.stop(f"no sensor data for {1e3 * silent:.0f} ms")
        if self.halted:
            self.phase = "stopped"
            return np.where(np.isfinite(q), q, 0.), 0 * self.kp, self.kd
        if self.phase in ("ramp", "hold"):
            s = min((now - self.begun) / self.ramp, 1.)
            if s == 1. and self.phase == "ramp":
                self.phase = "hold"
            if accel is not None:
                self.rest = [*self.rest[-99:], accel]
            goal = np.r_[self.reference.qpos[0, 7:36], 0., 0.]
            return self.first + s * s * (3 - 2 * s) * (goal - self.first), self.kp, self.kd
        # track
        if accel is None:  # no IMU message within these 5 ms
            accel = self.last if self.last is not None else 9.81 * up(quat)
        self.last = accel
        self.rows.append((gyro, accel if self.count else np.full(3, np.nan), turn(self.turned, quat), q, dq))
        k, sub = divmod(self.count, SUBSTEPS)
        self.count += 1
        if sub:
            return None
        if k >= len(self.reference) - 1:
            self.stop("the motion is over")
            return self.tick(now)
        measured = turn(self.turned, quat)
        if np.arccos(np.clip(up(measured) @ up(self.reference.qpos[k, 3:7]), -1, 1)) > self.lean:
            self.stop("the pelvis leans too far away from the reference")
            return self.tick(now)
        obs = SimpleNamespace(step=k, issued=np.array(self.issued).reshape(-1, 31),
                              **{name: np.array(x, float) for name, x in zip(("gyro", "accel", "quat", "joint_pos", "joint_vel"), zip(*self.rows))})
        self.rows = []
        target = self.controller.act(obs, self.reference.window(k, min(k + 51, len(self.reference))))
        if not np.isfinite(target).all():
            self.stop("the controller returned a value that is not a number")
        if self.halted:  # also when stop() was called during the computation
            return self.tick(now)
        target = np.clip(np.r_[target[:29], 0., 0.], self.low, self.high)
        self.issued.append(target)
        return target, self.kp, self.kd
