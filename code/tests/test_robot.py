"""The robot-side program, driven by simulated messages: the same path as on the X2, without ROS."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from cbwbt import evaluate, motion, plant, sensors
from robot.host import TICK, Host, turn, up

HOME = Path(__file__).resolve().parents[1]


class Bench:
    """A simulated X2 that sends sensor messages and obeys joint commands one tick later. Its IMU starts with an arbitrary heading."""

    def __init__(self, controller=None):
        self.model, self.ref = plant.build(), motion.load(HOME / "examples/squat_and_reach.npz")
        table = json.loads((plant.ASSETS / "x2.json").read_text())["joints"]
        self.host = Host(controller or evaluate.load_controller(HOME / "controllers/x2")(plant.build()), self.ref, table)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.ref.qpos[0]
        self.data.ctrl[:] = self.ref.qpos[0, 7:]
        self.stream = sensors.Stream(self.model, np.random.default_rng(0), self.ref.qpos[0, 3:7])
        self.now, self.command = 0., None

    def tick(self, joints=True, flip=1.):
        still = self.host.phase != "track"  # held by a crane until the motion begins
        self.stream.sample(self.data)
        gyro, accel, quat, q, dq = self.stream.rows.pop()
        if still:
            accel = 9.81 * up(quat)
        for group in (range(0, 12), range(12, 15), range(15, 29), range(29, 31)) if joints else ():
            self.host.joints(self.now, list(group), q[group], dq[group])
        self.host.imu(self.now, turn(1.3, quat), gyro, flip * accel)
        late, self.command = self.command, self.host.tick(self.now)
        if late:
            self.data.ctrl[:] = late[0]
        self.now += TICK
        if not still:
            plant.limit_speed(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
        return self.command


def ready(bench):
    for _ in range(700):
        target, kp, kd = bench.tick() or (None, 1, 1)
    assert bench.host.phase == "hold" and np.allclose(target[:29], bench.ref.qpos[0, 7:36])


def test_the_motion_runs_to_its_end_from_messages_alone():
    bench = Bench()
    ready(bench)
    assert bench.host.start() == ""
    error = []
    while bench.host.phase == "track":
        bench.tick()
        k = min(len(error) // 4, len(bench.ref) - 1)
        error.append(abs(bench.data.qpos[2] - bench.ref.qpos[k, 2]))
    assert bench.host.reason == "the motion is over", bench.host.reason
    assert max(error) < .06, max(error)
    target, kp, kd = bench.tick()
    assert (kp == 0).all() and (kd > 0).all()


class Still:
    def reset(self, obs, preview): self.home = preview.qpos[0, 7:]
    def act(self, obs, preview): return self.home


@pytest.mark.parametrize("what", ["silence", "operator", "lean", "number"])
def test_it_goes_to_damping_when_something_is_wrong(what):
    bench = Bench(Still())
    ready(bench)
    assert bench.host.start() == ""
    for _ in range(40):
        bench.tick()
    if what == "operator":
        bench.host.stop()
    if what == "lean":
        bench.data.qpos[3:7] = np.cos(.4), np.sin(.4), 0, 0
    if what == "number":
        bench.host.controller.home = np.full(31, np.nan)
    for _ in range(20):
        command = bench.tick(joints=what != "silence")
    assert bench.host.phase == "stopped" and (command[1] == 0).all() and np.isfinite(command[0]).all()
    assert bench.host.start() != ""


def test_it_does_not_start_with_a_reversed_accelerometer():
    bench = Bench(Still())
    for _ in range(700):
        bench.tick(flip=-1.)
    assert "accelerometer" in bench.host.start() and bench.host.phase == "hold"
