"""Condition `hardware` and option --slow: what they change, and that nothing else changes."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from cbwbt import evaluate, motion, plant, randomize, sensors

HOME = Path(__file__).resolve().parents[1]


class Hold:
    """Sends the reference's joint angles and keeps every packet."""
    SENSORS = "stream"

    def __init__(self):
        self.seen = []

    def reset(self, obs, preview):
        pass

    def act(self, obs, preview):
        self.seen.append(obs)
        return preview.qpos[0, 7:]


def reference(n=60):
    """The robot standing still in its usual pose."""
    model = plant.build()
    data = mujoco.MjData(model)
    data.qpos[:] = plant.DEFAULT_Q
    mujoco.mj_kinematics(model, data)
    ids, still = [model.body(b).id for b in plant.TRACKED], np.zeros((n, len(plant.TRACKED), 3))
    return motion.Reference(np.tile(plant.DEFAULT_Q, (n, 1)), np.zeros((n, model.nv)), np.tile(data.xpos[ids], (n, 1, 1)), np.tile(data.xquat[ids], (n, 1, 1)), still, still)


def test_draws_stay_in_their_ranges_and_change_the_plant():
    seen = []
    for s in range(40):
        m = plant.build()
        mass, friction = m.body_mass.copy(), m.dof_frictionloss.copy()
        h = randomize.hardware(m, np.random.default_rng(s), np.array([1., 2.]))
        seen.append((h.latency, h.jitter, h.age))
        assert .85 <= h.motor.min() and h.motor.max() <= 1 and 0 <= h.push <= .5
        assert (np.abs(m.body_mass[1:] / mass[1:] - 1) <= .0801).all() and (m.dof_frictionloss[6:] >= friction[6:]).all() and (m.dof_frictionloss[6:] <= friction[6:] + 2).all()
        assert 2 * np.degrees(np.arccos(min(1., m.geom_quat[m.geom("floor").id][0]))) <= 1.001 and np.allclose(h.imu.turn @ h.imu.turn.T, np.eye(3))
        assert (m.geom_pos[m.geom("floor").id, :2] == [1, 2]).all()
        d, f = mujoco.MjData(m), m.geom("floor").id
        mujoco.mj_forward(m, d)  # the floor of the running simulation, not only the model's numbers
        up = d.geom_xmat[f].reshape(3, 3)[:, 2]
        assert np.degrees(np.arccos(up[2])) <= 1.001 and up[2] < 1 and h.rise([1, 2]) == 0
        assert abs(up @ (np.array([4., -1., h.rise(np.array([4., -1.]))]) - d.geom_xpos[f])) < 1e-9
    low, high = np.min(seen, 0), np.max(seen, 0)
    assert (low == [1, 0, 0]).all() and (high == [5, 2, 2]).all()


def test_old_readings_are_the_same_readings_later():
    m = plant.build()
    d = mujoco.MjData(m)
    d.qpos[:] = plant.DEFAULT_Q
    now, old = (sensors.Stream(m, np.random.default_rng(1), plant.DEFAULT_Q[3:7], held=h) for h in (0, 2))
    a, b = [], []
    now.sample(d)
    for _ in range(3):
        old.sample(d)
    a.append(now.packet(0, None)); b.append(old.packet(0, None))
    for k in range(1, 5):
        for j in range(4):
            d.qpos[7] = .001 * (4 * k + j)
            now.sample(d); old.sample(d)
        a.append(now.packet(k, None)); b.append(old.packet(k, None))
    assert [len(x.gyro) for x in a] == [len(x.gyro) for x in b] == [1, 4, 4, 4, 4]
    late, early = np.concatenate([x.joint_pos[:, 0] for x in b[2:]]), np.concatenate([x.joint_pos[:, 0] for x in a[2:]])
    assert np.abs(late - early + .002).max() < .0201  # two ticks behind, up to the noise of both


def test_a_straight_imu_reads_as_before_and_a_crooked_one_is_turned():
    m = plant.build()
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[3:6] = plant.DEFAULT_Q, [.3, -.2, .5]
    turn = np.zeros(9)
    mujoco.mju_quat2Mat(turn, np.array([np.cos(.05), np.sin(.05), 0, 0]))
    crooked = SimpleNamespace(turn=turn.reshape(3, 3), gyro=np.array([.01, 0, 0]), accel=np.zeros(3))
    out = []
    for imu in (sensors.TRUE, crooked):
        s = sensors.Stream(m, np.random.default_rng(3), plant.DEFAULT_Q[3:7], imu=imu)
        s.sample(d); s.packet(0, None); s.sample(d)
        out.append(s.packet(1, None))
    assert np.allclose(out[1].gyro[0], crooked.turn.T @ (out[0].gyro[0] - (g := out[0].gyro[0] - d.qvel[3:6])) + crooked.gyro + g)
    assert np.allclose(sensors.matrix(out[1].quat[0])[2], sensors.matrix(out[0].quat[0])[2] @ crooked.turn, atol=.02)


def test_commands_come_late_and_in_order():
    r, lags = reference(), []
    for s in range(6):
        result, log = evaluate.episode(Hold(), plant.build(), r, f"stand{s}", 0, "hardware", trace=True)
        lags.append(result["lag_ms"])
        assert result["steps"] > 10
    assert 5 <= min(lags) and max(lags) <= 25 and len(set(lags)) > 1


def clocks():
    """Processor time in s: as programs read it, and as the operating system counts it, which --slow leaves alone."""
    import resource
    import time
    u = resource.getrusage(resource.RUSAGE_SELF)
    return np.array([time.process_time(), u.ru_utime + u.ru_stime])


def spin(seconds):
    """How many times faster the processor time of this process runs than it should."""
    start = end = clocks()
    while end[1] - start[1] < seconds:
        end = clocks()
    return (end - start)[0] / (end - start)[1]


def test_slow_clock_stretches_processor_time_only():
    import multiprocessing as mp
    with evaluate.slower(3.), mp.get_context("spawn").Pool(1) as pool:
        slow = pool.apply(spin, (.2,))
    with evaluate.slower(1.), mp.get_context("spawn").Pool(1) as pool:
        plain = pool.apply(spin, (.2,))
    assert abs(slow - 3) < .05 and abs(plain - 1) < .05, (slow, plain)


class Work(Hold):
    """The same work in every decision: about 1 ms of a fast computer."""

    def act(self, obs, preview):
        a = np.ones((40, 40))
        for _ in range(60):
            a = np.tanh(a @ a / 1600)
        return preview.qpos[0, 7:]


def paces(seed):
    """How many times slower the computer seems in every decision of a run."""
    seen, act = [], Work.act
    c = Work()

    def timed(obs, preview):
        start = clocks()
        target = act(c, obs, preview)
        took = clocks() - start
        seen.append(took[0] / took[1])
        return target
    c.act = timed
    evaluate.episode(c, plant.build(), reference(100), "stand", seed, "official", realtime=True)
    return seen


def test_a_range_of_speeds_differs_between_runs_and_once_on_the_way():
    import multiprocessing as mp
    out = {}
    for k in ("1", "1-3"):
        with evaluate.slower(k), mp.get_context("spawn").Pool(1) as pool:
            out[k] = [(np.median(x[:len(x) // 4]), np.median(x[3 * len(x) // 4:])) for x in pool.map(paces, range(6))]
    plain, drawn = np.array(out["1"]), np.array(out["1-3"])
    assert np.abs(plain - 1).max() < .05 and .95 < drawn.min() and drawn.max() < 3.05 and np.ptp(drawn) > .8, (plain, drawn)
    assert np.abs(drawn[:, 0] - drawn[:, 1]).max() > .4, (plain, drawn)
    assert len(paces(0)) > 20  # outside `slower` nothing is drawn and nothing breaks
