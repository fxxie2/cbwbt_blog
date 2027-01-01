"""The official SuperMimic randomization: right ranges, hidden from the controller, and nothing else changed."""

import copy

import mujoco
import numpy as np
import pytest

from cbwbt import evaluate, plant, randomize
from test_referee import Hold, model, stand  # noqa: F401

BEFORE = {'clean': 0.6775752846444016, 'push': 0.5406303042131876, 'mismatch': 0.6944017716889207}  # first T2 plant, 30 December


def test_plant_draws_fill_the_official_ranges(model):  # noqa: F811
    torso, foot = model.body(plant.TRUNK).id, np.flatnonzero(model.geom_priority == 1)
    com, friction, offset = [], [], []
    for seed in range(400):
        m = copy.copy(model)
        offset.append(randomize.plant(m, np.random.default_rng(seed)))
        com.append(m.body_ipos[torso] - model.body_ipos[torso])
        friction.append(m.geom_friction[foot, 0])
        others = np.arange(model.nbody) != torso
        assert (m.body_ipos[others] == model.body_ipos[others]).all() and (m.body_mass == model.body_mass).all()
        assert (m.actuator_gainprm == model.actuator_gainprm).all()
    com, friction, offset = map(np.array, (com, friction, offset))
    assert (np.ptp(friction, axis=1) == 0).all() and .3 <= friction.min() < .32 and 1.18 < friction.max() <= 1.2
    assert np.allclose(np.abs(com).max(0), [.025, .05, .05], rtol=.03) and (np.abs(com) <= [.025, .05, .05]).all()
    assert .0099 < np.abs(offset).max() <= .01


def test_start_is_the_reference_plus_world_frame_offsets(model):  # noqa: F811
    r = np.random.default_rng(0)
    base = mujoco.MjData(model)
    base.qpos[:] = plant.DEFAULT_Q
    base.qpos[3:7] = np.array([.5, .5, -.5, .5])
    base.qvel[:6] = r.normal(size=6)
    rot = lambda q: (lambda m: (mujoco.mju_quat2Mat(m, q), m.reshape(3, 3))[1])(np.zeros(9))
    rows = []
    for seed in range(400):
        d = mujoco.MjData(model)
        d.qpos[:], d.qvel[:] = base.qpos, base.qvel
        randomize.start(model, d, np.random.default_rng(seed))
        a, b = rot(base.qpos[3:7]), rot(d.qpos[3:7])
        turn = b @ a.T  # Rz(yaw) Ry(pitch) Rx(roll) about the world axes
        angles = [np.arctan2(turn[2, 1], turn[2, 2]), -np.arcsin(turn[2, 0]), np.arctan2(turn[1, 0], turn[0, 0])]
        rows.append(np.r_[d.qpos[:3] - base.qpos[:3], angles, d.qvel[:3] - base.qvel[:3], b @ d.qvel[3:6] - a @ base.qvel[3:6]])
        middle, reach = model.jnt_range[1:].mean(1), .45 * np.ptp(model.jnt_range[1:], axis=1)
        assert np.abs(d.qpos[7:] - np.clip(base.qpos[7:], middle - reach, middle + reach)).max() <= .1 + 1e-12 and (d.qvel[6:] == base.qvel[6:]).all()
    limit = np.array([.05, .05, .01, .1, .1, .2, .5, .5, .2, .52, .52, .78])
    assert (np.abs(rows) <= limit + 1e-9).all() and np.allclose(np.abs(rows).max(0), limit, rtol=.04)


def test_controller_sees_no_delay_and_no_offsets(model, stand):  # noqa: F811
    control = Hold()
    first = evaluate.episode(control, model, stand, "x", seed=1, condition="official")
    assert first["lag_ms"] == 0 and all(o.lag == 0 for o, _ in control.seen)
    for obs, _ in control.seen[1:]:
        assert np.allclose(obs.ctrl, obs.issued[-1], atol=1e-12)  # as sent, although the drives got something else
    offset = randomize.plant(copy.copy(model), evaluate.rng_for("x", 1, "official-plant-v1"))
    _, log = evaluate.episode(Hold(), model, stand, "x", seed=1, condition="official", trace=True)
    assert np.allclose(log[5][2], stand.qpos[0, 7:] * np.isin(np.arange(31), plant.DRIVEN) - offset, atol=1e-12)
    assert evaluate.episode(Hold(), model, stand, "x", seed=1, condition="official") ["normalized_return"] == first["normalized_return"]
    late = [evaluate.episode(Hold(), model, stand, "x", seed=s, condition="official_delay")["lag_ms"] for s in range(12)]
    assert max(late) > 0 and late == [evaluate.episode(Hold(), model, stand, "x", seed=s)["lag_ms"] for s in range(12)]


def test_other_conditions_are_untouched(model, stand):  # noqa: F811
    value = {c: evaluate.episode(Hold(), model, stand, "x", condition=c)["normalized_return"] for c in ("clean", "push", "mismatch")}
    assert value == pytest.approx(BEFORE, abs=1e-12)
