"""Referee checks that need no clip files: a synthetic standing reference."""

import mujoco
import numpy as np
import pytest

from cbwbt import evaluate, motion, plant, score


@pytest.fixture(scope="module")
def model():
    return plant.build()


@pytest.fixture(scope="module")
def stand(model):
    data = mujoco.MjData(model)
    data.qpos[:] = plant.DEFAULT_Q
    mujoco.mj_forward(model, data)
    body = motion.body_state(model, data, [model.body(n).id for n in plant.TRACKED])
    n = 60
    return motion.Reference(*(np.repeat(x[None], n, 0) for x in (data.qpos.copy(), data.qvel.copy(), *body)))


class Hold:
    def __init__(self, value=None):
        self.value, self.seen = value, []

    def reset(self, obs, preview):
        pass

    def act(self, obs, preview):
        self.seen.append((obs, len(preview)))
        return preview.qpos[0, 7:] if self.value is None else self.value(obs)


def test_perfect_state_scores_perfectly(model, stand):
    body = tuple(x[0] for x in (stand.pos, stand.quat, stand.lin, stand.ang))
    q = stand.qpos[0, 7:][plant.DRIVEN]
    assert max(score.errors(q, 0 * q, body, stand, 0).values()) < 1e-6
    assert score.reward(q, body, stand, 0, plant.DEFAULT_Q[7:], plant.DEFAULT_Q[7:]) == pytest.approx(.1 - .04 * (score.SOFT[0] - q + np.abs(score.SOFT[0] - q)).sum() / 2
                                                                                                    - .04 * np.maximum(q - score.SOFT[1], 0).sum())  # Booster's rest pose has the elbow yaw at its stop
    assert not score.failed(body, stand, 0, .25)


def test_fall_and_tilt_end_the_episode(stand):
    pos, quat = stand.pos[0].copy(), stand.quat[0].copy()
    pos[score.ANCHOR, 2] -= .3
    assert score.failed((pos, quat), stand, 0, .2475)
    quat[score.ANCHOR] = np.cos(.6), np.sin(.6), 0, 0  # 69 degrees: gravity z changes by 0.64
    assert not score.failed((stand.pos[0], quat), stand, 0, .2475)
    quat[score.ANCHOR] = np.cos(.7), np.sin(.7), 0, 0  # 80 degrees: 0.83
    assert score.failed((stand.pos[0], quat), stand, 0, .2475)


def test_delay_line_and_preview(model, stand):
    control = Hold(lambda obs: stand.qpos[0, 7:] + 1e-3 * (obs.step + 1))
    evaluate.episode(control, model, stand, "delay", seed=3, preview=10)
    lag, i = control.seen[0][0].lag, plant.DRIVEN[9]
    for obs, _ in control.seen[4:20]:
        sent = [k for k in range(obs.step) if 4 * k + lag <= 4 * obs.step - 1]
        assert obs.ctrl[i] == pytest.approx(stand.qpos[0, 7 + i] + 1e-3 * (sent[-1] + 1))
    assert control.seen[0][1] == 11 and control.seen[-1][1] <= 11


def test_crash_timing_and_conditions(model, stand):
    assert evaluate.episode(Hold(lambda o: np.full(29, np.nan)), model, stand, "nan")["fail"] == "nonfinite command"
    rows = [evaluate.episode(Hold(), model, stand, "x", condition=c) for c in ("clean", "push", "mismatch")]
    assert len({r["normalized_return"] for r in rows}) == 3
    again = evaluate.episode(Hold(), model, stand, "x", condition="mismatch")
    assert again["normalized_return"] == rows[2]["normalized_return"]  # deterministic, nominal model untouched


def test_realtime_mode_charges_a_slow_controller(model, stand):
    import time

    def busy(o):  # own processor time counts; waiting would not
        end = time.process_time() + .03
        while time.process_time() < end:
            pass
        return stand.qpos[0, 7:]
    slow = Hold(busy)
    out = evaluate.episode(slow, model, stand, "slow", realtime=True)
    assert out["ms"]["misses"] == len(slow.seen) and len(slow.seen) <= out["steps"] / 2 + 1


def test_motors_have_a_speed_limit(model):
    data, i = mujoco.MjData(model), plant.JOINTS.index("left_knee_pitch_joint")

    def torque(share, error):  # the knee turning at this share of its limit, its target far ahead (+) or behind (-)
        data.qpos[:], data.qvel[:] = plant.DEFAULT_Q, 0
        data.qpos[2], data.qvel[6 + i] = 3, share * plant.SPEED[i]
        data.ctrl[:] = plant.DEFAULT_Q[7:]
        data.ctrl[i] += error * 4
        plant.limit_speed(model, data)
        mujoco.mj_forward(model, data)
        return data.actuator_force[i] / plant.EFFORT[i]
    assert plant.SPEED[i] == pytest.approx(20.944, abs=1e-3)
    for sign in (1, -1):
        for brake in (1, -1):  # Booster's curve is the same in both directions
            assert [brake * sign * torque(sign * s, brake * sign * 9) for s in (0, .29, .5, 1, 2)] == pytest.approx([1, 1, .5 * 191.489 / 135, 0, 0], abs=1e-4)

    def top(limited):  # a knee in the air, driven as hard as it can be
        data.qpos[:], data.qvel[:], model.actuator_forcerange[:, 1] = plant.DEFAULT_Q, 0, plant.EFFORT
        data.qpos[2], speed = 3, []
        data.ctrl[:] = plant.DEFAULT_Q[7:]
        data.ctrl[i] += 9
        for _ in range(20):
            if limited:
                plant.limit_speed(model, data)
            mujoco.mj_step(model, data)
            speed.append(data.qvel[6 + i] / plant.SPEED[i])
        return max(speed)
    assert .8 < top(True) < 1.3 < top(False)
