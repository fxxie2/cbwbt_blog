"""The restrictions of the real robot, and the controller under them on the example motion."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from cbwbt import evaluate, motion, plant

HOME = Path(__file__).resolve().parents[1]
CLIP = HOME / "examples/squat_and_reach.npz"


def test_torque_and_joint_range_hold_against_any_target():
    model = plant.build()
    data = mujoco.MjData(model)
    rng, past = np.random.default_rng(0), 0
    data.qpos[:] = plant.DEFAULT_Q
    data.qpos[2] = 5
    for k in range(400):
        if k % 40 == 0:
            data.ctrl[:] = rng.uniform(-9, 9, model.nu)
        plant.limit_speed(model, data)
        mujoco.mj_step(model, data)
        assert (np.abs(data.actuator_force) <= plant.EFFORT + 1e-9).all()
        q, (low, high) = data.qpos[7:], model.jnt_range[1:].T
        past = max(past, (low - q).max(), (q - high).max())
    assert past < .7, past  # thrown into the stop above its top speed, where the motor cannot brake, a wrist passes it for a few steps
    data.ctrl[:] = 9
    for k in range(200):
        plant.limit_speed(model, data)
        mujoco.mj_step(model, data)
    assert (data.qpos[7:] - model.jnt_range[1:, 1]).max() < .04  # resting against it


def test_a_sensor_controller_sees_only_what_the_robot_measures():
    seen = []

    class Look:
        SENSORS = True

        def reset(self, obs, preview):
            pass

        def act(self, obs, preview):
            seen.append(obs)
            return preview.qpos[0, 7:]
    reference = motion.load(CLIP)
    evaluate.episode(Look(), plant.build(), reference, CLIP, condition="clean")
    assert set(vars(seen[0])) == {"step", "joint_pos", "joint_vel", "quat", "gyro", "gravity"}
    first = seen[0]
    assert np.abs(first.joint_pos - reference.qpos[0, 7:]).max() <= .01 and np.abs(first.gravity - [0, 0, -1]).max() < .1
    assert (first.joint_pos != reference.qpos[0, 7:]).all()  # noise on every reading


def test_visual_model_has_the_same_physics():
    a, b = plant.build(), plant.build(visual=True)
    for name in ("body_mass", "body_inertia", "body_ipos", "dof_armature", "jnt_range", "actuator_gainprm"):
        assert (getattr(a, name) == getattr(b, name)).all()
    assert b.nmesh > 30 and a.nmesh == 0


@pytest.mark.skipif(not (HOME / "controllers/t2/controller.py").exists(), reason="no T2 controller yet")
def test_the_controller_finishes_the_example(folder="controllers/t2"):
    controller = evaluate.load_controller(HOME / folder)(plant.build())
    row = evaluate.episode(controller, plant.build(), motion.load(CLIP), CLIP, condition="official_delay")
    assert row["survival"] == 1 and row["errors"]["joint_position_rad"] < .15


def test_a_motion_counts_as_done_only_if_the_feet_go_up_too():
    reference = motion.load(CLIP)
    pos = reference.pos.copy()
    pos[30:40, evaluate.FEET, 2] += 1  # the reference throws both feet up, the robot stays standing
    high = motion.Reference(reference.qpos, reference.qvel, pos, reference.quat, reference.lin, reference.ang)

    class Hold:
        reset = staticmethod(lambda obs, preview: None)
        act = staticmethod(lambda obs, preview: preview.qpos[0, 7:])
    model = plant.build()
    a, b = (evaluate.episode(Hold(), model, evaluate.motion.Reference(*(getattr(r, k)[:60] for k in r.__dataclass_fields__)), CLIP) for r in (reference, high))
    assert a["survival"] == a["done"] == 1 and b["survival"] == 1 and b["done"] == 0


def test_a_headstand_is_not_a_handstand():
    """The robot starts upside down with its head on the ground; in the reference it is held 10 cm higher."""
    model = plant.build()
    data = mujoco.MjData(model)
    q = np.r_[0, 0, 1, 0, 1, 0, 0, plant.DEFAULT_Q[7:]]  # turned half around: feet up
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    head = evaluate.head_geom(model)
    q[2] -= data.geom_xpos[head, 2] - model.geom_size[head, 0]

    def reference(up):
        rows = []
        for height in [0] + [up] * 12:
            data.qpos[:], data.qvel[:] = q + np.eye(len(q))[2] * height, 0
            mujoco.mj_forward(model, data)
            rows.append((data.qpos.copy(), data.qvel.copy(), *motion.body_state(model, data, [model.body(n).id for n in plant.TRACKED])))
        return motion.Reference(*map(np.array, zip(*rows)))

    class Hold:
        reset = staticmethod(lambda obs, preview: None)
        act = staticmethod(lambda obs, preview: preview.qpos[0, 7:])
    a, b = (evaluate.episode(Hold(), model, reference(up), CLIP) for up in (0, .1))
    assert a["survival"] == b["survival"] == 1 and a["head_down"] == 0 and a["done"] == 1
    assert b["head_down"] > .5 and b["done"] == 0
