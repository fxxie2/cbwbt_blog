"""The dance of demos/ stays within the motors' speed, and the program finishes it under fire."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "demos")]
import stage
from cbwbt import motion, plant

CLIP = ROOT / "examples/dance.npz"


def test_dance_is_within_motor_speed():
    ref = motion.load(CLIP)
    assert len(ref) == 701
    assert np.abs(ref.qvel[:, 6:35] / plant.SPEED[:29]).max() < 1.05


def test_balls_leave_the_robot_unchanged():
    robot, crowd = plant.build(), stage.with_balls(3, 1.)
    n = robot.nbody
    assert crowd.nq == robot.nq + 21 and crowd.nu == robot.nu
    for name in ("body_mass", "body_ipos", "body_inertia"):
        np.testing.assert_allclose(getattr(crowd, name)[:n], getattr(robot, name), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(crowd.actuator_gainprm, robot.actuator_gainprm, rtol=1e-4)
    np.testing.assert_allclose(crowd.geom_solref[:robot.ngeom], robot.geom_solref, rtol=1e-4)


def test_program_dances_on_while_balls_hit_it():
    balls = stage.throws(np.linspace(1.5, 13, 12), 8., np.random.default_rng(0))
    states, note = stage.run(CLIP, 0, balls)
    assert note["fell"] is None and len(states) == 700
    assert note["thrown"] == 12 and note["hits"] >= 10
