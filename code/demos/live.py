"""Throw balls at the dancing robot.   python demos/live.py

SPACE throws a 1 kg ball from a random side, B a barrage of ten. The robot is controlled live by controllers/x2, which is not told about the balls.
The dance starts again when it is over, or when you win. Needs a screen."""

import argparse
import time

import stage
import mujoco
import mujoco.viewer
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", nargs="?", default=stage.ROOT / "examples/dance.npz")
    p.add_argument("--mass", type=float, default=1., help="of a ball, kg")
    p.add_argument("--speed", type=float, default=8., help="of a ball, m/s")
    p.add_argument("--rounds", type=int, default=10**9)
    a = p.parse_args()
    model, rng, now, balls = stage.plant.build(visual=True), np.random.default_rng(), [0.], []
    data = mujoco.MjData(model)

    def key(code):
        for i in range({32: 1, 66: 10}.get(code, 0)):
            balls.append((now[0] + .15 * i, rng.uniform(0, 2 * np.pi), a.speed, rng.uniform(.75, 1.05)))
            balls.sort(key=lambda b: b[0])

    with mujoco.viewer.launch_passive(model, data, key_callback=key, show_left_ui=False, show_right_ui=False) as view:
        view.cam.distance, view.cam.azimuth, view.cam.elevation = 3.6, 180, -10
        for seed in range(a.rounds):
            balls.clear()
            start, note = time.time(), None
            for k, (state, note) in enumerate(stage.steps(a.clip, seed, balls, a.mass, count=20)):
                if not view.is_running():
                    return
                now[0] = (k + 1) * stage.plant.DT
                with view.lock():
                    data.qpos[:] = state[:stage.NQ]
                    mujoco.mj_forward(model, data)
                    view.cam.lookat[:] = *state[:2], .7
                    view.user_scn.ngeom = 0
                    for ball in state[stage.NQ:].reshape(-1, 7)[:min(note["thrown"], 20)]:
                        mujoco.mjv_initGeom(view.user_scn.geoms[view.user_scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, stage.RADIUS), ball[:3],
                                            np.eye(3).ravel(), np.array([1, .42, .08, 1], np.float32))
                        view.user_scn.ngeom += 1
                view.sync()
                time.sleep(max(0, start + now[0] - time.time()))
            print(f"round {seed + 1}: " + ("you win, it fell" if note["fell"] else "the robot wins") + f" after {note['seconds']:.1f} s and {note['thrown']} balls, "
                  f"{len(note['hits'])} hit", flush=True)


if __name__ == "__main__":
    main()
