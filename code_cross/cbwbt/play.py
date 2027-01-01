"""Simulates one motion and shows it, with the reference as a transparent blue robot.

    python -m cbwbt.play controllers/t2 examples/squat_and_reach.npz                      # window, replayed until it is closed
    python -m cbwbt.play policies/supermimic CLIP.npz --video runs/supermimic.mp4         # film (needs ffmpeg)

The run is computed first, under the same restrictions as in the tests, and shown afterwards, so that drawing costs the controller no time.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

if "--video" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from . import evaluate, motion, plant

GHOST = np.array([.15, .45, .95, .28], np.float32)


class Scene:
    def __init__(self, robot, reference):
        self.model = plant.build(visual=True)
        self.data, self.other, self.robot, self.reference = mujoco.MjData(self.model), mujoco.MjData(self.model), robot, reference
        self.option, self.perturb = mujoco.MjvOption(), mujoco.MjvPerturb()

    def pose(self, k):
        self.data.qpos[:], self.other.qpos[:] = self.robot[k], self.reference[k]
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_forward(self.model, self.other)

    def ghost(self, scene):
        first = scene.ngeom
        mujoco.mjv_addGeoms(self.model, self.other, self.option, self.perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
        for g in scene.geoms[first:scene.ngeom]:
            g.rgba[:] = GHOST

    def film(self, path, width=1280, height=720):
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = width, height
        self.model.vis.quality.offsamples = 8
        camera = mujoco.MjvCamera()
        camera.distance, camera.azimuth, camera.elevation = 3., 140, -12
        path.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "50", "-i", "-",
                                    "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
        with mujoco.Renderer(self.model, height, width) as renderer:
            camera.lookat[:] = self.robot[0][:3]
            for k in range(len(self.robot)):
                self.pose(k)
                camera.lookat[:2] += .08 * (self.robot[k][:2] - camera.lookat[:2])
                camera.lookat[2] = .7
                renderer.update_scene(self.data, camera)
                self.ghost(renderer.scene)
                encoder.stdin.write(renderer.render().tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("ffmpeg failed")
        print("saved", path)

    def window(self):
        import mujoco.viewer
        with mujoco.viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False) as view:
            view.cam.distance, view.cam.azimuth, view.cam.elevation = 3., 140, -12
            while view.is_running():
                for k in range(len(self.robot)):
                    start = time.time()
                    if not view.is_running():
                        break
                    with view.lock():
                        self.pose(k)
                        view.cam.lookat[:] = *self.robot[k][:2], .7
                        view.user_scn.ngeom = 0
                        self.ghost(view.user_scn)
                    view.sync()
                    time.sleep(max(0, plant.DT - (time.time() - start)))
                time.sleep(.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("controller", type=Path)
    p.add_argument("clip", type=Path)
    p.add_argument("--condition", default="official", help="official, official_delay (adds 0-40 ms), clean (no randomization)")
    p.add_argument("--seed", type=int, default=0, help="which random draw")
    p.add_argument("--video", type=Path)
    a = p.parse_args()
    reference = motion.load(a.clip)
    controller = evaluate.load_controller(a.controller)(plant.build())
    result, log = evaluate.episode(controller, plant.build(), reference, a.clip, a.seed, a.condition, realtime=True, trace=True)
    seconds = result["steps"] * plant.DT
    print(f"{a.controller.name}: {'finished' if result['survival'] else result['fail'] + ' after'} {seconds:.1f} s, "
          f"joint error {result['errors']['joint_position_rad']:.3f} rad, position error {100 * result['errors']['body_position_m']:.1f} cm")
    scene = Scene(np.array([x[0] for x in log]), reference.qpos[1:])
    scene.film(a.video) if a.video else scene.window()


if __name__ == "__main__":
    main()
