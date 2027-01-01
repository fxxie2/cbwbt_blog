"""Films of the dance of choreography.py, path-traced in a white studio.

    python demos/film.py crew       # 16 robots, each with its own hidden friction, mass centre and encoder offsets
    python demos/film.py dodgeball  # one robot dances on while balls hit it

Every robot is a complete closed-loop run under the restrictions of the tests (demos/stage.py), computed first and drawn afterwards. Needs ffmpeg and
Blender 5 with an NVIDIA GPU (environment CYCLES=CUDA, HIP or METAL for others). The environment can name the programs: FFMPEG, BLENDER, FONT (a .ttf)."""

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import stage

CLIP = stage.ROOT / "examples/dance.npz"
MASS, SPEED, FPS = 1., 8., 25
PAPER, INK, GREY, LINE, ORANGE = (253, 253, 253), (22, 24, 27), (122, 127, 134), (214, 217, 221), (226, 84, 34)
WORDS = dict(crew=("One program, sixteen different robots", "Each has its own hidden friction, mass centre and encoder offsets"),
             dodgeball=("Dancing under fire", "1 kg balls at 8 m/s, never announced to the controller"))
NOTE = "90 KB of code. No neural network, no sampling. Reads joint encoders and one IMU."


def dodge(seed, count):
    """Balls from 1.5 s on, evenly spaced in time, from random sides."""
    return stage.throws(np.linspace(1.5, 13, count), SPEED, np.random.default_rng(100 + seed)) if count else ()


def solo(job):
    seed, count = job
    return stage.run(CLIP, seed, dodge(seed, count), MASS)


def scene(name, logs, size, samples):
    """Where everything is, 25 times a second."""
    model = stage.plant.build()
    data, step = mujoco.MjData(model), round(1 / FPS / stage.plant.DT)
    frames = range(0, max(map(len, logs)), step)
    spots = [((1.5 - row) * 1.35, (col - 1.5) * 1.75 + (.44 if row % 2 else -.44)) for row in range(4) for col in range(4)] if name == "crew" else [(0, 0)]
    pos, quat = np.empty((len(frames), len(logs), model.nbody, 3)), np.empty((len(frames), len(logs), model.nbody, 4))
    balls = np.zeros((len(frames), (logs[0].shape[1] - stage.NQ) // 7, 4))
    for t, k in enumerate(frames):
        for n, log in enumerate(logs):
            state = log[min(k, len(log) - 1)]
            data.qpos[:] = state[:stage.NQ]
            data.qpos[:2] += spots[n]
            mujoco.mj_kinematics(model, data)
            pos[t, n], quat[t, n] = data.xpos, data.xquat
        for i, ball in enumerate(logs[0][min(k, len(logs[0]) - 1)][stage.NQ:].reshape(-1, 7)):
            balls[t, i] = *ball[:3], stage.RADIUS * (np.hypot(*ball[:2]) < 14)
    go = np.linspace(0, 1, len(frames))
    turn, rise, far, aim, lens = ((np.deg2rad(-17 + 26 * go), 13., 15.5, (0, 0, .5), 60) if name == "crew" else (np.deg2rad(24 - 48 * go), 7., 7.5, (0, 0, .7), 70))
    rise = np.deg2rad(rise)
    look = np.tile(np.array(aim, float), (len(frames), 1))
    eye = look + far * np.stack([np.cos(rise) * np.cos(turn), np.cos(rise) * np.sin(turn), np.full(len(frames), np.sin(rise))], 1)
    return dict(bodies=[model.body(i).name for i in range(model.nbody)], pos=pos, quat=quat, balls=balls, look=look, eye=eye, lens=lens, size=size, samples=samples)


def words(name, picture, time, thrown):
    """The drawn picture on paper, with its title."""
    page = Image.new("RGB", picture.size, PAPER)
    page.paste(picture, mask=picture.getchannel("A").point(lambda x: max(0, x - 3) * 255 / 252))  # without the faintest noise of the shadows
    draw, (w, h) = ImageDraw.Draw(page), picture.size

    def text(x, y, size, words, fill, anchor="ls", weight=400):
        if "FONT" in os.environ:
            font = ImageFont.truetype(os.environ["FONT"], size * h)
            try:
                font.set_variation_by_axes([weight])
            except OSError:
                pass
        else:
            font = ImageFont.load_default(size * h)
        draw.text((x * h, y * h), words, font=font, fill=fill, anchor=anchor)
        return draw.textlength(words, font=font) / h

    right = w / h - .09
    text(.09, .115, .041, WORDS[name][0], INK, weight=450)
    text(.09, .158, .0225, WORDS[name][1], GREY)
    x, y, r = right - text(right, .112, .0205, "Simulation", INK, "rs") - .02, .1055, .0055
    draw.polygon([((x + a) * h, (y + b) * h) for a, b in ((r, 0), (0, r), (-r, 0), (0, -r))], outline=INK)
    draw.line([(.09 * h, .915 * h), (right * h, .915 * h)], fill=LINE, width=max(1, round(h / 720)))
    text(.09, .948, .019, NOTE, GREY)
    if name == "dodgeball":
        wide = text(right, .885, .041, str(thrown), ORANGE, "rs", 500)
        text(right - wide - .012, .885, .0205, "balls", GREY, "rs")
    return page


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", choices=("crew", "dodgeball"))
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--balls", type=int, default=24)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--workers", type=int, default=2, help="Blenders at once")
    p.add_argument("--stills", type=float, nargs="*", help="only these moments, in seconds, as one picture")
    a = p.parse_args()
    a.out = a.out or stage.ROOT / f"runs/{a.scene}.mp4"
    jobs = [(a.seed + i, 0) for i in range(16)] if a.scene == "crew" else [(a.seed, a.balls)]
    with ProcessPoolExecutor(min(len(jobs), max(1, (os.cpu_count() or 4) // 8)), get_context("spawn")) as pool:
        logs, notes = zip(*pool.map(solo, jobs))
    for (seed, _), n in zip(jobs, notes):
        print(f"robot {seed}: " + ("finished" if n["fell"] is None else f"fell at {n['fell']:.1f} s") + f", {n['hits']} of {n['thrown']} balls hit, "
              f"joint error {n['joint_error']:.3f} rad, {n['ms']:.1f} ms a step", flush=True)
    s = scene(a.scene, logs, tuple(int(x) for x in a.size.split("x")), a.samples)
    times = np.arange(len(s["pos"])) / FPS
    if a.stills:
        pick = [int(x * FPS) for x in a.stills]
        times = times[pick]
        s.update({k: s[k][pick] for k in ("pos", "quat", "balls", "look", "eye")})
    work = a.out.with_suffix(".frames")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    np.savez(work / "scene.npz", **s)
    draw = lambda i: subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--python-exit-code", "1", "-P", Path(__file__).with_name("blender.py"), "--",
                                     work / "scene.npz", work, str(i), str(a.workers)], check=True, stdout=subprocess.DEVNULL)
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(draw, range(a.workers)))
    falls = [t for t, *_ in dodge(a.seed, a.balls)]
    pages = (words(a.scene, Image.open(work / f"{i:05d}.png"), t, sum(x <= t for x in falls)) for i, t in enumerate(times))
    if a.stills:
        rows = [np.asarray(x) for x in pages]
        Image.fromarray(np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows) // 2 * 2, 2)])).save(a.out)
    else:
        film = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", a.size, "-r", str(FPS), "-i", "-",
                                 "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
        for page in pages:
            film.stdin.write(page.tobytes())
        film.stdin.close()
        if film.wait():
            raise SystemExit("ffmpeg failed")
    shutil.rmtree(work)
    print("saved", a.out, a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
