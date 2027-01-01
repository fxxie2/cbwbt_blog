"""Closed-loop evaluation of a code controller on clips of the robot in CBWBT_ROBOT.

    python -m cbwbt.evaluate controllers/NAME --clips LIST --root CLIP_DIR [--seeds 3] [--workers 16] [--out F.json]

A controller directory holds controller.py with a class Controller:

    Controller(model)             once per process; may compile C with gcc. `model` is the nominal MjModel (a copy).
    reset(obs, preview)           at the start of every episode
    act(obs, preview) -> target   every 20 ms: 29 joint position targets in rad: all joints but the two of the head, MJCF order (or all 31)

A run survives if the robot never falls (score.failed). It is `done` if, in addition, both feet get at least half as high as in the reference, where the
reference lifts both high (cartwheels, handstands, flips), and if the head does not lie on the ground for more than half of the run
while the reference holds it at least 5 cm above (a handstand is not a headstand).

obs is a namespace: step, qpos, qvel (exact simulator state), lag (command delay in 5 ms ticks), ctrl (target now in
force), issued (all targets sent so far, [n, 31]), qacc_warmstart. preview is a Reference window: preview.qpos[0] is
the reference at the current instant, preview.qpos[1] the one the state is scored against after this command, up to
--preview frames ahead and shorter at the clip's end.

Condition `official` is the domain randomization of official SuperMimic (cbwbt/randomize.py): hidden foot friction, trunk centre
of mass and joint encoder offsets, and a start off the reference; no push and no command delay. `official_delay` adds the delay.
Condition `hardware` adds to `official` what a real robot does (randomize.hardware): commands 5-35 ms late with jitter and losses, sensor readings up to 10 ms old,
weaker motors, joint friction, wrong masses, an IMU mounted askew with offsets, a sloping floor and a shove. The controller is told none of it.
`--slow K` stands for a computer K times slower: every clock of the processor time that the controller or the referee reads runs K times faster.
`--slow LOW-HIGH` draws K for every run, and once more at a random moment on the way: a computer of unknown speed that other programs or heat can slow down.
The state in obs stays exact; obs.ctrl and obs.issued are the targets as sent, without the hidden encoder offsets.

A class with `SENSORS = "stream"` or `SENSORS = True` gets only the robot's sensor readings (cbwbt/sensors.py) as obs, in place of all of the above.
"""

import argparse
import contextlib
import copy
import ctypes
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from . import motion, plant, randomize, score, sensors

MAX_STEPS = 500
FEET = [3, 6]  # slots of the two feet among the tracked bodies
OFFICIAL = "official", "official_delay", "hardware"
BUILD_SUFFIXES = {".so", ".o", ".pyc"}


def source_bytes(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*")
               if p.is_file() and p.suffix not in BUILD_SUFFIXES and p.suffix != ".md")


def load_controller(folder):
    path = Path(folder).resolve() / "controller.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"controller_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Controller


def head_geom(model):
    """The sphere that stands for the head in contact."""
    return next((g for g in range(model.ngeom) if "head" in model.body(model.geom_bodyid[g]).name and model.geom_contype[g] | model.geom_conaffinity[g]), None)


def rng_for(clip, seed, salt):
    key = hashlib.sha256(f"{salt}:{Path(clip).name}:{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little"))


def perturb(model, rng):
    """Plant mismatch the controller is not told about."""
    m = copy.copy(model)
    scale = rng.uniform(.9, 1.1, m.nbody)
    m.body_mass[:] *= scale
    m.body_inertia[:] *= scale[:, None]
    m.body_ipos[m.body(plant.TRUNK).id] += rng.uniform(-.02, .02, 3)
    strength = rng.uniform(.9, 1.1, m.nu)
    m.actuator_gainprm[:, 0] *= strength
    m.actuator_biasprm[:, 1:3] *= strength[:, None]
    m.geom_friction[m.geom_priority == 1, 0] = rng.uniform(.4, .9)
    data = mujoco.MjData(m)
    mujoco.mj_setConst(m, data)
    return m


def episode(controller, nominal, ref, clip, seed=0, condition="clean", preview=50, realtime=False, trace=False):
    """One clip from its first frame. Command delay: U{0..8} physics ticks, held."""
    rng = rng_for(clip, seed, "draw-v1")
    lag = int(rng.integers(0, 9))
    model = perturb(nominal, rng_for(clip, seed, "mismatch-v1")) if condition == "mismatch" else nominal
    bias = np.zeros(nominal.nu)
    if condition in OFFICIAL:
        model = copy.copy(nominal)
        bias = randomize.plant(model, rng_for(clip, seed, "official-plant-v1"))
        lag *= condition == "official_delay"
    real = randomize.hardware(model, rng_for(clip, seed, "hardware-v1"), ref.qpos[0, :2]) if condition == "hardware" else None
    motor, imu, age = (real.motor, real.imu, real.age) if real else (1., sensors.TRUE, 0)
    rise = real.rise if real else lambda xy: 0.  # heights count from the floor below: the reference was made on a level one
    link, arrives = rng_for(clip, seed, "link-v1"), 0
    if real:
        lag = real.latency
    push_rng = rng_for(clip, seed, "push-v1")
    steps = min(len(ref) - 1, MAX_STEPS)
    push_at, push_dir = int(push_rng.uniform(.25, .75) * steps), push_rng.uniform(0, 2 * np.pi)
    ids = [model.body(n).id for n in plant.TRACKED]
    height = plant.height_threshold(nominal)
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = ref.qpos[0], ref.qvel[0]
    if condition in OFFICIAL:
        randomize.start(model, data, rng_for(clip, seed, "official-start-v1"))
    data.ctrl[:] = ref.qpos[0, 7:] - bias  # the drives servo on encoders that read `bias` too high
    mujoco.mj_forward(model, data)
    clock = time.process_time if realtime else time.perf_counter  # own processor time: the load of others is not the controller's
    due, issued, wall = [], [], []  # due: (physics tick, target)
    sums, total, fail, log, blocked = {}, 0., None, [], 0
    fastest = beyond = 0.  # highest joint speed over its motor's limit; farthest a joint was pressed past its range, rad
    low, high = nominal.jnt_range[1:][plant.DRIVEN].T
    lift = np.zeros(2)  # highest point of the lower ankle: robot, reference
    head, shadow, down = head_geom(nominal), mujoco.MjData(nominal), 0  # steps with the head on the ground where the reference holds it up
    previous = plant.DEFAULT_Q[7:].copy()

    noise = rng_for(clip, seed, "sensor-noise-v1")
    only_sensors = getattr(controller, "SENSORS", False)
    stream = sensors.Stream(nominal, rng_for(clip, seed, "sensor-v1"), ref.qpos[0, 3:7], offset=bias,
                            tilt=randomize.GRAVITY if condition in OFFICIAL else 0., imu=imu, held=age) if only_sensors == "stream" else None
    for _ in range(1 + age if stream else 0):
        stream.sample(data)
    past, old = [(data.qpos.copy(), data.qvel.copy())] * (age + 1), mujoco.MjData(model)  # for a policy whose readings are old

    def observe(k):
        if stream:
            return stream.packet(k, np.array(issued).reshape(-1, model.nu))
        if only_sensors:
            if not age:
                return sensors.read(model, data, bias, noise, k, imu)
            old.qpos[:], old.qvel[:] = past[0]
            for f in (mujoco.mj_kinematics, mujoco.mj_comPos, mujoco.mj_comVel):
                f(model, old)
            return sensors.read(model, old, bias, noise, k, imu)
        return SimpleNamespace(step=k, qpos=data.qpos.copy(), qvel=data.qvel.copy(), lag=lag, ctrl=data.ctrl + bias,
                               issued=np.array(issued).reshape(-1, model.nu), qacc_warmstart=data.qacc_warmstart.copy())

    window = lambda k: ref.window(k, min(k + preview + 1, len(ref)))
    computer = rng_for(clip, seed, "computer-v1")
    change_at = int(computer.uniform(.25, .75) * steps)
    set_speed(computer)
    controller.reset(None if stream else observe(0), window(0))
    for k in range(steps):
        tick = k * plant.SUBSTEPS
        if k == change_at:
            set_speed(computer)
        if tick >= blocked:
            obs, view = observe(k), window(k)
            start = clock()
            target = controller.act(obs, view)
            wall.append(clock() - start)
            target = plant.full(target)
            if not np.isfinite(target).all():
                fail = "nonfinite command"
                break
            late = int(np.ceil(wall[-1] / model.opt.timestep)) if realtime else 0
            blocked = tick + late if late > plant.SUBSTEPS else 0  # a late tick skips the calls it overruns
            if real:
                arrives = max(arrives, tick + lag + late + int(link.integers(0, real.jitter + 1)))
                if link.random() >= randomize.LOST or not issued:
                    due.append((arrives, target))
            else:
                due.append((tick + lag + late, target))
            if not issued:
                data.ctrl[:] = target - bias  # the evaluator backfills its cleared delay line with the first command
            issued.append(target)
        if k == push_at and (real or condition == "push"):
            data.qvel[:2] += (real.push if real else .5) * np.array([np.cos(push_dir), np.sin(push_dir)])
        for j in range(plant.SUBSTEPS):
            while due and due[0][0] <= tick + j:
                data.ctrl[:] = due.pop(0)[1] - bias
            plant.limit_speed(model, data, motor)
            mujoco.mj_step(model, data)
            if stream:
                stream.sample(data)
            if age:
                past = [*past[1:], (data.qpos.copy(), data.qvel.copy())]
            fastest = max(fastest, np.abs(data.qvel[6:] / plant.SPEED)[plant.DRIVEN].max())
            q = data.qpos[7:][plant.DRIVEN]
            beyond = max(beyond, (q - high).max(), (low - q).max())
        plant.limit_speed(model, data, motor)
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all() or data.warning.number[mujoco.mjtWarning.mjWARN_BADQACC]:
            fail = "simulation"
            break
        body = motion.body_state(model, data, ids)
        body[0][:, 2] -= rise(data.qpos[:2])
        lift = np.maximum(lift, [body[0][FEET, 2].min(), ref.pos[k + 1, FEET, 2].min()])
        shadow.qpos[:] = ref.qpos[k + 1]
        mujoco.mj_kinematics(nominal, shadow)
        if head is not None:
            radius = nominal.geom_size[head, 0]
            down += data.geom_xpos[head, 2] - rise(data.geom_xpos[head, :2]) < radius + .005 and shadow.geom_xpos[head, 2] > radius + .05
        q = data.qpos[7:][plant.DRIVEN]
        for name, value in score.errors(q, data.qvel[6:][plant.DRIVEN], body, ref, k + 1).items():
            sums[name] = sums.get(name, 0.) + float(value)
        total += score.reward(q, body, ref, k + 1, issued[-1], previous)
        previous = issued[-1]
        if trace:
            log.append((data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.actuator_force.copy()))
        if score.failed(body, ref, k + 1, height):
            fail = "fell"
            break
    done = k + 1
    ms = 1e3 * np.array(wall)
    done_too = fail is None and (lift[1] < .4 or lift[0] >= .5 * lift[1]) and down <= .5 * steps  # no bending down for a cartwheel, no headstand for a handstand
    # Share of the reference's path that the robot covered up to the last step, along the reference's own displacement.
    path = ref.qpos[done, :2] - ref.qpos[0, :2]
    travel = float((data.qpos[:2] - ref.qpos[0, :2]) @ path / (path @ path)) if path @ path > .25 else None
    result = dict(clip=str(clip), seed=seed, condition=condition, lag_ms=5 * lag, survival=float(fail is None), done=float(done_too), lift=lift.tolist(), travel=travel,
                  head_down=float(down / done), fail=fail, steps=done, planned=steps, top_speed=float(fastest), past_range=float(beyond), normalized_return=total / (.1 * steps),
                  errors={a: b / done for a, b in sums.items()},
                  ms=dict(p50=float(np.median(ms)), p99=float(np.quantile(ms, .99)), max=float(ms.max()),
                          misses=int((ms > 20).sum())))
    return (result, log) if trace else result


_worker = {}


def _init(folder):
    model = plant.build()
    _worker.update(model=model, controller=load_controller(folder)(plant.build()), refs={})


def _run(job):
    path, seed, condition, preview, realtime = job
    try:
        return episode(_worker["controller"], _worker["model"], motion.load(path), path, seed, condition, preview, realtime)
    except Exception as error:  # a crash is a failed episode, reported as such
        return dict(clip=str(path), seed=seed, condition=condition, survival=0., steps=0, planned=1, errors={},
                    normalized_return=0., fail=f"crash: {type(error).__name__}: {error}"[:300],
                    ms=dict(p50=0., p99=0., max=0., misses=0))


def summarize(rows):
    done = [r for r in rows if r["survival"]]
    mean = lambda rs, f: float(np.mean([f(r) for r in rs])) if rs else None
    keys = sorted({k for r in rows for k in r["errors"]})
    return dict(episodes=len(rows), survival=mean(rows, lambda r: r["survival"]), done=mean(rows, lambda r: r.get("done", 0.)),
                progress=mean(rows, lambda r: r["steps"] / r["planned"]),
                normalized_return=mean(rows, lambda r: r["normalized_return"]),
                errors_all={k: mean([r for r in rows if k in r["errors"]], lambda r: r["errors"][k]) for k in keys},
                errors_survived={k: mean(done, lambda r: r["errors"][k]) for k in keys},
                crashes=sum(str(r["fail"]).startswith("crash") for r in rows),
                ms_p50=float(np.median([r["ms"]["p50"] for r in rows])),
                ms_p99=float(np.quantile([r["ms"]["p99"] for r in rows], .99)),
                ms_max=max(r["ms"]["max"] for r in rows), deadline_misses=sum(r["ms"]["misses"] for r in rows))


CLOCK = """#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <time.h>
double cbwbt_slow;
int clock_gettime(clockid_t id, struct timespec *t) {
    static int (*real)(clockid_t, struct timespec *);
    if (!real) real = dlsym(RTLD_NEXT, "clock_gettime");
    if (!cbwbt_slow) cbwbt_slow = atof(getenv("CBWBT_SLOW"));  // LOW until the first run draws its own
    int r = real(id, t);
    if (!r && (id == CLOCK_PROCESS_CPUTIME_ID || id == CLOCK_THREAD_CPUTIME_ID)) {
        double s = cbwbt_slow * (t->tv_sec + 1e-9 * t->tv_nsec);
        t->tv_sec = s;
        t->tv_nsec = 1e9 * (s - t->tv_sec);
    }
    return r;
}
"""


def set_speed(rng):
    """Under --slow LOW-HIGH, draws how many times slower the computer is from now on."""
    low, _, high = os.environ.get("CBWBT_SLOW", "").partition("-")
    if high:
        ctypes.c_double.in_dll(ctypes.CDLL(None), "cbwbt_slow").value = rng.uniform(float(low), float(high))


@contextlib.contextmanager
def slower(k):
    """Processes started inside see their processor time run k times faster, as if the computer were k times slower. k: a number or "LOW-HIGH"."""
    if str(k) in ("1", "1.0"):
        yield
        return
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "clock.c").write_text(CLOCK)
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", f"{d}/clock.so", f"{d}/clock.c", "-ldl"], check=True)
        before = os.environ.get("LD_PRELOAD")
        os.environ.update(CBWBT_SLOW=str(k), LD_PRELOAD=f"{d}/clock.so" + (f":{before}" if before else ""))
        try:
            yield
        finally:
            del os.environ["CBWBT_SLOW"], os.environ["LD_PRELOAD"]
            if before:
                os.environ["LD_PRELOAD"] = before


def run(folder, jobs, workers, slow=1.):
    """Episodes of one controller in parallel processes, in the order they finish."""
    load_controller(folder)(plant.build())  # build any compiled part once before the workers start
    with slower(slow), mp.get_context("spawn").Pool(min(workers, len(jobs)), _init, (str(folder),)) as pool:
        yield from pool.imap_unordered(_run, jobs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("controller", type=Path)
    p.add_argument("--clips", type=Path, required=True, help="text file, one clip path per line relative to --root")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--conditions", default="clean", help="comma list of clean, official, official_delay, hardware, push, mismatch")
    p.add_argument("--slow", default="1", help="stand for a computer this many times slower, or LOW-HIGH: another speed in every run and once on the way (use with --realtime)")
    p.add_argument("--preview", type=int, default=50, help="future reference frames (20 ms each) the controller sees")
    p.add_argument("--realtime", action="store_true", help="delay every command by the processor time of its step, rounded up to 5 ms; overruns skip ticks")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="only the first N clips")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    clips = [c for c in a.clips.read_text().split("\n") if c.strip()][:a.limit]
    jobs = [(str(a.root / c), s, cond, a.preview, a.realtime) for cond in a.conditions.split(",") for c in clips
            for s in range(a.first_seed, a.first_seed + a.seeds)]
    start, rows = time.time(), []
    for r in run(a.controller, jobs, a.workers, a.slow):
        rows.append(r)
        print(f"{r['condition']:8s} {'ok  ' if r['survival'] else 'FAIL'} {r['steps']:3d}/{r['planned']:3d} "
              f"ret {r['normalized_return']:.3f} p99 {r['ms']['p99']:.2f} ms {Path(r['clip']).name[:70]} "
              f"s{r['seed']} {r['fail'] or ''}", flush=True)
    rows.sort(key=lambda r: (r["condition"], r["clip"], r["seed"]))
    out = dict(controller=a.controller.name, slow=a.slow if "-" in a.slow else float(a.slow), source_bytes=source_bytes(a.controller), clips=a.clips.name,
               preview=a.preview, realtime=a.realtime, seconds=time.time() - start,
               summary={c: summarize([r for r in rows if r["condition"] == c]) for c in a.conditions.split(",")})
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(out, episodes=rows)))


if __name__ == "__main__":
    main()
