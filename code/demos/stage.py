"""Closed-loop runs of a motion, with balls thrown at the robot."""

import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbwbt import evaluate, motion, plant, randomize, score, sensors

NQ, NV, RADIUS = 38, 37, .12


def with_balls(count, mass):
    """The robot of the tests, unchanged, with free balls behind it in the state."""
    robot = plant.build()
    if not count:
        return robot
    with tempfile.NamedTemporaryFile(suffix=".xml") as f:
        mujoco.mj_saveLastXML(f.name, robot)
        root = ET.parse(f.name).getroot()
    for i in range(count):
        body = ET.SubElement(root.find("worldbody"), "body", name=f"ball{i}", pos=f"{30 + i} 0 {RADIUS}")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="sphere", size=str(RADIUS), mass=str(mass), condim="3", friction=".6 .005 .0001",
                      solref="-3000 -20", contype="1", conaffinity="1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def throws(times, speed, rng):
    """(time, direction it comes from, speed, height it is aimed at) of every ball."""
    side = rng.permutation(len(times)) * 2 * np.pi / max(len(times), 1) + rng.uniform(-.3, .3, len(times))
    return [(a, b, speed, rng.uniform(.75, 1.05)) for a, b in zip(times, side)]


def steps(clip, seed=0, balls=(), mass=1., count=None, controller="controllers/x2"):
    """One run under the restrictions of the tests: hidden friction, mass centre and encoder offsets, sensor noise, motor limits, and every command late
    by its computing time. The controller is not told about the balls. Yields the state and what happened so far every 20 ms. `balls` may grow while
    the run goes on; its `count` bodies are used in turn."""
    ref, nominal, name = motion.load(clip), plant.build(), Path(clip).name
    pilot = evaluate.load_controller(ROOT / controller)(plant.build())
    count = len(balls) if count is None else count
    model = with_balls(count, mass)
    bias = randomize.plant(model, evaluate.rng_for(name, seed, "official-plant-v1"))
    data, first = mujoco.MjData(model), mujoco.MjData(nominal)
    first.qpos[:], first.qvel[:] = ref.qpos[0], ref.qvel[0]
    randomize.start(nominal, first, evaluate.rng_for(name, seed, "official-start-v1"))
    data.qpos[:NQ], data.qvel[:NV], data.ctrl[:] = first.qpos, first.qvel, ref.qpos[0, 7:] - bias
    mujoco.mj_forward(model, data)
    seen = SimpleNamespace(qpos=data.qpos[:NQ], qvel=data.qvel[:NV])  # what the sensors are made from
    stream = sensors.Stream(nominal, evaluate.rng_for(name, seed, "sensor-v1"), ref.qpos[0, 3:7], offset=bias, tilt=randomize.GRAVITY)
    stream.sample(seen)
    ids, height = [model.body(n).id for n in plant.TRACKED], plant.height_threshold(nominal)
    robot = set(range(1, nominal.nbody))
    due, issued, blocked, thrown, owner, square = [], [], 0, 0, {}, 0.
    note = dict(fell=None, seconds=0., hits=set(), thrown=0, joint_error=0., ms=[])
    pilot.reset(None, ref.window(0, 51))
    for k in range(len(ref) - 1):
        tick = k * plant.SUBSTEPS
        while thrown < len(balls) and balls[thrown][0] <= k * plant.DT:
            _, side, speed, aim = balls[thrown]
            i, thrown = thrown % count, thrown + 1
            owner[i] = thrown
            target = data.body("torso_link").xpos * [1, 1, 0] + [0, 0, aim]
            start = target + 2.6 * np.array([np.cos(side), np.sin(side), 0])
            start[2], flight = 1.0, 2.6 / speed
            velocity = (target - start) / flight + [0, 0, 9.81 * flight / 2]
            data.qpos[NQ + 7 * i:NQ + 7 * i + 7] = np.r_[start, 1, 0, 0, 0]
            data.qvel[NV + 6 * i:NV + 6 * i + 6] = np.r_[velocity, 0, 0, 0]
        if tick >= blocked:
            obs, view = stream.packet(k, np.array(issued).reshape(-1, model.nu)), ref.window(k, min(k + 51, len(ref)))
            clock = time.thread_time()
            target = pilot.act(obs, view)
            took = time.thread_time() - clock
            note["ms"].append(1e3 * took)
            late = int(np.ceil(took / model.opt.timestep))
            blocked = tick + late if late > plant.SUBSTEPS else 0
            target = np.r_[target[:29], 0., 0.]
            due.append((tick + late, target))
            if not issued:
                data.ctrl[:] = target - bias
            issued.append(target)
        for j in range(plant.SUBSTEPS):
            while due and due[0][0] <= tick + j:
                data.ctrl[:] = due.pop(0)[1] - bias
            plant.limit_speed(model, seen)
            mujoco.mj_step(model, data)
            stream.sample(seen)
            for c in data.contact:
                a, b = model.geom_bodyid[c.geom[0]], model.geom_bodyid[c.geom[1]]
                if max(a, b) >= nominal.nbody and min(a, b) in robot:
                    note["hits"].add(owner.get(int(max(a, b)) - nominal.nbody))
        mujoco.mj_kinematics(model, data)
        square += np.mean((data.qpos[7:36] - ref.qpos[k + 1, 7:36]) ** 2)
        note.update(seconds=(k + 1) * plant.DT, thrown=thrown, joint_error=float(np.sqrt(square / (k + 1))))
        if score.failed((data.xpos[ids], data.xquat[ids]), ref, k + 1, height):
            note["fell"] = (k + 1) * plant.DT
        yield data.qpos.copy(), note
        if note["fell"]:
            return


def run(*a, **b):
    """All states of a run at 50 Hz, and what happened."""
    log = []
    for state, note in steps(*a, **b):
        log.append(state)
    return np.array(log), dict(note, hits=len(note["hits"]), ms=float(np.median(note["ms"])), ms_max=float(max(note["ms"])))
