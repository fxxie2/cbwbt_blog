# Test environment for the AgiBot X2 Ultra

Two controllers that make a simulated X2 Ultra follow human motion, and one simulation to test both.

| | Where | What it is | Size | Reads |
|---|---|---|---|---|
| **Program** | `controllers/x2/` | planner and state estimator in C, no neural network | 90 KB of source code | joint encoders and pelvis IMU, with noise |
| **SuperMimic** | `policies/supermimic/` | learned policy, 100,000 updates, weights included | 35.8 MB | joint encoders and two IMUs, with noise |

Both use only what the real robot measures. The program for the robot itself is in [`robot/`](robot/README.md). The Booster T2 has its own folder, [`../code_t2/`](../code_t2/README.md).

## Install

Linux with `gcc` ([uv](https://docs.astral.sh/uv/) installs Python); `ffmpeg` only for films.

```bash
git clone https://github.com/fxxie2/cbwbt_blog.git && cd cbwbt_blog/code
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest
```

If ROS is active in your shell, run `unset PYTHONPATH` first.

## Test both controllers

```bash
python -m cbwbt.compare
```

This runs both on the example motion (two squats and a wave, 10 s), three random draws each, in simulation and in the harder test below, and prints one table. Both should finish 3/3 in each row.

## Watch a run

```bash
python -m cbwbt.play controllers/x2       examples/squat_and_reach.npz
python -m cbwbt.play policies/supermimic  examples/squat_and_reach.npz
```

A window opens; the blue robot is the reference. Add `--video runs/film.mp4` to save a film instead, `--seed 1` for another draw.

## Test on your own motions

The recorded human motions of the page are not included, because their licences do not allow passing them on. Any 50 Hz `.npz` file with the same fields as the example works; `tools/make_example.py` shows how to write one. List the files, one per line, and run

```bash
python -m cbwbt.compare --clips my_clips.txt --root my_data
```

## What the simulation enforces

| Limit | In the simulation |
|---|---|
| Motor torque | capped per joint, 120 N·m at hips and knees |
| Motor speed | no torque beyond the maker's limit, 11.9 rad/s at hips and knees; it falls off from 90 % |
| Joint range | firm stops at the X2's joint limits |
| Computing time | each command arrives late by the time its step took on one core, rounded up to 5 ms |
| Friction, mass centre, joint offsets, start pose | drawn at random for each run, as in SuperMimic's own training; the controllers are not told |
| Sensor noise | on every reading of both controllers, with a hidden offset for each joint encoder; the program's heading also drifts (`cbwbt/sensors.py`) |

The **hardware test** (second row of each table, `--conditions hardware --slow 1-3`) adds what a real robot does. The ranges are assumptions based on similar robots:

| Condition | Range, drawn for each run |
|---|---|
| Command delay | 5–25 ms, plus up to 10 ms of jitter; one command in 200 is lost |
| Sensor readings | up to 10 ms old |
| Inertial sensor | mounted up to 1.5° askew, constant offsets up to 0.01 rad/s and 0.1 m/s² |
| Motors | 85–100 % of their torque and stiffness, up to 2 N·m of dry friction in each joint |
| Mass | each part up to 8 % lighter or heavier |
| Floor, shove | leaning by up to 1°; one shove of up to 0.5 m/s |
| Computer | one to three times slower than yours, and another speed once during the run |

Not modelled: motor heating, battery sag, gear play, bending parts.

- Neither controller is told its position, its velocity, the contacts or the command delay. The program estimates them (`controllers/x2/estimator.c`).
- The program gets joint angles, rates and the IMU every 5 ms, SuperMimic once per 20 ms, as each was designed for.
- Computing time counts as delay, so keep the computer free during a test, or lower `--workers`.

A run counts as finished if the torso never gets 0.25 m too low or too high and never tilts far from the reference (`cbwbt/score.py`). In cartwheels, handstands and flips both feet must also get at least half as high as in the reference, and the head may not lie on the ground for more than half of the run.

## Results

Motions that the program was never tuned on, six random draws each, computing time counted as delay:

| Motions | Program | Program, hardware test | SuperMimic | SuperMimic, hardware test |
|---|---|---|---|---|
| LAFAN1 (walking, running, jumping, dancing, fighting) | 242 of 282 | 218 of 282 | **273** of 282 | **269** of 282 |
| Everyday motions | 531 of 552 | 526 of 552 | **539** of 552 | **539** of 552 |
| Crawling, rolling, getting up | **282** of 288 | 274 of 288 | 278 of 288 | **280** of 288 |

The program also completes 28 of 42 back flips, 5 of 6 front flips and 20 of 24 cartwheels, but no side flips. In 24 of 54 handstands it presses up onto its hands after resting on its head for 22 to 48 % of the run. In the hardware test it completes 17 of 42 back flips, 22 of 24 cartwheels, no front flip and no handstand.

The program does the same calculation on every computer. A slower processor delays its commands but does not change them, and a second pass of the first three draws finished the same number in every row. Only a safety stop depends on the clock: after 14 ms without a result, the robot keeps its last command.

## Your own controller

To test your own controller, write a folder with a `controller.py` (interface: top of `cbwbt/evaluate.py`) and pass it to `cbwbt.compare` or `cbwbt.play`. The tests run with `python -m pytest tests`.

## Sources

Robot model and surfaces: AgiBot `x2_description`. The SuperMimic policy was trained for the X2 with the recipe of [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0) on several motion collections, among them BONES-SEED (motion data by [Bones Studio](https://bones.studio)) and LAFAN1 (Ubisoft La Forge).
