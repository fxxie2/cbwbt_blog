# Heuristic learning for humanoid whole-body tracking

Fengze Xie, Yuyang Wang, Lizhi Yang, Yisong Yue

**No neural network. No sampling. No GPU.** Rules and a physics model.

Two programs make the humanoids AgiBot X2 Ultra and Booster T2 follow human motion without a neural network. They were not trained: AI agents (GPT-6.3 Astra) wrote them and improved them from one simulated experiment to the next, which is known as [heuristic learning](https://trinkle23897.github.io/learning-beyond-gradients/). Each is about 90 KB of source code that a person can read.

- **Model-based:** every 20 ms a program simulates its plan 0.32 s ahead through contact, improves the commands in one backward sweep (iLQR) and sends the first. It draws no random rollouts. Its cost weights were tuned offline in simulation.
- **Rule-based:** explicit rules place the feet, keep the balance and, on the X2, launch flips. No motion clip is stored inside. Two small tables (1.1 KB) for flips and handstands of the X2 were computed from the model of the robot.
- **Real time:** a new command takes about 1.5 ms on one core of a workstation processor and less than 7 ms at most, while 20 ms are available. The calculation is the same on every computer. No graphics processor.
- **Deployable:** a program reads only the robot's joint encoders and one IMU, respects the torque and speed limits of the motors, and estimates the delay of its commands. A ROS 2 node for the X2 is included ([`code/robot/`](code/robot/README.md)); the one for the T2 is not written yet.
- **Skills:** walking, running, jumping, dancing, crawling, rolling, getting up and cartwheels on both robots, back and front flips on the X2.
- **State of testing:** all results are from simulation, also under added delays, weaker motors, sensor errors and a slower computer. The ROS 2 node has been tested with a simulated robot on the same messages. **Nothing has run on a real robot yet.**

**Pages:** [single robot](https://fxxie2.github.io/cbwbt_blog/) and [cross-embodiment](https://fxxie2.github.io/cbwbt_blog/cross.html) · **Film:** [the program on the X2 beside the learned policy SuperMimic](site/films/side_by_side.mp4)

## Results

Finished runs on motions that the agents never saw, six random draws each. The harder test adds late commands, weaker motors, sensor errors, a leaning floor, a shove and a computer up to three times slower.

| | X2: program | X2: harder test | X2: SuperMimic | X2: SuperMimic, harder test | T2: program | T2: harder test |
|---|---|---|---|---|---|---|
| LAFAN1 (walking, running, jumping, fighting) | 242 of 282 | 222 of 282 | 273 of 282 | 274 of 282 | 268 of 282 | 247 of 282 |
| Everyday motions | 531 of 552 | 529 of 552 | 539 of 552 | 539 of 552 | 441 of 492 | 416 of 492 |
| Crawling, rolling, getting up | 282 of 288 | 279 of 288 | 278 of 288 | 282 of 288 | 271 of 288 | 265 of 288 |

## Cross-embodiment

[![Fourteen humanoids of different size do the same dance, each controlled by the same program](media/cross_dance.webp)](https://fxxie2.github.io/cbwbt_blog/cross.html)

One 94 KB program for 14 humanoids from 18 to 67 kg. **No neural network, no training, no tuning per robot.** All results are from simulation.

- **Exchange the model, keep the program.** A robot enters only through its model file and a table of its motors. The program finds legs, knees and soles by itself and measures the robot to convert its rules.
- **Four robots it had never seen.** Ten robots were used while the program was written. The Booster K1 and the Unitree G1, H1 and H1-2 were kept away until it was frozen.
- **Bring your own robot.** A MuJoCo model and a table of its motors are enough: [how to](code_cross/README.md#your-own-robot).

| Twelve test motions, five random draws each | Finished runs |
|---|---|
| All 14 robots | 833 of 840 |
| The four new robots | 237 of 240 |
| All 14 robots, with the constants of the X2 left unchanged | 834 of 840 |

**[Page with all films](https://fxxie2.github.io/cbwbt_blog/cross.html)** · **[Code, method and results for each robot](code_cross/README.md)**. This part was mainly developed by Yuyang Wang.

## Test it

You need Linux with `gcc` and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/fxxie2/cbwbt_blog.git && cd cbwbt_blog/code
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest pillow

python -m cbwbt.compare                                                    # X2: the program and a learned policy, one table
python -m cbwbt.play controllers/x2       examples/squat_and_reach.npz     # watch the program
python -m cbwbt.play policies/supermimic  examples/squat_and_reach.npz     # watch the learned policy

cd ../code_t2
python -m cbwbt.compare                                                    # T2: the program
python -m cbwbt.play controllers/t2       examples/squat_and_reach.npz
```

More in [`code/README.md`](code/README.md) for the X2 and [`code_t2/README.md`](code_t2/README.md) for the T2: results, what the simulation enforces, how to test your own motions or your own controller. For the robot: [`code/robot/README.md`](code/robot/README.md).

## More demos

| ![A robot keeps dancing while orange balls hit it from all sides](media/dodgeball.webp) | ![Sixteen simulated X2 robots dance in step](media/crew.webp) |
|---|---|
| 24 balls of 1 kg at 8 m/s, without warning. The robot finished all 16 runs like this one. | 16 separate runs of the same program, each with its own hidden friction, mass centre and encoder offsets. All of them finish. |

The dance is code too: [`choreography.py`](code/demos/choreography.py) writes it from formulas, without motion capture. Throw balls yourself with `python demos/live.py`, SPACE throws.

## Contents

| Path | Content |
|---|---|
| `code/controllers/x2/` | the program for the X2: `plan.c` plans 0.32 s ahead, `estimator.c` finds the robot's state from its sensors, `controller.py` calls both; `launch.dat` and `rise.dat` hold the joint targets of a flip's launch and of a press-up on the hands |
| `code/robot/` | the program for the real X2 (ROS 2) |
| `code/policies/supermimic/` | the learned policy SuperMimic for the X2 with its weights (35.8 MB), for comparison |
| `code/cbwbt/` | the simulation with the limits of the real X2, scoring, viewer |
| `code/demos/` | the dance, the ball game and their films (`film.py` needs Blender and ffmpeg) |
| `code_t2/` | the program for the T2 in `controllers/t2/`, with its own simulation and tests |
| `code_cross/` | the program for any humanoid in `controller/`, six robots ready to use, tools to add others |
| `site/` | the finished page with its films |
| `page.html`, `numbers/`, `build.py` | source of the page: `python3 build.py numbers/data.json numbers/codemap.json` writes `site/` (needs Node) |
| `page_cross.html`, `build_cross.py` | source of the cross-embodiment page: `python3 build_cross.py` |
| `CITATION.bib`, `CITATION.cff`, `citation.py` | the citation and the script that puts it on both pages |

## Citation

The code and both pages are one work. Please cite it as

```bibtex
@techreport{xie2027foresight,
  title       = {Foresight and Heuristics: What Model-Based Whole-Body Humanoid Tracking Was Missing},
  author      = {Xie, Fengze and Wang, Yuyang and Yang, Lizhi and Yue, Yisong},
  institution = {California Institute of Technology},
  year        = {2027},
  month       = jan,
  url         = {https://fxxie2.github.io/cbwbt_blog/report.pdf}
}
```

## Licences and sources

- Code: MIT (`LICENSE`). Robot models and surfaces: AgiBot X2 (`code/assets/LICENSE`) and Booster T2 from [booster_assets](https://github.com/BoosterRobotics/booster_assets) (BSD 3-Clause, `code_t2/assets/LICENSE`). The robots in `code_cross/robots/` have the licence of their maker in their folder. Typefaces and KaTeX: see `site/licenses/`.
- Motions in the films and tests: LAFAN1 by Ubisoft La Forge (CC BY-NC-ND 4.0) and BONES-SEED, motion data by [Bones Studio](https://bones.studio/). No motion files of either are included. The motions in `examples/` were written for this repository.
- The learned policy follows [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0). It was trained on motion data with non-commercial licences, so use its weights for research only.
