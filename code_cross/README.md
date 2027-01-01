# One program for fourteen humanoids

![Fourteen humanoids of different size do the same dance, each controlled by the same program](../media/cross_dance.webp)

One 94 KB program controls 14 humanoids from 18 to 67 kg. A robot enters only through its MuJoCo model and a table of its motors. **No neural network, no training, no tuning per robot.** On twelve test motions the program finished 833 of 840 runs, and 237 of 240 on four robots that were kept away until it was frozen. It reads only the joint encoders and one inertial sensor.

All results are from simulation. None of these robots has been tried on hardware with this program.

**[Page with all films](https://fxxie2.github.io/cbwbt_blog/cross.html)** · [Run it](#run-it) · [Your own robot](#your-own-robot) · [Method](#method) · [Results](#results) · [Limits](#limits) · [Files](#files)

This part was mainly developed by Yuyang Wang. It is built on the [program for the AgiBot X2](../code/README.md).

## Run it

You need Linux with `gcc` and [uv](https://docs.astral.sh/uv/). From the root of the repository:

```bash
cd code_cross
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest
python tools/make_example.py unitree_g1
CBWBT_ROBOT=unitree_g1 python -m cbwbt.play controller examples/unitree_g1.npz
```

The controller compiles its two C files once for each kind of robot. The example motion is two squats and a turn, written by a formula for the size of the robot.

Ready to use: `booster_t1_29dof`, `engineai_pm01`, `t2`, `unitree_g1`, `unitree_h1`, `x2_ultra`. The licence of each model is in its folder. The makers of the other eight robots do not state clearly that their files may be passed on. This makes them from a copy of [GMR](https://github.com/YanjieZe/GMR) in half a minute:

```bash
git clone --depth 1 https://github.com/YanjieZe/GMR.git ../GMR && python tools/make_all.py ../GMR/assets
```

## Your own robot

You need a MuJoCo model with a floating base and hinge joints, and a table of the motors. The files in `motors/` show the form of the table, with the source of every number.

```bash
python tools/make_robot.py my_robot path/to/my_robot.xml --motors motors/my_robot.json
python tools/make_example.py my_robot
CBWBT_ROBOT=my_robot python -m cbwbt.play controller examples/my_robot.npz
```

## Method

The control loop is that of the X2. Every 20 ms, an estimator finds the state of the robot from its sensors. A planner simulates 0.32 s ahead with the model of the robot, improves the commands in one backward sweep (iLQR) and sends the first. Five steps bring in another body, and only collecting the motor data is done by hand:

1. **Model.** `make_robot.py` brings the maker's file into one form: the same frames, one capsule around each part, and seven thin capsules along the outline of each sole.
2. **Motors.** Torque limit, top speed and rotor inertia come from the maker's data. The stiffness and damping of the joint drives follow from the rotor inertia by one rule for all robots.
3. **Roles.** `controller.py` finds legs, knees, waist, arms and soles in the tree of joints. The program contains no name of a robot, which a test checks.
4. **Units.** It measures leg length, mass and standing height, and converts rules and gains with them.
5. **Run.** The same C code is compiled for this number of joints, here 19 to 31.

**The model does most of the work.** At each planning step $k$ the program linearizes the model $f_R$ of robot $R$ around its last plan. The backward sweep turns the result into corrections and feedback gains, so every robot gets its own gains without a line of code that says so.

```math
\delta x_{k+1} = A_k\,\delta x_k + B_k\,\delta u_k, \qquad A_k = \frac{\partial f_R}{\partial x}, \quad B_k = \frac{\partial f_R}{\partial u}
```

**Rules in the units of the robot.** The thresholds of the rules were found on the X2, in metres of the X2. A hip height $z$ of another robot enters them as the height that it would be on the X2. Here $\lambda$ is the ratio of the leg lengths, 0.65 for the smallest robot and 1.29 for the largest.

```math
\tilde z = z_{X2} + \frac{z - z_R}{\lambda}, \qquad \lambda = \frac{\ell_R}{\ell_{X2}}
```

**Gains.** They are scaled by their units with $\lambda$, the ratio of the masses $\mu$ and the height $h$ of the mass centre: position weights $Q/\lambda^2$, contact stiffness $\mu c$, times $T\sqrt{h_R/h_{X2}}$. For the motions tested here this makes no measurable difference: with all constants left at the values of the X2 and only the model exchanged, 834 of 840 runs finish.

**Reference motions.** Human recordings are fitted to each robot with GMR and then corrected by the same steps for all: standing feet lie flat and stay in place, hands keep clear of the body, and no motor needs more than 90% of its speed. With better references and the same program, the vibration of the leg joints fell from 0.59 to 0.38 rad/s.

The [page](https://fxxie2.github.io/cbwbt_blog/cross.html#method) explains each step in full.

## Results

![The four robots that the program had never seen: Unitree G1, H1, Booster K1 and Unitree H1-2](../media/cross_boxing.webp)

*Boxing on the four robots that were kept away from the development.*

Twelve motions from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), drawn at random before any controller had run on them: walking forwards, backwards and sideways, turning, jogging forwards and backwards, a deep squat, a Latin dance, two hip-hop dances, boxing and vogue. Each robot follows each motion five times, with different friction, trunk mass centre, encoder offsets, sensor noise and starting state. A run lasts up to 10 s.

| Robot | Mass | Joints | Finished runs | Falls |
|---|---|---|---|---|
| **Used while the program was written** | | | **596 of 600** | |
| Booster T1 (29 DoF) | 34 kg | 27 | 60 of 60 | – |
| Booster T1 | 35 kg | 23 | 60 of 60 | – |
| Fourier N1 | 40 kg | 23 | 60 of 60 | – |
| EngineAI PM01 | 41 kg | 24 | 60 of 60 | – |
| Leju Kuavo S45 | 52 kg | 28 | 60 of 60 | – |
| Tiangong | 62 kg | 20 | 60 of 60 | – |
| HighTorque Hi | 18 kg | 25 | 59 of 60 | turning |
| AgiBot X2 Ultra | 42 kg | 31 | 59 of 60 | turning |
| Booster T2 | 42 kg | 31 | 59 of 60 | boxing |
| AgiBot X2 | 42 kg | 27 | 59 of 60 | turning |
| **Kept away until the program was frozen** | | | **237 of 240** | |
| Booster K1 | 19 kg | 22 | 60 of 60 | – |
| Unitree G1 | 34 kg | 29 | 59 of 60 | boxing |
| Unitree H1 | 52 kg | 19 | 59 of 60 | turning |
| Unitree H1-2 | 67 kg | 27 | 59 of 60 | turning |

The last column names the motions with a fall.

| For comparison | Finished runs |
|---|---|
| Constants of the X2 on every robot, only the model exchanged | 834 of 840 |
| Exact state of the simulation instead of the estimate | 834 of 840 |
| The program written only for the X2 (30 December), on the X2 | 59 of 60 |
| The program written only for the T2 (30 December), on the T2 | 60 of 60 |

All numbers for each motion are in [`numbers/cross.json`](../numbers/cross.json).

## Limits

- The program plans with the same model that is simulated, apart from the randomization. On a real robot, much depends on how good the maker's model is.
- The table is not the first contact with the four new robots. A first test with one fast running motion finished 21 of 40 runs. After it, we corrected one error in the estimator, the model conversion, the drives and the reference motions, in the same way for all robots. The planner did not change. The fast run has not been repeated.
- The HighTorque Hi has slow motors and follows some motions at a third of their speed.
- Motions on the floor and acrobatics were tested only on the X2 and the T2, with their own programs. No motion files of BONES-SEED are included.

## Files

| Path | Content |
|---|---|
| `controller/plan.c` | the planner with all rules |
| `controller/estimator.c` | the state from joint encoders and one inertial sensor |
| `controller/controller.py` | reads the model, finds legs, knees, soles and sizes, scales the gains |
| `controller/robot.h` | everything that differs between robots |
| `motors/` | the motor data of 12 robots with their sources; those of the X2 Ultra and the T2 are in their `robot.json` |
| `robots/` | the 6 models that are ready to use |
| `tools/make_robot.py` | brings a maker's model file into the form that the program expects |
| `cbwbt/` | the simulation with motor limits, delays, sensor noise and randomization |
| `tests/` | every shipped robot does the example motion; the program names no robot |

`python -m pytest tests` runs the tests.
