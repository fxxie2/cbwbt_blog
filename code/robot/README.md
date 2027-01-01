# On the robot

**This program has not run on a real X2 yet.** The node has been tested with a simulated robot that sends and receives the same ROS 2 messages, in real time: 500 decisions, typically 2.0 ms, 5.2 ms at most. The first runs belong on a crane, with a hand on the emergency stop.

The controller needs what the X2 publishes: 31 joint angles and rates, and orientation, angular rate and acceleration of the pelvis IMU. It has no other input, and no camera or motion capture is involved.

| File | Content |
|---|---|
| `host.py` | collects the messages, moves the robot to the first pose, calls the controller every 20 ms, stops it when something is wrong; no ROS |
| `x2_node.py` | the ROS 2 node around it, for the topics of the AgiBot SDK (`aimdk_msgs`) |

## Before the first run

1. Install on the robot's computer, into the Python of ROS 2, with the SDK workspace sourced:

   ```bash
   pip install mujoco==3.11.0 "numpy<2" scipy
   ```

2. Test there: `python -m pytest tests`. This drives the program with simulated messages.
3. Listen only. This computes everything and sends nothing:

   ```bash
   cd code && python -m robot.x2_node examples/squat_and_reach.npz
   ros2 service call /cbwbt/start std_srvs/srv/Trigger     # in a second terminal, robot standing upright
   ```

   At the end it prints the time per decision. **The slowest must stay well below 20 ms.** On a workstation core a decision takes about 1.5 ms and the slowest took less than 7 ms, and the computer of the robot may be slower. The program does the same calculation everywhere, so a slower computer delays each command but does not change it; the program estimates this delay. In simulation it still works on a computer three times slower than ours, with more falls in fast motions. After 14 ms without a result the robot keeps its last command, which should not happen in normal use. Reserve a core for it: `taskset -c 3 python -m robot.x2_node ...`

## Moving the robot

**Never run the controller while the feet are off the floor.** It assumes that the feet carry the robot, and in simulation a robot hanging in the air moved its joints far and fast. Stop it before you lift the robot.

1. Hang the robot on a crane, upright, and switch off its own motion control, so that nothing else commands the joints.
2. Start with `--send`. The joints move to the first pose of the motion within 3 s and hold it.
3. Lower the robot until its feet carry about half of its weight and call `/cbwbt/start`. Holding joint angles is not balancing: with loose straps the robot tips over before the start.
4. Loosen the straps while the controller runs and the robot stands. Tighten them again before the motion ends.
5. `/cbwbt/stop` or Ctrl-C switches to damping at any time. The robot then sinks down, so keep it on the crane.

The program goes to damping by itself when the motion is over, when a sensor is silent for 50 ms, when a joint group reports an error, or when the pelvis leans 0.5 rad away from the reference. It does not start if the accelerometer or the posture do not match the first pose.

The motor gains and torque limits it sends are those of the simulation, in `assets/x2.json`.
