"""Runs the controller on an AgiBot X2 Ultra through ROS 2.

    python -m robot.x2_node examples/squat_and_reach.npz           # listens and computes, sends nothing
    python -m robot.x2_node examples/squat_and_reach.npz --send    # moves the robot

Services: /cbwbt/start begins the motion once the robot stands in its first pose, /cbwbt/stop switches to damping. Read robot/README.md first.
"""

import argparse
import json
import signal
import threading
import time

import numpy as np
import rclpy
from aimdk_msgs.msg import JointCommand, JointCommandArray, JointStateArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu
from std_srvs.srv import Trigger

from cbwbt import evaluate, motion, plant
from robot.host import TICK, Host

GROUPS = {"leg": range(0, 12), "waist": range(12, 15), "arm": range(15, 29), "head": range(29, 31)}  # joints in the order of assets/x2.json
PELVIS_IMU = "/aima/hal/imu/torso/state"  # the X2 calls the IMU in its pelvis "torso", and the one in its torso "chest"


class X2(Node):
    def __init__(self, host, send):
        super().__init__("cbwbt")
        self.host, self.send = host, send
        self.index = {name: i for i, name in enumerate(plant.JOINTS)}
        self.out = {}
        for group in GROUPS:
            self.create_subscription(JointStateArray, f"/aima/hal/joint/{group}/state", self.on_joints, qos_profile_sensor_data)
            if send:
                self.out[group] = self.create_publisher(JointCommandArray, f"/aima/hal/joint/{group}/command", 10)
        self.create_subscription(Imu, PELVIS_IMU, self.on_imu, qos_profile_sensor_data)
        self.create_service(Trigger, "/cbwbt/start", self.on_start)
        self.create_service(Trigger, "/cbwbt/stop", self.on_stop)
        self.asked = threading.Event()

    def on_joints(self, m):
        if m.state.value:
            self.host.stop(f"the robot reports error {m.state.value}")
        self.host.joints(time.monotonic(), [self.index[j.name] for j in m.joints], [j.position for j in m.joints], [j.velocity for j in m.joints])

    def on_imu(self, m):
        q, w, a = m.orientation, m.angular_velocity, m.linear_acceleration
        self.host.imu(time.monotonic(), (q.w, q.x, q.y, q.z), (w.x, w.y, w.z), (a.x, a.y, a.z))

    def on_start(self, request, response):
        self.asked.set()
        response.success, response.message = self.host.phase == "hold", f"phase {self.host.phase}"
        return response

    def on_stop(self, request, response):
        self.host.stop()
        response.success = True
        return response

    def publish(self, target, kp, kd):
        for group, joints in GROUPS.items():
            m = JointCommandArray()
            m.header.stamp = self.get_clock().now().to_msg()
            m.joints = [JointCommand(name=plant.JOINTS[i], position=float(target[i]), velocity=0., effort=0., stiffness=float(kp[i]), damping=float(kd[i])) for i in joints]
            self.out[group].publish(m)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("motion")
    p.add_argument("--controller", default="controllers/x2")
    p.add_argument("--send", action="store_true", help="publish joint commands; without it nothing moves")
    a = p.parse_args()
    host = Host(evaluate.load_controller(a.controller)(plant.build()), motion.load(a.motion), json.loads((plant.ASSETS / "x2.json").read_text())["joints"])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # otherwise ROS closes the topics on Ctrl-C, before the damping command is out
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, signal.default_int_handler)
    node = X2(host, a.send)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    listener = threading.Thread(target=executor.spin, daemon=True)
    listener.start()
    phase, spent, due = "", [], time.monotonic()
    try:
        while rclpy.ok():
            if node.asked.is_set():
                node.asked.clear()
                if problem := host.start():
                    node.get_logger().error(f"did not start: {problem}")
            now = time.monotonic()
            command = host.tick(now)
            if command and node.send:
                node.publish(*command)
            if host.phase == "track" and command:
                spent.append(1e3 * (time.monotonic() - now))
            if host.phase != phase:
                phase = host.phase
                node.get_logger().info(phase + (f": {host.reason}" if host.reason else ""))
                if phase == "stopped" and spent:
                    node.get_logger().info(f"{len(spent)} decisions, typical {np.median(spent):.1f} ms, slowest {max(spent):.1f} ms, {TICK * 4e3:.0f} ms available")
            due = max(due + TICK, time.monotonic() - 4 * TICK)  # after a late decision the missed ticks follow at once
            time.sleep(max(0., due - time.monotonic()))
    except KeyboardInterrupt:
        host.stop()
        for _ in range(20):  # 0.1 s, so that the message is delivered
            if node.send and (command := host.tick(time.monotonic())):
                node.publish(*command)
            time.sleep(TICK)
    executor.shutdown()
    listener.join(1.)
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
