"""The X2 with capsules as contact shapes, as SuperMimic was trained on it, compiled for plain CPU MuJoCo.

Same joints, drives, torque caps, contacts and solver settings: 5 ms implicitfast steps, position drives
tau = clip(kp (target - q) - kd dq, +-effort), foot friction 0.6 on a flat floor. Two limits of the real robot are added:
the motors' speed (`speed` in x2.json, rad/s, from the maker's X2 description v1.3.0), see limit_speed(), and firm joint stops. MuJoCo's usual stops give
way by 0.1 rad and more under full torque; these give 0.03 rad.
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
TABLE = json.loads((ASSETS / "x2.json").read_text())
JOINTS = [j["name"] for j in TABLE["joints"]]  # 31 in MJCF order; the last two are the head, held at zero
DEFAULT_Q = np.array(TABLE["default_qpos"])
KP, KD, EFFORT, SPEED = (np.array([j[k] for j in TABLE["joints"]]) for k in ("kp", "kd", "effort", "speed"))
DT, SUBSTEPS = 0.02, 4
STOP = dict(solreflimit="0.01 1", solimplimit=".98 .99 .001")
# The 14 tracked bodies. Slot 0 is the root, slot 7 the termination anchor.
TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
           "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
           "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link")


def build(visual=False):
    """The referee's robot. `visual` adds the robot's surfaces and a scene for pictures; both change nothing in the physics."""
    root = ET.parse(ASSETS / "x2.xml").getroot()
    for parent in list(root.iter()):
        for el in list(parent):
            surface = el.tag == "mesh" or el.tag == "geom" and ("mesh" in el.attrib or el.get("type") == "mesh")
            if el.tag in ("keyframe", "actuator", "sensor") or surface and not visual:
                parent.remove(el)
    root.find("option").attrib.update(timestep="0.005", integrator="implicitfast", iterations="10", ls_iterations="20")
    world = root.find("worldbody")
    world.insert(0, ET.Element("geom", name="floor", type="plane", size="0 0 0.1", friction="1 .005 .0001",
                               contype="1", conaffinity="1", condim="3"))
    if visual:
        root.find("compiler").set("meshdir", str(ASSETS / "meshes"))
        root.find("asset").extend(ET.fromstring("""<a>
            <texture name="sky" type="skybox" builtin="gradient" rgb1=".93 .95 .97" rgb2=".72 .78 .84" width="64" height="384"/>
            <texture name="tiles" type="2d" builtin="checker" rgb1=".80 .82 .84" rgb2=".74 .76 .78" width="256" height="256"/>
            <material name="tiles" texture="tiles" texrepeat="1 1" texuniform="true"/></a>"""))
        world[0].set("material", "tiles")
        world.insert(0, ET.Element("light", directional="true", dir="-.4 .5 -1", pos="0 0 4", diffuse=".45 .45 .45", castshadow="false"))
    drives = ET.SubElement(root, "actuator")
    for el, row in zip(world.findall(".//joint"), TABLE["joints"], strict=True):
        assert el.get("name") == row["name"]
        el.attrib.update(damping="0", armature=str(row["armature"]), frictionloss=str(row["frictionloss"]),
                         range="{} {}".format(*row["range"]), **STOP)
        ET.SubElement(drives, "position", name=row["name"], joint=row["name"], kp=str(row["kp"]), kv=str(row["kd"]),
                      forcerange=f"{-row['effort']} {row['effort']}")
    for geom in world.findall(".//geom[@class='collision']"):
        foot = geom.get("name").startswith(("left_foot", "right_foot"))
        geom.attrib.update(contype="1", conaffinity="1", condim="3" if foot else "1", priority="1" if foot else "0")
        if foot:
            geom.set("friction", "0.6")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert np.isclose(model.body_mass.sum(), TABLE["total_mass"])
    return model


def limit_speed(model, data, motor=1.):
    """Call before every mj_step. A motor gives its full torque up to 90 % of its speed limit, then linearly less, and none at the limit, in the
    direction it turns. Braking keeps the full torque. Sets the model's force range for the current joint speeds. In one 5 ms step a joint without
    load can still pass its limit (a free knee by 25 %); under load it cannot."""
    v = data.qvel[6:]
    model.actuator_forcerange[:, 0] = -motor * EFFORT * np.clip(10 * (1 + v / SPEED), 0, 1)
    model.actuator_forcerange[:, 1] = motor * EFFORT * np.clip(10 * (1 - v / SPEED), 0, 1)


def height_threshold(model):
    """SuperMimic's rule: 0.25 m scaled by torso height at the initial pose over the G1's 0.804 m."""
    data = mujoco.MjData(model)
    data.qpos[:] = DEFAULT_Q
    mujoco.mj_kinematics(model, data)
    return 0.25 * float(data.body("torso_link").xpos[2]) / 0.804
