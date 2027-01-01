"""A humanoid described by a folder: `model.xml` (MJCF with capsules as contact shapes) and `robot.json` (motors, names, roles).

The folder is chosen by the environment variable CBWBT_ROBOT before this package is imported. Nothing here depends on which robot it is.

Compiled for plain CPU MuJoCo: 5 ms implicitfast steps, position drives tau = clip(kp (target - q) - kd dq, +-limit), foot friction 0.6
on a flat floor. Two limits of a real robot hold in every condition: the motors' torque-speed curve, see limit_speed(), and firm joint
stops. MuJoCo's usual stops give way by 0.1 rad and more under full torque; these give about 0.03 rad.

`DRIVEN` picks the joints the controller commands; the others (a head) are held at zero.
"""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROBOTS = Path(__file__).resolve().parents[1] / "robots"
ASSETS = Path(os.environ["CBWBT_ROBOT"]) if os.sep in os.environ["CBWBT_ROBOT"] else ROBOTS / os.environ["CBWBT_ROBOT"]
TABLE = json.loads((ASSETS / "robot.json").read_text())
JOINTS = [j["name"] for j in TABLE["joints"]]  # MJCF order
DRIVEN = np.array([i for i, n in enumerate(JOINTS) if n not in TABLE["passive"]])
DEFAULT_Q = np.array(TABLE["default_qpos"])
KP, KD, EFFORT, SPEED = (np.array([j[k] for j in TABLE["joints"]]) for k in ("kp", "kd", "effort", "speed"))
# Torque at standstill on the line through the motor's no-load speed. Without a maker's curve: full torque up to 90 % of the speed limit.
STALL = np.array([j.get("stall", 10 * j["effort"]) for j in TABLE["joints"]])
BRAKE_LIMITED = bool(TABLE["motor"]["brake_limited"])  # whether the curve also bounds the braking torque
DT, SUBSTEPS = 0.02, 4
STOP = dict(solreflimit="0.01 1", solimplimit=".98 .99 .001")
# The 14 tracked bodies: root, left hip, knee, ankle, right hip, knee, ankle, the other end of the waist, left shoulder, elbow, wrist, right ones.
TRACKED = tuple(TABLE["tracked"])
ANCHOR = int(TABLE["anchor"])  # slot of the torso: 0 if the floating base is the torso, 7 if it is the pelvis
TRUNK, IMUS = TRACKED[ANCHOR], tuple(TABLE["imus"])
FOOT_GEOMS = tuple(TABLE["foot_geom_prefix"])


def full(target):
    """Targets of the driven joints (MJCF order) or of all, as all with the passive ones at zero."""
    target, out = np.asarray(target, float).ravel(), np.zeros(len(JOINTS))
    out[DRIVEN] = target if len(target) == len(DRIVEN) else target[DRIVEN]
    return out


def build(visual=False):
    """The referee's robot. `visual` adds the robot's surfaces and a scene for pictures; both change nothing in the physics."""
    root = ET.parse(ASSETS / "model.xml").getroot()
    for parent in list(root.iter()):
        for el in list(parent):
            surface = el.tag == "mesh" or el.tag == "geom" and ("mesh" in el.attrib or el.get("type") == "mesh")
            if el.tag in ("keyframe", "actuator", "sensor") or surface and not visual:
                parent.remove(el)
    root.find("option").attrib.update(timestep="0.005", integrator="implicitfast", iterations="10", ls_iterations="20", **TABLE.get("option", {}))
    world = root.find("worldbody")
    world.insert(0, ET.Element("geom", name="floor", type="plane", size="0 0 0.1", friction="1 .005 .0001",
                               contype="1", conaffinity="1", condim="3"))
    if visual:
        root.find("compiler").set("meshdir", str((ASSETS / TABLE.get("meshdir", "meshes")).resolve()))
        root.find("asset").extend(ET.fromstring("""<a>
            <texture name="sky" type="skybox" builtin="gradient" rgb1=".93 .95 .97" rgb2=".72 .78 .84" width="64" height="384"/>
            <texture name="tiles" type="2d" builtin="checker" rgb1=".80 .82 .84" rgb2=".74 .76 .78" width="256" height="256"/>
            <material name="tiles" texture="tiles" texrepeat="1 1" texuniform="true"/></a>"""))
        world[0].set("material", "tiles")
        world.insert(0, ET.Element("light", directional="true", dir="-.4 .5 -1", pos="0 0 4", diffuse=".45 .45 .45", castshadow="false"))
    drives = ET.SubElement(root, "actuator")
    for el, row in zip(world.findall(".//joint"), TABLE["joints"], strict=True):
        assert el.get("name") == row["name"]
        if not TABLE.get("keep_actuatorfrcrange"):
            el.attrib.pop("actuatorfrcrange", None)  # the drives below carry the limit
        el.attrib.update(damping="0", armature=str(row["armature"]), frictionloss=str(row["frictionloss"]),
                         range="{} {}".format(*row["range"]), **STOP)
        ET.SubElement(drives, "position", name=row["name"], joint=row["name"], kp=str(row["kp"]), kv=str(row["kd"]),
                      forcerange=f"{-row['effort']} {row['effort']}")
    for geom in world.findall(".//geom[@class='collision']"):
        foot = geom.get("name").startswith(FOOT_GEOMS)
        geom.attrib.update(contype="1", conaffinity="1", condim="3" if foot else "1", priority="1" if foot else "0")
        if foot:
            geom.set("friction", "0.6")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert np.isclose(model.body_mass.sum(), TABLE["total_mass"])
    return model


def limit_speed(model, data, motor=1.):
    """Call before every mj_step. The torque a motor can add in the direction it turns is min(effort, stall (1 - |v| / speed)): full
    below the knee of the curve and none at the motor's top speed. With BRAKE_LIMITED the same bound holds for braking (Booster's
    motor model); else braking keeps the full torque. Sets the model's force range for the current joint speeds. In one 5 ms step a
    joint without load can still pass its limit."""
    v = data.qvel[6:]
    if BRAKE_LIMITED:
        bound = motor * np.clip(STALL * (1 - np.abs(v) / SPEED), 0, EFFORT)
        model.actuator_forcerange[:, 0], model.actuator_forcerange[:, 1] = -bound, bound
    else:
        ratio = STALL / EFFORT
        model.actuator_forcerange[:, 0] = -motor * EFFORT * np.clip(ratio * (1 + v / SPEED), 0, 1)
        model.actuator_forcerange[:, 1] = motor * EFFORT * np.clip(ratio * (1 - v / SPEED), 0, 1)


def height_threshold(model):
    """SuperMimic's rule: 0.25 m scaled by torso height at the initial pose over the G1's 0.804 m."""
    data = mujoco.MjData(model)
    data.qpos[:] = DEFAULT_Q
    mujoco.mj_kinematics(model, data)
    return 0.25 * float(data.body(TRUNK).xpos[2]) / 0.804
