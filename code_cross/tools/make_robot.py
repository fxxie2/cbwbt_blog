"""Turn a humanoid's MJCF into the folder that the referee and the controller read: robots/NAME/{model.xml, robot.json}.

    python tools/make_robot.py NAME SOURCE.xml [--motors robots/_motors/NAME.json] [--note "where the model is from"]

Nothing here is specific to a robot; every robot goes through the same rules.

Model. Fixed bodies are merged into the link that carries them. Every link's frame is put at the same origin but parallel to the
floating base with all joints at zero, so that x is forward, y left and z up in every link; joint angles keep their meaning.
Contact shapes: one capsule per link around what is drawn of it, along its longest direction; each foot gets seven thin
capsules along the outline of the maker's sole, as on the X2 and T2 models.
Pairs of links that already touch with all joints at zero or in the standing pose do not collide with each other.

Table. Legs, waist, arms and head are read from the tree: the feet are the two lowest ends, the hands the two ends farthest to
the sides. The 14 tracked bodies: base, per leg the second link, the knee's link and the foot, the other end of the waist, per
arm the second link, the elbow's link (the joint whose axis passes farthest from the hand) and the last. Standing pose: knees bent by 0.67 rad (the
X2's), hips and ankles so that the feet are flat under the hips, arms turned down at the shoulder's roll joint and then 0.2 rad outward.
Drives: kp = armature (2 pi 10 Hz)^2, kd = 4 armature 2 pi 10 Hz, the rule of the X2's table; but no drive is stiffer for
its torque limit than the X2's (kp <= 0.954 x limit per rad), and kd = 4 sqrt(kp armature) keeps the damping of the rule.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

HOME = Path(__file__).resolve().parents[1]
KNEE, ABDUCT, ROWS, ROW_RADIUS = .67, .2, 7, .01
G = mujoco.mjtGeom


def quat(matrix):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(matrix, float).ravel())
    return q


def fmt(x):
    return " ".join(f"{v:.6g}" for v in np.ravel(x))


def surface(m, d, g, rng, count=4000):
    """Points on a geom's surface, in the world."""
    kind, size = m.geom_type[g], m.geom_size[g]
    if kind == G.mjGEOM_MESH:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) + 1e-12
        pick = rng.choice(len(f), count, p=area / area.sum())
        u, w = rng.random((2, count))
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        p = np.concatenate((a[pick] + u[:, None] * (b - a)[pick] + w[:, None] * (c - a)[pick], v))
    else:
        n = rng.normal(size=(count, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        if kind == G.mjGEOM_SPHERE:
            p = size[0] * n
        elif kind == G.mjGEOM_CAPSULE:
            p = size[0] * n + np.c_[np.zeros((count, 2)), size[1] * np.sign(n[:, 2])]
        elif kind == G.mjGEOM_CYLINDER:
            side = rng.random(count) < size[1] / (size[1] + .5 * size[0])
            r = np.where(side, 1, np.sqrt(rng.random(count)))
            xy = n[:, :2] / np.linalg.norm(n[:, :2], axis=1, keepdims=True) * size[0] * r[:, None]
            p = np.c_[xy, np.where(side, rng.uniform(-1, 1, count), np.sign(n[:, 2])) * size[1]]
        elif kind == G.mjGEOM_BOX:
            p = rng.uniform(-1, 1, (count, 3))
            face = rng.choice(3, count, p=np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]]) / (size[1] * size[2] + size[0] * size[2] + size[0] * size[1]))
            p[np.arange(count), face] = np.sign(p[np.arange(count), face])
            p *= size
        elif kind == G.mjGEOM_ELLIPSOID:
            p = n * size
        else:
            return np.zeros((0, 3))
    return d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T


class Source:
    """The maker's model with all joints at zero, the base at the origin."""

    def __init__(self, path, drop=None):
        self.path = Path(path).resolve()
        m = self.m = mujoco.MjModel.from_xml_path(str(self.path))
        d = self.d = mujoco.MjData(m)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free) == 1 and m.body_parentid[m.jnt_bodyid[free[0]]] == 0, "one floating base under the world"
        self.root = int(m.jnt_bodyid[free[0]])
        self.hinges = [j for j in range(m.njnt) if j != free[0]]
        assert all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in self.hinges), "hinge joints only"
        if drop:  # these joints are welded at zero: a variant of the robot, for tests
            self.hinges = [j for j in self.hinges if not re.search(drop, m.joint(j).name)]
        a = m.jnt_qposadr[free[0]]
        d.qpos[:] = m.qpos0
        d.qpos[a:a + 7] = 0, 0, 0, 1, 0, 0, 0
        assert not np.delete(d.qpos, np.arange(a, a + 7)).any(), "joints at zero in the reference configuration"
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        under = lambda b: b == self.root or (b != 0 and under(m.body_parentid[b]))
        self.bodies = [b for b in range(1, m.nbody) if under(b)]
        jointed = {int(m.jnt_bodyid[j]) for j in self.hinges} | {self.root}
        self.link_of = {}
        for b in self.bodies:
            x = b
            while x not in jointed:
                x = int(m.body_parentid[x])
            self.link_of[b] = x
        self.links = [b for b in self.bodies if self.link_of[b] == b]
        self.parent = {b: self.link_of[int(m.body_parentid[b])] for b in self.links if b != self.root}
        self.name = lambda b: m.body(b).name
        self.rng = np.random.default_rng(0)

    def chain(self, link):
        out = [link]
        while out[-1] != self.root:
            out.append(self.parent[out[-1]])
        return out[::-1]  # from the base down

    def joints(self, link):
        return [j for j in self.hinges if self.m.jnt_bodyid[j] == link]

    def geoms(self, link, colliding):
        m = self.m
        hit = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
        return [g for g in range(m.ngeom) if self.link_of.get(int(m.geom_bodyid[g])) == link and m.geom_type[g] != G.mjGEOM_PLANE and hit(g) == colliding]

    def shape(self, link):
        """The geoms that say where the link's surface is: its contact shapes, else what is drawn."""
        return self.geoms(link, True) or self.geoms(link, False)

    def points(self, link):
        geoms = self.shape(link)
        if not geoms:
            return np.zeros((0, 3))
        return np.concatenate([surface(self.m, self.d, g, self.rng) for g in geoms]) - self.d.xpos[link]

    def inertia(self, link):
        m, d = self.m, self.d
        parts = [b for b in self.bodies if self.link_of[b] == link and m.body_mass[b] > 0]
        mass = sum(m.body_mass[b] for b in parts)
        assert mass > 0, f"{self.name(link)} has no mass"
        com = sum(m.body_mass[b] * d.xipos[b] for b in parts) / mass
        total = np.zeros((3, 3))
        for b in parts:
            R, r = d.ximat[b].reshape(3, 3), d.xipos[b] - com
            total += R @ np.diag(m.body_inertia[b]) @ R.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
        return mass, com - d.xpos[link], total


def tree(s):
    """Which links are legs, waist, arms and the rest, from the shape of the tree with all joints at zero."""
    d = s.d
    ends = [b for b in s.links if b not in s.parent.values()]
    feet = sorted(sorted(ends, key=lambda b: d.xpos[b, 2])[:2], key=lambda b: -d.xpos[b, 1])  # left first
    assert d.xpos[feet[0], 1] > 0 > d.xpos[feet[1], 1] and max(d.xpos[f, 2] for f in feet) < 0, "feet below the base, left at +y"
    common = lambda a, b: [x for x, y in zip(s.chain(a), s.chain(b)) if x == y][-1]
    pelvis = common(*feet)
    legs = [s.chain(f)[s.chain(f).index(pelvis) + 1:] for f in feet]
    rest = [b for b in ends if b not in feet]
    # The hands: the pair of ends on opposite sides that reaches farthest from the middle.
    reach = lambda b: max(np.linalg.norm(d.xpos[x] - d.xpos[s.root]) for x in s.chain(b)) if abs(d.xpos[b, 1]) > .05 else 0
    left = max((b for b in rest if d.xpos[b, 1] > .05), key=lambda b: (len(s.chain(b)), reach(b)), default=None)
    right = max((b for b in rest if d.xpos[b, 1] < -.05), key=lambda b: (len(s.chain(b)), reach(b)), default=None)
    assert left is not None and right is not None, "two arms"
    torso = common(left, right)
    arms = [s.chain(h)[s.chain(h).index(torso) + 1:] for h in (left, right)]
    assert s.root in (pelvis, torso), "the floating base is the pelvis or the torso"
    waist = s.chain(torso)[s.chain(torso).index(pelvis) + 1:] if s.root == pelvis else s.chain(pelvis)[s.chain(pelvis).index(torso) + 1:]
    used = set(legs[0] + legs[1] + arms[0] + arms[1] + waist) | {s.root}
    other = [b for b in s.links if b not in used]
    return dict(feet=feet, pelvis=pelvis, torso=torso, legs=legs, arms=arms, waist=waist, other=other)


def sagittal(s, links):
    """The joints of a limb that turn about the left-right axis, from the base outward, and the sign of their axis."""
    out = [(j, float(np.sign(s.d.xaxis[j, 1]))) for b in links for j in s.joints(b) if abs(s.d.xaxis[j, 1]) > .7]
    return out


def tracked(s, t):
    d = s.d
    out = [s.root]
    for leg in t["legs"]:
        pitch = sagittal(s, leg)
        assert len(pitch) >= 3, "hip, knee and ankle turn about y"
        out += [leg[min(1, len(leg) - 1)], int(s.m.jnt_bodyid[pitch[1][0]]), leg[-1]]
    out.append(t["torso"] if s.root == t["pelvis"] else t["pelvis"])
    for arm in t["arms"]:
        # The elbow: beyond the first two joints, the one whose axis passes farthest from the hand.
        inside = [b for b in s.bodies if s.link_of[b] in arm]
        hand = d.xpos[max(inside, key=lambda b: np.linalg.norm(d.xpos[b] - d.xpos[arm[0]]))]
        lever = lambda j: np.linalg.norm(np.cross(hand - d.xanchor[j], d.xaxis[j]))
        later = [j for b in arm for j in s.joints(b)][2:]
        second = arm[min(1, len(arm) - 1)]
        elbow = int(s.m.jnt_bodyid[max(later, key=lever)]) if later and max(map(lever, later)) > .05 else arm[-1]
        out += [second, elbow, arm[-1]]
    return out


def capsule(points):
    """One capsule around a cloud of surface points: its two ends and radius."""
    centre = points.mean(0)
    w, v = np.linalg.eigh(np.cov((points - centre).T))
    axis = v[:, -1]
    along = (points - centre) @ axis
    radial = np.linalg.norm(points - centre - np.outer(along, axis), axis=1)
    radius = float(np.median(radial))
    middle, half = .5 * (along.max() + along.min()), max(.5 * (along.max() - along.min()) - radius, 0)
    return centre + (middle - half) * axis, centre + (middle + half) * axis, radius


def contact_shapes(s, link):
    """(end, end, radius) of the capsule that stands for a link, around what is drawn of it; a sphere has equal ends."""
    geoms = s.geoms(link, False) or s.geoms(link, True)
    if not geoms:
        return []
    points = np.concatenate([surface(s.m, s.d, g, s.rng) for g in geoms]) - s.d.xpos[link]
    if len(points) < 10 or np.ptp(points, axis=0).max() < .03:
        return []
    return [capsule(points)]


def sole(s, foot):
    """Rows of thin capsules under a foot, along x, from the outline of its lowest centimetre."""
    p = s.points(foot)
    assert len(p), f"no shape on {s.name(foot)}"
    low = p[:, 2].min()
    flat = p[p[:, 2] < low + .012]
    y0, y1 = flat[:, 1].min(), flat[:, 1].max()
    r = min(ROW_RADIUS, .25 * (y1 - y0))
    rows = []
    ys = np.linspace(y0 + r, y1 - r, ROWS)
    # The foot rests on the convex outline of its lowest points, also where the maker
    # drew only its corners: each row spans the points beside it and that outline at its own y.
    hull = flat[ConvexHull(flat[:, :2]).vertices][:, :2]
    edges = list(zip(hull, np.roll(hull, -1, 0)))
    for y in ys:
        near = flat[np.abs(flat[:, 1] - y) <= max(ys[1] - ys[0], .004)]
        x = list(near[:, 0] if len(near) >= 10 else flat[:, 0])
        x += [p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]) for p, q in edges if (p[1] - y) * (q[1] - y) <= 0 and p[1] != q[1]]
        a, b = min(x) + r, max(x) - r
        rows.append(((min(a, b - .002), y, low + r), (b, y, low + r), r))
    return rows


def standing(s, t):
    """Joint angles of the standing pose, by joint id."""
    m, d = s.m, s.d
    q = {}
    for leg in t["legs"]:
        (hip, sh), (knee, sk), (ankle, sa) = sagittal(s, leg)[:3]
        thigh, shank = (np.linalg.norm((d.xanchor[a] - d.xanchor[b])[[0, 2]]) for a, b in ((hip, knee), (knee, ankle)))
        lean = np.arctan2(shank * np.sin(KNEE), thigh + shank * np.cos(KNEE))
        q[hip], q[knee], q[ankle] = -sh * lean, sk * KNEE, -sa * (KNEE - lean)
    work = mujoco.MjData(m)
    for arm in t["arms"]:
        roll = [j for b in arm for j in s.joints(b) if abs(d.xaxis[j, 0]) > .7]
        if not roll:
            continue
        j, best = roll[0], (np.inf, 0.)
        lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
        for angle in np.arange(np.ceil(lo / .01) * .01, hi, .01):
            work.qpos[:] = d.qpos
            work.qpos[m.jnt_qposadr[j]] = angle
            mujoco.mj_kinematics(m, work)
            # The hand as low as it gets, and no farther in than the shoulder.
            hand, shoulder = work.xpos[arm[-1]], work.xpos[arm[0]]
            cost = hand[2] + 10 * max(0, abs(shoulder[1]) - abs(hand[1]))
            best = min(best, (cost, abs(angle), angle))
        # Then 0.2 rad away from the body, as the X2 stands, if the joint allows it.
        out = []
        for step in (-ABDUCT, ABDUCT):
            work.qpos[:] = d.qpos
            work.qpos[m.jnt_qposadr[j]] = best[-1] + step
            mujoco.mj_kinematics(m, work)
            out.append((-abs(work.xpos[arm[-1], 1]), best[-1] + step))
        q[j] = float(np.clip(min(out)[1], lo, hi))
    for j, angle in q.items():
        if m.jnt_limited[j]:
            assert m.jnt_range[j, 0] <= angle <= m.jnt_range[j, 1], f"standing pose outside the range of {m.joint(j).name}"
    return q


def mesh_files(s):
    """Path of every mesh file, tried in the folders that the model's files name."""
    m = s.m
    folders = {s.path.parent}
    texts = [s.path.read_text(errors="ignore")]
    for inc in re.findall(r'<include\s+file="([^"]+)"', texts[0]):
        if (s.path.parent / inc).exists():
            texts.append((s.path.parent / inc).read_text(errors="ignore"))
            folders.add((s.path.parent / inc).parent)
    for text in texts:
        for folder in re.findall(r'meshdir="([^"]+)"', text):
            folders |= {f / folder for f in list(folders)}
    out = {}
    for i in range(m.nmesh):
        raw = m.paths[m.mesh_pathadr[i]:].split(b"\0")[0].decode() if m.mesh_pathadr[i] >= 0 else ""
        hit = next((f / raw for f in sorted(folders) if raw and (f / raw).is_file()), None)
        if hit is not None:
            out[i] = hit.resolve()
    return out


def build(name, source, motors=None, note="", drop=None):
    s = Source(source, drop)
    m, d = s.m, s.d
    t = tree(s)
    track = tracked(s, t)
    feet = t["feet"]
    meshes = mesh_files(s)
    side = {feet[0]: "left", feet[1]: "right"}
    children = {b: [c for c in s.links if s.parent.get(c) == b] for b in s.links}
    lines, used_meshes = [], {}

    def emit(link, depth):
        pad = "  " * (depth + 2)
        pos = d.xpos[link] - (d.xpos[s.parent[link]] if link != s.root else d.xpos[link])
        lines.append(f'{pad}<body name="{s.name(link)}" pos="{fmt(pos)}">')
        mass, com, inertia = s.inertia(link)
        full = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]
        lines.append(f'{pad}  <inertial pos="{fmt(com)}" mass="{mass:.9g}" fullinertia="{" ".join(f"{v:.9g}" for v in full)}"/>')
        if link == s.root:
            lines.append(f'{pad}  <freejoint name="floating_base"/>')
            lines.append(f'{pad}  <site name="imu" pos="0 0 0" size="0.01"/>')
        for j in s.joints(link):
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
            lines.append(f'{pad}  <joint name="{m.joint(j).name}" pos="{fmt(d.xanchor[j] - d.xpos[link])}" axis="{fmt(d.xaxis[j])}" range="{lo:.6g} {hi:.6g}"/>')
        for g in s.geoms(link, False) or s.geoms(link, True):
            i = int(m.geom_dataid[g])
            if m.geom_type[g] != G.mjGEOM_MESH or i not in meshes:
                continue
            # The compiler moved the mesh into its own frame; put the file's frame back.
            turn = d.geom_xmat[g].reshape(3, 3)
            spin = np.zeros(9)
            mujoco.mju_quat2Mat(spin, m.mesh_quat[i])
            file_turn = turn @ spin.reshape(3, 3).T
            file_pos = d.geom_xpos[g] - file_turn @ m.mesh_pos[i] - d.xpos[link]
            used_meshes[i] = f"mesh{i}"
            lines.append(f'{pad}  <geom class="visual" mesh="mesh{i}" pos="{fmt(file_pos)}" quat="{fmt(quat(file_turn))}" rgba="{fmt(m.geom_rgba[g])}"/>')
        if link in feet:
            for k, (a, b, r) in enumerate(sole(s, link)):
                lines.append(f'{pad}  <geom name="sole_{side[link]}{k + 1}" class="collision" type="capsule" size="{r:.4g}" fromto="{fmt(a)} {fmt(b)}"/>')
        else:
            for k, (a, b, r) in enumerate(contact_shapes(s, link)):
                shape = f'type="sphere" size="{r:.4g}" pos="{fmt(a)}"' if np.allclose(a, b, atol=1e-4) else f'type="capsule" size="{r:.4g}" fromto="{fmt(a)} {fmt(b)}"'
                lines.append(f'{pad}  <geom name="col_{s.name(link)}_{k}" class="collision" {shape}/>')
        for c in children[link]:
            emit(c, depth + 1)
        lines.append(f"{pad}</body>")

    emit(s.root, 0)
    assets = "\n".join(f'    <mesh name="{n}" file="{meshes[i]}" scale="{fmt(m.mesh_scale[i])}"/>' for i, n in sorted(used_meshes.items()))
    head = f"""<mujoco model="{name}">
  <compiler angle="radian" autolimits="true" meshdir="."/>
  <option timestep="0.005"/>
  <default>
    <default class="visual">
      <geom group="2" type="mesh" density="0" contype="0" conaffinity="0"/>
    </default>
    <default class="collision">
      <geom group="3" rgba=".2 .6 .2 .3" contype="1" conaffinity="1"/>
    </default>
  </default>
  <asset>
{assets}
  </asset>
  <worldbody>
"""

    def text(excludes):
        pairs = "\n".join(f'    <exclude body1="{a}" body2="{b}"/>' for a, b in excludes)
        return head + "\n".join(lines) + "\n  </worldbody>\n  <contact>\n" + pairs + "\n  </contact>\n</mujoco>\n"

    # The table.
    order = [m.joint(j).name for j in s.hinges]
    pose = standing(s, t)
    q0 = np.zeros(7 + len(s.hinges))
    q0[3] = 1
    for j, angle in pose.items():
        q0[7 + s.hinges.index(j)] = angle
    given = {j["name"]: j for j in json.loads(Path(motors).read_text())["joints"]} if motors else {}
    table_joints, assumed = [], []
    for j in s.hinges:
        n = m.joint(j).name
        dof = m.jnt_dofadr[j]
        drive = next((a for a in range(m.nu) if m.actuator_trnid[a, 0] == j), None)
        limits = [abs(m.jnt_actfrcrange[j]).max()] if m.jnt_actfrclimited[j] else []
        if drive is not None:
            limits += [abs(m.actuator_forcerange[drive]).max()] if m.actuator_forcelimited[drive] else []
            limits += [abs(m.actuator_ctrlrange[drive]).max()] if m.actuator_ctrllimited[drive] and m.actuator_biastype[drive] == 0 else []
        row = given.get(n, {})
        effort = row.get("effort") or (min(limits) if limits else None)
        armature = row.get("armature") or (float(m.dof_armature[dof]) or None)
        speed = row.get("speed")
        table_joints.append(dict(name=n, effort=effort, speed=speed, armature=armature, stall=row.get("stall"),
                                 frictionloss=float(row.get("frictionloss", m.dof_frictionloss[dof]) or 0),
                                 range=[float(x) for x in (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi))]))
    fill(table_joints, assumed)
    limb = set(t["legs"][0] + t["legs"][1] + t["arms"][0] + t["arms"][1] + t["waist"])
    passive = [m.joint(j).name for j in s.hinges if int(m.jnt_bodyid[j]) not in limb]
    table = dict(name=name, source=note or str(source), total_mass=float(sum(s.inertia(b)[0] for b in s.links)), default_qpos=q0.tolist(), joints=table_joints,
                 passive=passive, motor=dict(brake_limited=any(j.get("stall") for j in table_joints)), option={},
                 tracked=[s.name(b) for b in track], anchor=0 if s.root == t["torso"] else 7, imus=["imu"],
                 foot_geom_prefix=["sole_left", "sole_right"], meshdir=".", assumed=assumed,
                 roles=dict(legs=[[s.name(b) for b in leg] for leg in t["legs"]], waist=[s.name(b) for b in t["waist"]],
                            arms=[[s.name(b) for b in arm] for arm in t["arms"]], other=[s.name(b) for b in t["other"]]))
    for j in table_joints:
        if not j["stall"]:
            j.pop("stall")

    # Links that touch each other without any load do not collide: with all joints at zero, and standing.
    def touching(xml):
        model = mujoco.MjModel.from_xml_string(xml)
        for el in ("contype", "conaffinity"):
            getattr(model, "geom_" + el)[:] = [1 if model.geom_group[g] == 3 else 0 for g in range(model.ngeom)]
        data, found = mujoco.MjData(model), set()
        for q in (np.r_[0, 0, 0, 1, 0, 0, 0, np.zeros(len(order))], q0):
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            for c in data.contact[:data.ncon]:
                if c.dist < 0:
                    found.add(tuple(sorted((model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name))))
        return found

    excludes = sorted(touching(text([])))
    xml = text(excludes)
    assert not touching(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    assert np.isclose(model.body_mass.sum(), sum(m.body_mass[b] for b in s.bodies)) and model.nv == 6 + len(order)
    # Root height with the soles on the floor.
    data = mujoco.MjData(model)
    data.qpos[:] = q0
    mujoco.mj_kinematics(model, data)
    lowest = min(data.geom_xpos[g, 2] - model.geom_size[g, 0] for g in range(model.ngeom) if model.geom(g).name.startswith("sole_"))
    table["default_qpos"][2] = float(-lowest)
    table["excluded_pairs"] = excludes
    out = HOME / "robots" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.xml").write_text(xml)
    (out / "robot.json").write_text(json.dumps(table, indent=1))
    return table


# Motors without data. Fixed before any robot was run, the same for all:
# an unknown top speed is the median of the robot's known ones, else 12 rad/s;
# an unknown rotor inertia follows the torque limit as on the X2, 0.029 kg m^2 at 120 N m.
def fill(joints, assumed):
    known = [j["speed"] for j in joints if j["speed"]]
    for j in joints:
        assert j["effort"], f"no torque limit for {j['name']}"
        if not j["speed"]:
            j["speed"] = float(np.median(known)) if known else 12.
            assumed.append(f"{j['name']}: speed")
        if not j["armature"]:
            j["armature"] = .029 * j["effort"] / 120
            assumed.append(f"{j['name']}: armature")
        # On the X2 the rotor inertia is 0.029 kg m^2 at 120 N m, so the rule gives a drive that reaches its torque limit
        # about one radian from its target. A geared-down motor with a heavier rotor would get a drive that saturates
        # within a few hundredths of a radian: its ankle cannot give way to the floor and the foot rattles.
        # Such a drive is given the X2's stiffness for its torque limit; the damping stays at twice critical on the rotor.
        w = 2 * np.pi * 10
        j["kp"] = min(j["armature"], .029 * j["effort"] / 120) * w * w
        j["kd"] = 4 * float(np.sqrt(j["kp"] * j["armature"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("source")
    p.add_argument("--motors")
    p.add_argument("--note", default="")
    p.add_argument("--drop", help="regular expression: joints welded at zero, for a test variant")
    a = p.parse_args()
    table = build(a.name, a.source, a.motors, a.note, a.drop)
    print(a.name, "mass %.2f" % table["total_mass"], "joints", len(table["joints"]), "passive", table["passive"], "anchor", table["anchor"])
    print(" tracked:", table["tracked"])
    print(" waist:", table["roles"]["waist"], "| other:", table["roles"]["other"], "| excluded pairs:", len(table["excluded_pairs"]), "| assumed:", len(table["assumed"]))
    print(" standing:", {n["name"]: round(q, 3) for n, q in zip(table["joints"], table["default_qpos"][7:]) if q}, "base z %.3f" % table["default_qpos"][2])
