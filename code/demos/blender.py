"""Draws the pictures of a film in a white studio, path-traced. Called by film.py:   blender -b -P demos/blender.py -- SCENE.npz OUT FIRST STEP

SCENE.npz: bodies [B] names, pos [T, R, B, 3] and quat [T, R, B, 4] of every robot's links, balls [T, K, 4] (centre, radius), eye and look [T, 3], lens, size,
samples. Environment X2_GLB: a finer model of the X2 with one material per part. Without it, the surfaces in assets/meshes are used."""

import json
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

ASSETS = Path(__file__).resolve().parents[1] / "assets"
scene_file, out, first, step = sys.argv[sys.argv.index("--") + 1:]
S = dict(np.load(scene_file))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="cycles")
sc = bpy.context.scene


def linear(h):
    v = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in v]


# colour, roughness, metal, coat
FINISH = dict(x2_shell=("ECEEEF", .6, 0, .05), x2_dark=("202124", .5, 0, 0), x2_head=("26282C", .4, 0, .15), x2_glass=("08090A", .06, 0, 1), x2_visor=("1A1B1D", .4, 0, .2),
              x2_lens=("0D0D0F", .12, 0, .8), x2_metal=("8F9499", .5, .3, 0), x2_foot=("E9B920", .55, 0, 0), x2_sole=("1E1F21", .8, 0, 0), ball=("F0501E", .5, 0, .1))
made = {}


def material(name):
    if name not in made:
        colour, rough, metal, coat = FINISH[name]
        made[name] = m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        for key, value in {"Base Color": (*linear(colour), 1), "Roughness": rough, "Metallic": metal, "Coat Weight": coat}.items():
            b.inputs[key].default_value = value
    return made[name]


def surface(name, points, faces, kinds, names, normals=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(points))
    me.vertices.foreach_set("co", points.astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    me.polygons.foreach_set("material_index", kinds.astype(np.int32))
    for n in names:
        me.materials.append(material(n))
    me.update()
    me.validate()
    if normals is None:
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(30))
    else:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.normals_split_custom_set_from_vertices(normals / np.maximum(1e-9, np.linalg.norm(normals, axis=1, keepdims=True)))
    return me


def from_glb(path):
    """Links of a glTF file whose nodes carry the name of their body."""
    raw = Path(path).read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    j, blob = json.loads(raw[20:20 + n]), raw[28 + n:]

    def read(i):
        a = j["accessors"][i]
        v, t = j["bufferViews"][a["bufferView"]], {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        return np.frombuffer(blob, t, a["count"] * width, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, width)

    for node in j["nodes"]:
        if "mesh" not in node:
            continue
        parts, at = [], 0
        names = []
        for k, p in enumerate(j["meshes"][node["mesh"]]["primitives"]):
            points = read(p["attributes"]["POSITION"])
            faces = read(p["indices"]).reshape(-1, 3).astype(np.int64)
            parts.append((points, read(p["attributes"]["NORMAL"]), faces + at, np.full(len(faces), k)))
            names.append(j["materials"][p["material"]]["name"])
            at += len(points)
        points, normals, faces, kinds = (np.concatenate(x) for x in zip(*parts))
        yield node.get("extras", {}).get("body", node["name"]), surface(node["name"], points, faces, kinds, names, normals)


def from_assets():
    """Links from the robot's MJCF file and its STL surfaces, one material each."""
    root = ET.parse(ASSETS / "x2.xml").getroot()
    files = {m.get("name", Path(m.get("file")).stem): m.get("file") for m in root.iter("mesh")}
    for body in root.iter("body"):
        for g in body.findall("geom"):
            if g.get("mesh") not in files:
                continue
            raw = (ASSETS / "meshes" / Path(files[g.get("mesh")]).name).read_bytes()
            tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), struct.unpack("<I", raw[80:84])[0], 84)["v"]
            points, faces = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
            name = body.get("name")
            kind = "x2_foot" if "ankle_roll" in name else "x2_dark" if any(k in name for k in ("pelvis", "waist", "head", "hip_pitch", "ankle", "shoulder_pitch")) else "x2_shell"
            yield name, surface(name, points, faces.reshape(-1, 3), np.zeros(len(tri)), [kind])


links = list(from_glb(os.environ["X2_GLB"]) if "X2_GLB" in os.environ else from_assets())
bodies = [str(b) for b in S["bodies"]]


def add(me):
    o = bpy.data.objects.new(me.name, me)
    sc.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"
    return o


robots = [[(bodies.index(b), add(me)) for b, me in links if b in bodies] for _ in range(S["pos"].shape[1])]
balls = []
if S["balls"].shape[1]:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=1)
    ball = bpy.context.object.data
    bpy.data.objects.remove(bpy.context.object)
    ball.shade_smooth()
    ball.materials.append(material("ball"))
    balls = [add(ball) for _ in range(S["balls"].shape[1])]

bpy.ops.mesh.primitive_plane_add(size=300)
bpy.context.object.is_shadow_catcher = True
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
sc.collection.objects.link(camera)
sc.camera, camera.data.lens, camera.data.clip_end = camera, float(S["lens"]), 500
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sc.collection.objects.link(sun)
sun.data.energy, sun.data.angle = 2.3, math.radians(12)
sc.world = bpy.data.worlds.new("world")
sc.world.use_nodes = True
sky = sc.world.node_tree.nodes["Background"].inputs
sky[0].default_value, sky[1].default_value = (.95, .97, 1, 1), .62

sc.render.engine = "CYCLES"
c, prefs = sc.cycles, bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = os.environ.get("CYCLES", "OPTIX")
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == prefs.compute_device_type
c.device, c.samples, c.use_denoising, c.max_bounces = "GPU", int(S["samples"]), True, 4
c.denoiser = "OPTIX" if prefs.compute_device_type == "OPTIX" else "OPENIMAGEDENOISE"
r = sc.render
r.film_transparent, r.use_persistent_data = True, True
r.resolution_x, r.resolution_y = (int(x) for x in S["size"])
r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.compression = "PNG", "RGBA", 15
sc.view_settings.view_transform, sc.view_settings.exposure = "Khronos PBR Neutral", -.12

for t in range(int(first), len(S["pos"]), int(step)):
    for n, robot in enumerate(robots):
        for i, o in robot:
            o.location, o.rotation_quaternion = S["pos"][t, n, i], Quaternion(S["quat"][t, n, i])
    for o, (x, y, z, size) in zip(balls, S["balls"][t]):
        o.location, o.scale, o.hide_render = (x, y, z), (size,) * 3, bool(size == 0)
    look, eye = Vector(S["look"][t]), Vector(S["eye"][t])
    camera.location, camera.rotation_euler = eye, (look - eye).to_track_quat("-Z", "Y").to_euler()
    side = (look - eye).cross(Vector((0, 0, 1))).normalized()  # the light stays to the left of the camera, so shadows fall away to the right
    forward = Vector((0, 0, 1)).cross(side)
    sun.rotation_euler = (side * .95 + forward * .55 - Vector((0, 0, 1))).to_track_quat("-Z", "Y").to_euler()
    r.filepath = f"{out}/{t:05d}.png"
    bpy.ops.render.render(write_still=True)
