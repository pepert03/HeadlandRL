"""Plain renders (no textures) for the paper figures. Run with Blender 3.6, not with python:

  blender -b -P scripts/paper_figures_render.py -- runs/paper_figures/render/escena_a.json output.png [samples]
"""
import json
import math
import sys

import bmesh
import bpy
from mathutils import Vector

in_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
rest = sys.argv[sys.argv.index("--") + 3:]
E = json.load(open(in_path, encoding="utf-8"))
SAMPLES = int(rest[0]) if rest else 96

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def srgb_to_linear(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return (*[x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c], 1)


_M = {}


def matte_material(h, roughness=.75, emissive=False):
    if (h, emissive, roughness) in _M:
        return _M[h, emissive, roughness]
    m = bpy.data.materials.new(h)
    m.use_nodes = True
    n = m.node_tree.nodes
    if emissive:
        n.clear()
        e, o = n.new("ShaderNodeEmission"), n.new("ShaderNodeOutputMaterial")
        e.inputs[0].default_value = srgb_to_linear(h)
        m.node_tree.links.new(e.outputs[0], o.inputs[0])
    else:
        b = n["Principled BSDF"]
        b.inputs["Base Color"].default_value = srgb_to_linear(h)
        b.inputs["Roughness"].default_value = roughness
        b.inputs["Specular"].default_value = .25
    _M[h, emissive, roughness] = m
    return m


def mesh(name, verts, face_list, mat, bevel=0., seg=5, parent=None, subsurf_levels=0):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], face_list)
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.use_auto_smooth, me.auto_smooth_angle = True, math.radians(40)
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    me.materials.append(mat)
    if bevel:
        b = o.modifiers.new("b", "BEVEL"); b.width, b.segments, b.limit_method = bevel, seg, "ANGLE"
        b.harden_normals = True
    if subsurf_levels:
        s = o.modifiers.new("s", "SUBSURF"); s.levels = s.render_levels = subsurf_levels
    o.parent = parent
    return o


def box(name, x0, x1, y0, y1, z0, z1, mat, bevel=.05, parent=None, seg=5):
    v = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return mesh(name, v, [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat,
                 bevel, seg, parent)


def extruded_profile(name, pts, y0, y1, mat, bevel, parent, taper=1.0, zref=.75):
    """Side profile (x, z) extruded across the width; above zref it narrows towards the roof."""
    n, zm = len(pts), max(z for _, z in pts)
    f = lambda z: 1 - (1 - taper) * max(0, z - zref) / max(zm - zref, 1e-6)  # noqa: E731
    v = [(x, y * f(z), z) for y in (y0, y1) for x, z in pts]
    return mesh(name, v, [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)],
                 mat, bevel, 6, parent)


def wheel(x, y, r, w, turn, parent):
    e = bpy.data.objects.new("eje", None); sc.collection.objects.link(e)
    e.parent, e.location, e.rotation_euler = parent, (x, y, r), (0, 0, turn)
    for rad, wid, mat in ((r, w, matte_material("#34383C", .85)), (r * .58, w * 1.06, matte_material("#B9BFC4", .5))):
        bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=rad, depth=wid)
        o = bpy.context.object
        o.rotation_euler = (math.pi / 2, 0, 0); o.parent = e
        o.data.materials.append(mat)
        b = o.modifiers.new("b", "BEVEL"); b.width, b.segments, b.limit_method = .035, 4, "ANGLE"
        bpy.ops.object.shade_smooth(); o.data.use_auto_smooth = True


def vehicle(pose, delta, L, W, fo, ro, color="#E3E6E8"):
    """Narrow two-seater with the wheels outside the body; the plan dimensions are those of the simulator."""
    P = bpy.data.objects.new("vehicle", None); sc.collection.objects.link(P)
    P.location, P.rotation_euler = (pose[0], pose[1], 0), (0, 0, pose[2])
    body, glass, dark = matte_material(color, .45), matte_material("#2B3238", .25), matte_material("#4A5157", .7)
    r, w, yv = .29, .17, W / 2 - .085
    a, b = -ro, L + fo
    box("bajos", a + .12, b - .12, -W * .30, W * .30, .16, .34, dark, .05, P)
    s = L / 1.69
    extruded_profile("carroceria", [(a, .36), (a + .02, .80), (a + .16, .98), (.95 * s, .96), (1.45 * s, .80), (b - .05, .62), (b, .36), (b - .12, .26), (a + .10, .26)],
           -W * .36, W * .36, body, .11, P)
    extruded_profile("cab", [(a + .13, .90), (a + .22, 1.30), (.10 * s, 1.47), (.62 * s, 1.45), (1.36 * s, .86), (.9 * s, .80)],
           -W * .335, W * .335, glass, .06, P, .80, .9)
    extruded_profile("ceiling", [(a + .20, 1.30), (.09 * s, 1.475), (.62 * s, 1.455), (.70 * s, 1.40), (.60 * s, 1.40), (.10 * s, 1.415), (a + .25, 1.25)],
           -W * .29, W * .29, body, .02, P)
    for sg in (-1, 1):
        extruded_profile("montante", [(.60 * s, 1.45), (.70 * s, 1.42), (1.42 * s, .82), (1.30 * s, .82)],
               sg * W * .335 - .025, sg * W * .335 + .025, body, .015, P, .84, .9)
        for x, g in ((0, 0), (L, delta)):
            wheel(x, sg * yv, r, w, g, P)
            n = 14  # mudguard
            arc = [(x + (r + .075) * math.cos(t), r + (r + .075) * math.sin(t)) for t in [math.radians(18 + 144 * i / n) for i in range(n + 1)]]
            arc += [(x + (r + .035) * math.cos(t), r + (r + .035) * math.sin(t)) for t in [math.radians(162 - 144 * i / n) for i in range(n + 1)]]
            extruded_profile("aleta", arc, sg * yv - w / 2 - .02, sg * yv + w / 2 + (.0 if sg > 0 else 0), body, .012, P)
        box("faro", b - .10, b - .015, sg * W * .25 - .07, sg * W * .25 + .07, .50, .60, matte_material("#FFFFFF", .2), .03, P)
    return P


def line(pts, h, thickness, z=.03, cyclic=False):
    c = bpy.data.curves.new("l", "CURVE"); c.dimensions = "3D"
    c.bevel_depth, c.bevel_resolution, c.use_fill_caps = thickness / 2, 2, True
    s = c.splines.new("POLY"); s.points.add(len(pts) - 1)
    for p, q in zip(s.points, pts):
        p.co = (q[0], q[1], q[2] if len(q) > 2 else z, 1)
    s.use_cyclic_u = cyclic
    o = bpy.data.objects.new("l", c); sc.collection.objects.link(o)
    c.materials.append(matte_material(h, emissive=True))
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    return o


def veil_material(h, a):
    """Material of colour h that lets what is below show through: opacity a (0-1), no shadows or reflections."""
    m = bpy.data.materials.new(f"{h}_{a}")
    m.use_nodes = True
    n = m.node_tree.nodes; n.clear()
    e, t, x, o = n.new("ShaderNodeEmission"), n.new("ShaderNodeBsdfTransparent"), n.new("ShaderNodeMixShader"), n.new("ShaderNodeOutputMaterial")
    e.inputs[0].default_value = srgb_to_linear(h)
    x.inputs[0].default_value = a
    m.node_tree.links.new(t.outputs[0], x.inputs[1]); m.node_tree.links.new(e.outputs[0], x.inputs[2]); m.node_tree.links.new(x.outputs[0], o.inputs[0])
    return m


def band(L, R, h, a, z):
    """Flat band between two edges with the same number of points, at height z."""
    n = len(L)
    v = [(p[0], p[1], z) for p in L] + [(p[0], p[1], z) for p in R]
    face_list = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    me = bpy.data.meshes.new("band"); me.from_pydata(v, [], face_list)
    o = bpy.data.objects.new("band", me); sc.collection.objects.link(o)
    me.materials.append(veil_material(h, a))
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    return o


# ------------------------------------------------------------------ scene
cr = E["crop"]
s, H, xg = cr["row_spacing"], cr["headland_width"], cr["n_lanes"] * cr["row_spacing"]
x0, x1, y0, y1 = -cr["x_margin"], xg + cr["x_margin"], E.get("y0", -3.4), H + cr["y_margin_top"]
top_view = E["set_camera"] == "top_view"
if top_view:  # invisible ground: only the shadows remain
    g = box("ground_colour", -60, 60, -60, 60, -.1, 0, matte_material("#FFFFFF"), 0)
    g.is_shadow_catcher = True
else:
    v, R, n = [], .55, 14  # slab with rounded corners: its edge is the field boundary
    for cx, cy, a0 in ((x1 - R, y0 + R, -90), (x1 - R, y1 - R, 0), (x0 + R, y1 - R, 90), (x0 + R, y0 + R, 180)):
        v += [(cx + R * math.cos(math.radians(a0 + 90 * i / n)), cy + R * math.sin(math.radians(a0 + 90 * i / n))) for i in range(n + 1)]
    N = len(v)
    mesh("losa", [(x, y, z) for z in (-.28, 0) for x, y in v], [tuple(range(N)), tuple(range(N, 2 * N))] + [(i, (i + 1) % N, N + (i + 1) % N, N + i) for i in range(N)],
          matte_material(E.get("ground_colour", "#B9BEC2"), .9), .05, 4)
for k in range(math.floor(x0 / s) - 1, math.ceil(x1 / s) + 1):
    a, b = (k + .5) * s - cr["row_width"] / 2, (k + .5) * s + cr["row_width"] / 2
    if a < x0 + .05 or b > x1 - .05:
        continue
    yb = y0 - (8 if top_view else -.18)
    box("row_colour", a, b, yb, 0, .0 if top_view else .30, E.get("alto", 1.0), matte_material(E.get("row_colour", "#86A08F"), .9), .20, seg=10)
    if not top_view:
        y = -.22
        while y > yb + .1:
            box("tronco", (a + b) / 2 - .045, (a + b) / 2 + .045, y - .045, y + .045, -.02, .5, matte_material("#7C746B", .9), .02)
            y -= .95
for q in E["vehicles"]:
    vehicle(q["pose"], q["delta"], *q["veh"], color=q.get("color", "#E3E6E8"))
for q in E["lines"]:
    line(q["p"], q["c"], q["g"], q.get("z", .03), q.get("cyclic", False))

for q in E.get("fans", []):  # what several models imagined: translucent layers
    band(q["L"], q["R"], q["c"], q["a"], q["z"])
for x, y in E.get("dots", []):  # what it drove afterwards
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.052, location=(x, y, .16), segments=24, ring_count=12)
    o = bpy.context.object; o.data.materials.append(matte_material("#FFFFFF", emissive=True)); o.visible_shadow = False
if E.get("meta"):  # arrival bay
    p = E["meta"]
    box("meta", min(q[0] for q in p), max(q[0] for q in p), min(q[1] for q in p), max(q[1] for q in p), -.02, .012, matte_material("#D9DDDF", .9), .011)

# ------------------------------------------------------------------ light and camera
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = E.get("ambient", .50)
sun = bpy.data.lights.new("sol", "SUN"); sun.energy, sun.angle = E.get("sol", 2.0), math.radians(9)
so = bpy.data.objects.new("sol", sun); sc.collection.objects.link(so)
so.rotation_euler = [math.radians(x) for x in E.get("sun_dir", (38, -28, 0))]
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
if top_view:
    cam.type, cam.ortho_scale = "ORTHO", max(E["frame"][1] - E["frame"][0], E["frame"][3] - E["frame"][2])
    co.location = ((E["frame"][0] + E["frame"][1]) / 2, (E["frame"][2] + E["frame"][3]) / 2, 30)
else:
    target = Vector(E["target"]); az, el, d = math.radians(E["az"]), math.radians(E["el"]), E["dist"]
    co.location = target + d * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    co.rotation_euler = (target - co.location).to_track_quat("-Z", "Y").to_euler()
    cam.lens = E.get("lente", 70)
r = sc.render
r.engine, r.film_transparent = "CYCLES", True
r.resolution_x, r.resolution_y = E["res"]
r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
sc.view_settings.view_transform = "Standard"
c = sc.cycles
c.samples, c.use_denoising, c.max_bounces = SAMPLES, True, 6
try:
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "OPTIX"; pr.get_devices()
    for dv in pr.devices:
        dv.use = dv.type == "OPTIX"
    c.device = "GPU"; c.denoiser = "OPTIX"
except Exception as ex:
    print("no GPU:", ex)
r.filepath = out
bpy.ops.render.render(write_still=True)
