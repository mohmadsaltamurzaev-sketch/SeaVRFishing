"""
Blender 4.0 headless asset generator for SeaVR Fishing (Android Cardboard VR).
Generates rigged/articulated GLB models with procedural UV-mapped PBR textures,
and renders studio verification previews to blender/renders/.

Usage:
  blender --background --python blender/generate_assets.py
"""

import math
import os
import sys
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_DIR = os.path.join(ROOT_DIR, "blender", "textures")
GLB_DIR = os.path.join(ROOT_DIR, "app", "src", "main", "assets", "models")
RENDER_DIR = os.path.join(ROOT_DIR, "blender", "renders")

for d in (TEX_DIR, GLB_DIR, RENDER_DIR):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Scene & Material Helpers
# ---------------------------------------------------------------------------

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def save_rgba_texture(name, rgba_array):
    """Save an (H, W, 4) float32 [0..1] array as PNG and return loaded Blender Image."""
    h, w, _ = rgba_array.shape
    path = os.path.join(TEX_DIR, f"{name}.png")
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True)
    # Blender expects flat bottom-to-top RGBA float array
    img.pixels.foreach_set(rgba_array.astype(np.float32).ravel())
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    img.pack()
    return img


def make_pbr_mat(name, base_color=(0.8, 0.8, 0.8, 1.0), metallic=0.0, roughness=0.5,
                 image=None, emission_color=None, emission_strength=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.diffuse_color = base_color
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission_color[:3], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-350, 0)
        tex.image = image
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def set_smooth(obj):
    if obj.type != 'MESH':
        return
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def link_to_parent(child, parent):
    child.parent = parent
    return child


def create_mesh_obj(name, bm, mat=None, smooth=True, collection=None):
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    if collection is None:
        bpy.context.scene.collection.objects.link(obj)
    else:
        collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if smooth:
        set_smooth(obj)
    return obj


def export_selected_glb(filename, objects):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    out_path = os.path.join(GLB_DIR, filename)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_cameras=False,
        export_lights=False,
        export_image_format='AUTO',
    )
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[EXPORT] {filename} -> {size_kb:.1f} KB")


def render_preview(filename, target_center, cam_pos, fov_deg=40, res=(640, 480)):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.studio_light = 'outdoor.sl'
    scene.display.shading.color_type = 'TEXTURE'
    scene.display.shading.show_specular_highlight = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = 'BOTH'
    scene.view_settings.view_transform = 'Standard'
    scene.world = bpy.data.worlds.new("PreviewWorld")
    scene.world.color = (0.14, 0.24, 0.36)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens_unit = 'FOV'
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.01
    cam_data.clip_end = 500.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(cam_pos)
    direction = Vector(target_center) - Vector(cam_pos)
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj

    out_path = os.path.join(RENDER_DIR, filename)
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)
    print(f"[RENDER] {filename}")


# ---------------------------------------------------------------------------
# Procedural Texture Generators (NumPy -> PNG)
# ---------------------------------------------------------------------------

def gen_carbon_tex():
    w, h = 256, 256
    y, x = np.mgrid[0:h, 0:w]
    d1 = np.sin((x + y) * 2 * math.pi / 16.0)
    d2 = np.sin((x - y) * 2 * math.pi / 16.0)
    weave = 0.5 + 0.5 * (0.6 * np.sign(d1) * np.abs(d1)**0.5 * (np.sin(x * 2 * math.pi / 8.0) > 0)
                         + 0.4 * np.cos((x + y) * 2 * math.pi / 8.0))
    check = (((x // 8) + (y // 8)) % 2).astype(np.float32)
    fiber = 0.06 + 0.09 * check + 0.04 * weave
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = fiber * 0.85
    rgba[..., 1] = fiber * 0.95
    rgba[..., 2] = fiber * 1.15
    return save_rgba_texture("carbon_weave", rgba)


def gen_cork_tex():
    rng = np.random.default_rng(42)
    w, h = 256, 256
    noise = rng.random((h, w))
    # Box blur smooth
    s = (noise + np.roll(noise, 1, 0) + np.roll(noise, -1, 0)
         + np.roll(noise, 1, 1) + np.roll(noise, -1, 1)) / 5.0
    specks = (rng.random((h, w)) > 0.92).astype(np.float32)
    specks = np.maximum(specks, np.roll(specks, 1, 1) * 0.6)
    base_r = 0.72 + 0.14 * (s - 0.5) - 0.30 * specks
    base_g = 0.53 + 0.12 * (s - 0.5) - 0.28 * specks
    base_b = 0.33 + 0.09 * (s - 0.5) - 0.22 * specks
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = np.clip(base_r, 0, 1)
    rgba[..., 1] = np.clip(base_g, 0, 1)
    rgba[..., 2] = np.clip(base_b, 0, 1)
    return save_rgba_texture("cork", rgba)


def gen_wood_tex():
    rng = np.random.default_rng(7)
    w, h = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 6 horizontal weathered oak planks
    plank_h = h / 6.0
    plank_idx = np.floor(yy / plank_h)
    plank_v = (yy % plank_h) / plank_h
    seam = ((plank_v < 0.03) | (plank_v > 0.97)).astype(np.float32)

    warp = np.sin(xx * 0.02 + plank_idx * 1.9) * 3.0 + np.sin(xx * 0.065 + plank_idx * 3.1) * 1.2
    grain = 0.5 + 0.5 * np.sin((yy + warp) * 0.45 + plank_idx * 2.3)
    fine = rng.normal(0.0, 0.035, (h, w))
    tone = 0.82 + 0.18 * np.sin(plank_idx * 2.7 + 0.4)

    r = (0.44 + 0.13 * grain + fine) * tone * (1.0 - 0.65 * seam)
    g = (0.31 + 0.09 * grain + fine * 0.8) * tone * (1.0 - 0.65 * seam)
    b = (0.20 + 0.06 * grain + fine * 0.6) * tone * (1.0 - 0.60 * seam)
    # Subtle coastal weathered bleach
    weather = 0.07 * (0.5 + 0.5 * np.sin(xx * 0.015 + plank_idx))
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = np.clip(r + weather, 0, 1)
    rgba[..., 1] = np.clip(g + weather * 0.95, 0, 1)
    rgba[..., 2] = np.clip(b + weather * 0.85, 0, 1)
    return save_rgba_texture("wood_pier", rgba)


def gen_fish_tex(name, dorsal_rgb, mid_rgb, belly_rgb, stripe_rgb=None,
                 stripe_freq=0, stripe_strength=0.0, spots_rgb=None,
                 nose_rgb=None, eye_iris=(0.95, 0.82, 0.25)):
    """
    UV mapping for lofted fish:
      u in [0..1] along length (0 = nose, 1 = tail base)
      v in [0..1] around circumference (0.5 = dorsal spine, 0/1 = belly spine)
    """
    w, h = 512, 256
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float32)
    u = uu / (w - 1)
    v = vv / (h - 1)
    # dorsality: 1 at top (v=0.5), 0 at belly (v=0 or v=1)
    dors = np.sin(v * math.pi)
    dors = np.clip(dors, 0, 1)

    d = np.array(dorsal_rgb, dtype=np.float32)
    m = np.array(mid_rgb, dtype=np.float32)
    b = np.array(belly_rgb, dtype=np.float32)

    img = np.zeros((h, w, 3), dtype=np.float32)
    high = dors > 0.5
    t_hi = np.clip((dors - 0.5) * 2.0, 0, 1)[..., None]
    t_lo = np.clip(dors * 2.0, 0, 1)[..., None]
    img = np.where(high[..., None], m + (d - m) * t_hi, b + (m - b) * t_lo)

    # Overlapping fish scales pattern
    su = u * 44.0
    sv = v * 20.0 + 0.5 * (np.floor(su) % 2)
    fx = su - np.floor(su) - 0.5
    fy = sv - np.floor(sv) - 0.5
    scale_dist = np.sqrt(fx * fx + fy * fy)
    scale_rim = np.clip(1.0 - np.abs(scale_dist - 0.42) * 14.0, 0, 1)
    scale_mask = np.clip((dors - 0.12) * 1.4, 0, 1)
    img *= (1.0 - 0.14 * scale_rim[..., None] * scale_mask[..., None])
    img += 0.05 * (0.5 - scale_dist)[..., None] * scale_mask[..., None]

    # Lateral iridescent line
    lat = np.exp(-((np.abs(v - 0.5) - 0.19) ** 2) / 0.0012) * np.clip(1.0 - (u < 0.18), 0, 1)
    img += np.array([0.12, 0.18, 0.22])[None, None, :] * lat[..., None] * 0.5

    # Vertical stripes (tuna / marlin)
    if stripe_rgb is not None and stripe_freq > 0:
        s_rgb = np.array(stripe_rgb, dtype=np.float32)
        wave = np.clip(np.sin((u * stripe_freq + np.sin(v * math.pi) * 0.2) * math.pi * 2) - 0.25, 0, 1)
        mask = wave * np.clip((dors - 0.35) * 2.2, 0, 1) * np.clip((u - 0.18) * 5.0, 0, 1) * np.clip((0.92 - u) * 5.0, 0, 1)
        img = img * (1.0 - mask[..., None] * stripe_strength) + s_rgb * (mask[..., None] * stripe_strength)

    # Golden spots (salmon / dorado)
    if spots_rgb is not None:
        rng = np.random.default_rng(abs(hash(name)) % 10000)
        sp_c = np.array(spots_rgb, dtype=np.float32)
        for _ in range(95):
            su0 = rng.uniform(0.20, 0.88)
            sv0 = rng.uniform(0.24, 0.76)
            rad = rng.uniform(0.008, 0.017)
            dist2 = (u - su0) ** 2 + ((v - sv0) * 0.55) ** 2
            sm = np.clip(1.0 - dist2 / (rad * rad), 0, 1)
            img = img * (1.0 - sm[..., None] * 0.75) + sp_c * (sm[..., None] * 0.75)

    # Gill slit arc at u ~ 0.20
    gill_u = 0.21 - 0.04 * (1.0 - np.abs(v - 0.5) * 3.0) ** 2
    gill = np.exp(-((u - gill_u) ** 2) / 0.00018) * np.clip(1.0 - np.abs(v - 0.5) * 2.8, 0, 1)
    img *= (1.0 - 0.55 * gill[..., None])

    # Subtle snout tint
    if nose_rgb is not None:
        nt = np.clip(1.0 - u / 0.14, 0, 1)
        img = img * (1.0 - nt[..., None] * 0.45) + np.array(nose_rgb) * (nt[..., None] * 0.45)

    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(img, 0, 1)
    return save_rgba_texture(name, rgba)


def gen_lighthouse_tex():
    w, h = 256, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / (h - 1)
    band = np.floor(v * 5.0)
    is_red = (band % 2 == 0)
    noise = 0.04 * np.sin(xx * 0.2) * np.cos(yy * 0.3)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = np.where(is_red, 0.80, 0.94) + noise
    rgba[..., 1] = np.where(is_red, 0.18, 0.92) + noise
    rgba[..., 2] = np.where(is_red, 0.15, 0.88) + noise
    rgba[..., :3] = np.clip(rgba[..., :3], 0, 1)
    return save_rgba_texture("lighthouse_stripes", rgba)


def gen_bobber_tex():
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / (h - 1)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    is_top = v > 0.50
    is_band = np.abs(v - 0.50) < 0.035
    r = np.where(is_top, 0.92, 0.96)
    g = np.where(is_top, 0.14, 0.95)
    b = np.where(is_top, 0.10, 0.91)
    rgba[..., 0] = np.where(is_band, 0.86, r)
    rgba[..., 1] = np.where(is_band, 0.72, g)
    rgba[..., 2] = np.where(is_band, 0.20, b)
    return save_rgba_texture("bobber_paint", rgba)


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------

def add_tube_along_points(bm, points, radii, segs=16, uv_layer=None, cap_ends=True, v_scale=1.0):
    """Build a UV-mapped tapered tube along a list of 3D Vector points."""
    rings = []
    n_pts = len(points)
    for i, (pt, rad) in enumerate(zip(points, radii)):
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()
        up = Vector((0, 0, 1)) if abs(tangent.z) < 0.92 else Vector((1, 0, 0))
        side = tangent.cross(up).normalized()
        normal = side.cross(tangent).normalized()

        ring = []
        for s in range(segs):
            ang = s / segs * math.pi * 2.0
            offset = side * math.cos(ang) * rad + normal * math.sin(ang) * rad
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    for i in range(n_pts - 1):
        u0 = i / max(1, n_pts - 1)
        u1 = (i + 1) / max(1, n_pts - 1)
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            if uv_layer is not None:
                v0 = s / segs * v_scale
                v1 = (s + 1) / segs * v_scale
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u0, v1)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u1, v0)

    if cap_ends:
        f0 = bm.faces.new(list(reversed(rings[0])))
        f1 = bm.faces.new(rings[-1])
        if uv_layer is not None:
            for l in f0.loops:
                l[uv_layer].uv = (0.0, 0.5)
            for l in f1.loops:
                l[uv_layer].uv = (1.0, 0.5)


def add_torus(bm, center, normal_axis, major_r, minor_r, maj_segs=18, min_segs=8):
    rot = Vector((0, 0, 1)).rotation_difference(normal_axis.normalized()).to_matrix()
    rings = []
    for i in range(maj_segs):
        theta = i / maj_segs * math.pi * 2.0
        c_dir = Vector((math.cos(theta), math.sin(theta), 0.0))
        ring_center = center + rot @ (c_dir * major_r)
        ring = []
        for j in range(min_segs):
            phi = j / min_segs * math.pi * 2.0
            local_off = c_dir * (math.cos(phi) * minor_r) + Vector((0, 0, math.sin(phi) * minor_r))
            ring.append(bm.verts.new(ring_center + rot @ local_off))
        rings.append(ring)
    for i in range(maj_segs):
        inext = (i + 1) % maj_segs
        for j in range(min_segs):
            jnext = (j + 1) % min_segs
            bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext]))


def add_uv_box(bm, center, size, rot_euler=(0, 0, 0), uv_layer=None, bevel_w=0.0):
    mat = Matrix.Translation(Vector(center)) @ Euler(rot_euler).to_matrix().to_4x4() @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    if bevel_w > 0:
        edges = list({e for v in res["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel_w, segments=2, affect='EDGES', clamp_overlap=True)
    if uv_layer is not None:
        for f in bm.faces:
            if any(v in res["verts"] for v in f.verts):
                n = f.normal
                for l in f.loops:
                    co = l.vert.co
                    if abs(n.z) > 0.6:
                        l[uv_layer].uv = (co.x * 0.4 + 0.5, co.y * 0.4 + 0.5)
                    elif abs(n.x) > 0.6:
                        l[uv_layer].uv = (co.y * 0.4 + 0.5, co.z * 0.4 + 0.5)
                    else:
                        l[uv_layer].uv = (co.x * 0.4 + 0.5, co.z * 0.4 + 0.5)


# ---------------------------------------------------------------------------
# 1. Fishing Rod & Spinning Reel (fishing_rod.glb)
# ---------------------------------------------------------------------------

def build_fishing_rod():
    clear_scene()
    carbon_img = gen_carbon_tex()
    cork_img = gen_cork_tex()

    mat_cork = make_pbr_mat("Cork", (0.72, 0.54, 0.34, 1.0), metallic=0.0, roughness=0.88, image=cork_img)
    mat_carbon = make_pbr_mat("Carbon", (0.12, 0.14, 0.18, 1.0), metallic=0.35, roughness=0.28, image=carbon_img)
    mat_gold = make_pbr_mat("GoldTrim", (0.88, 0.68, 0.24, 1.0), metallic=0.92, roughness=0.22)
    mat_dark_metal = make_pbr_mat("DarkMetal", (0.16, 0.18, 0.22, 1.0), metallic=0.82, roughness=0.28)
    mat_chrome = make_pbr_mat("Chrome", (0.86, 0.89, 0.93, 1.0), metallic=0.96, roughness=0.14)
    mat_line_spool = make_pbr_mat("BraidedLine", (0.15, 0.72, 0.78, 1.0), metallic=0.2, roughness=0.38)
    mat_wrap = make_pbr_mat("RedWrap", (0.78, 0.14, 0.12, 1.0), metallic=0.15, roughness=0.35)
    mat_rubber = make_pbr_mat("Rubber", (0.09, 0.09, 0.10, 1.0), metallic=0.0, roughness=0.82)

    root = bpy.data.objects.new("FishingRod_Root", None)
    bpy.context.scene.collection.objects.link(root)

    # Cork grips
    bm_cork = bmesh.new()
    uv = bm_cork.loops.layers.uv.new("UVMap")
    # Rear split grip
    add_tube_along_points(bm_cork,
                          [Vector((0, -0.22, 0)), Vector((0, -0.18, 0)), Vector((0, -0.05, 0)), Vector((0, -0.02, 0))],
                          [0.015, 0.0185, 0.0175, 0.014], segs=20, uv_layer=uv)
    # Foregrip
    add_tube_along_points(bm_cork,
                          [Vector((0, 0.18, 0)), Vector((0, 0.22, 0)), Vector((0, 0.34, 0)), Vector((0, 0.37, 0))],
                          [0.0145, 0.017, 0.0145, 0.011], segs=20, uv_layer=uv)
    obj_grip = create_mesh_obj("Rod_Grip", bm_cork, mat_cork)
    link_to_parent(obj_grip, root)

    # Metal reel seat + trim rings + butt cap
    bm_seat = bmesh.new()
    add_tube_along_points(bm_seat,
                          [Vector((0, -0.24, 0)), Vector((0, -0.22, 0))],
                          [0.014, 0.0165], segs=20)
    add_tube_along_points(bm_seat,
                          [Vector((0, -0.02, 0)), Vector((0, 0.18, 0))],
                          [0.0145, 0.0145], segs=20)
    obj_seat = create_mesh_obj("Rod_Seat", bm_seat, mat_dark_metal)
    link_to_parent(obj_seat, root)

    bm_gold = bmesh.new()
    for y_ring, rad in [(-0.22, 0.0172), (-0.018, 0.0156), (0.04, 0.0160), (0.145, 0.0160), (0.18, 0.0156), (0.37, 0.0118)]:
        add_tube_along_points(bm_gold, [Vector((0, y_ring - 0.006, 0)), Vector((0, y_ring + 0.006, 0))], [rad, rad], segs=20)
    obj_gold = create_mesh_obj("Rod_GoldTrim", bm_gold, mat_gold)
    link_to_parent(obj_gold, root)

    # Tapered flexible carbon-fiber blank (straight along +Y from 0.36 to 2.60)
    # Vertex shader bends dynamically for casting/fish fighting!
    bm_blank = bmesh.new()
    uv_b = bm_blank.loops.layers.uv.new("UVMap")
    pts, rads = [], []
    # Inner butt tube visible between split grip
    add_tube_along_points(bm_blank, [Vector((0, -0.055, 0)), Vector((0, -0.015, 0))], [0.0095, 0.0095], segs=16, uv_layer=uv_b)
    steps = 30
    for i in range(steps + 1):
        t = i / steps
        y = 0.36 + t * (2.60 - 0.36)
        r = 0.0088 * (1.0 - t) ** 0.72 + 0.0019
        pts.append(Vector((0, y, 0)))
        rads.append(r)
    add_tube_along_points(bm_blank, pts, rads, segs=14, uv_layer=uv_b, v_scale=2.0)
    obj_blank = create_mesh_obj("Rod_Blank", bm_blank, mat_carbon)
    link_to_parent(obj_blank, root)

    # Line guides (underneath blank along -Z) + decorative red wraps
    guide_specs = [
        (0.68, 0.022, 0.018),
        (1.04, 0.017, 0.014),
        (1.39, 0.013, 0.011),
        (1.72, 0.010, 0.009),
        (2.02, 0.008, 0.0075),
        (2.30, 0.0065, 0.006),
        (2.58, 0.0045, 0.0055),
    ]
    bm_guides = bmesh.new()
    bm_wraps = bmesh.new()
    for gy, drop, gr in guide_specs:
        t = (gy - 0.36) / (2.60 - 0.36)
        br = 0.0088 * (1.0 - t) ** 0.72 + 0.0019
        ring_center = Vector((0, gy, -(br + drop)))
        add_torus(bm_guides, ring_center, Vector((0, 1, 0)), gr, max(0.0013, gr * 0.14), maj_segs=16, min_segs=8)
        # Dual guide feet connecting to blank
        add_tube_along_points(bm_guides,
                              [Vector((0, gy - 0.025, -br)), Vector((0, gy, -(br + drop - gr)))],
                              [0.0016, 0.0013], segs=6)
        if gy < 2.50:
            add_tube_along_points(bm_guides,
                                  [Vector((0, gy + 0.018, -br)), Vector((0, gy, -(br + drop - gr)))],
                                  [0.0014, 0.0012], segs=6)
        # Thread wrap around blank
        add_tube_along_points(bm_wraps,
                              [Vector((0, gy - 0.022, 0)), Vector((0, gy + 0.014, 0))],
                              [br + 0.0009, br + 0.0009], segs=12)

    obj_guides = create_mesh_obj("Rod_Guides", bm_guides, mat_chrome)
    obj_wraps = create_mesh_obj("Rod_Wraps", bm_wraps, mat_wrap)
    link_to_parent(obj_guides, root)
    link_to_parent(obj_wraps, root)

    # Spinning Reel Body underneath reel seat
    bm_reel = bmesh.new()
    # Mounting foot & stem
    add_tube_along_points(bm_reel,
                          [Vector((0, 0.06, -0.016)), Vector((0, 0.12, -0.016))],
                          [0.007, 0.007], segs=10)
    add_tube_along_points(bm_reel,
                          [Vector((0, 0.092, -0.016)), Vector((0, 0.090, -0.055)), Vector((0, 0.098, -0.088))],
                          [0.007, 0.0065, 0.014], segs=12)
    # Main gear housing
    add_uv_box(bm_reel, (0, 0.095, -0.088), (0.044, 0.060, 0.046), bevel_w=0.009)
    # Rotor arm hub
    add_tube_along_points(bm_reel,
                          [Vector((0, 0.120, -0.088)), Vector((0, 0.145, -0.088))],
                          [0.017, 0.020], segs=18)
    # Rotor curved arms
    for sx in (-1, 1):
        add_tube_along_points(bm_reel,
                              [Vector((sx * 0.018, 0.138, -0.088)),
                               Vector((sx * 0.036, 0.155, -0.088)),
                               Vector((sx * 0.037, 0.192, -0.088))],
                              [0.0055, 0.006, 0.005], segs=8)
    obj_reel = create_mesh_obj("Reel_Body", bm_reel, mat_dark_metal)
    link_to_parent(obj_reel, root)

    # Reel Spool (metallic + braided cyan line wound around it)
    bm_spool = bmesh.new()
    add_tube_along_points(bm_spool,
                          [Vector((0, 0.145, -0.088)), Vector((0, 0.152, -0.088)),
                           Vector((0, 0.196, -0.088)), Vector((0, 0.204, -0.088))],
                          [0.026, 0.029, 0.029, 0.027], segs=24)
    obj_spool = create_mesh_obj("Reel_Spool", bm_spool, mat_gold)
    link_to_parent(obj_spool, root)

    bm_line = bmesh.new()
    add_tube_along_points(bm_line,
                          [Vector((0, 0.154, -0.088)), Vector((0, 0.194, -0.088))],
                          [0.0272, 0.0272], segs=24)
    obj_line = create_mesh_obj("Reel_LineWrap", bm_line, mat_line_spool)
    link_to_parent(obj_line, root)

    # Chrome Bail Wire
    bm_bail = bmesh.new()
    bail_pts = []
    for i in range(15):
        a = -math.pi * 0.1 + i / 14.0 * math.pi * 1.2
        bail_pts.append(Vector((math.cos(a) * 0.038, 0.192 + math.sin(a) * 0.012, -0.088 + math.sin(a) * 0.032)))
    add_tube_along_points(bm_bail, bail_pts, [0.0022] * len(bail_pts), segs=8)
    obj_bail = create_mesh_obj("Reel_Bail", bm_bail, mat_chrome)
    link_to_parent(obj_bail, root)

    # Reel Handle (separate pivot on LEFT side of reel so left hand cranks it!)
    pivot = Vector((-0.026, 0.095, -0.088))
    bm_crank = bmesh.new()
    # Clean 2-piece axle + elbow + arm (zero tube pinch on 90-deg bend!)
    add_tube_along_points(bm_crank,
                          [Vector((0, 0, 0)), Vector((-0.020, 0, 0))],
                          [0.0055, 0.0052], segs=12)
    bmesh.ops.create_icosphere(bm_crank, subdivisions=2, radius=0.0068,
                               matrix=Matrix.Translation((-0.020, 0, 0)))
    add_tube_along_points(bm_crank,
                          [Vector((-0.020, 0, 0)), Vector((-0.026, 0, -0.055))],
                          [0.0052, 0.0046], segs=12)
    obj_handle = create_mesh_obj("Reel_Handle", bm_crank, mat_chrome)
    obj_handle.location = pivot
    link_to_parent(obj_handle, root)

    bm_knob = bmesh.new()
    add_tube_along_points(bm_knob,
                          [Vector((-0.024, 0, -0.055)), Vector((-0.048, 0, -0.055))],
                          [0.008, 0.011], segs=14)
    obj_knob = create_mesh_obj("Reel_Knob", bm_knob, mat_rubber)
    link_to_parent(obj_knob, obj_handle)

    all_objs = [root, obj_grip, obj_seat, obj_gold, obj_blank, obj_guides,
                obj_wraps, obj_reel, obj_spool, obj_line, obj_bail, obj_handle, obj_knob]
    export_selected_glb("fishing_rod.glb", all_objs)
    render_preview("preview_rod.png", (0, 0.35, -0.02), (0.85, -0.45, 0.25), fov_deg=42)
    render_preview("preview_reel_closeup.png", (0, 0.14, -0.08), (-0.30, -0.05, -0.04), fov_deg=38)


# ---------------------------------------------------------------------------
# 2. Articulated 3D Hands (vr_hand_right.glb, vr_hand_left.glb)
# ---------------------------------------------------------------------------

def build_vr_hand(side="right"):
    """
    Build an anatomical articulated hand with fingerless tactical fishing glove.
    side='right' or 'left'. Local origin at wrist center.
    Fingers extend forward along +Y, palm faces -Z (downward/inward), thumb on inner side.
    Each phalanx is its own named node pivoted at its knuckle joint for real-time MediaPipe tracking!
    """
    clear_scene()
    s = 1.0 if side == "right" else -1.0  # thumb is on -X for right hand, +X for left hand

    mat_skin = make_pbr_mat("Skin", (0.86, 0.67, 0.54, 1.0), metallic=0.0, roughness=0.58)
    mat_glove = make_pbr_mat("Glove", (0.11, 0.21, 0.27, 1.0), metallic=0.08, roughness=0.72)
    mat_trim = make_pbr_mat("GloveAccent", (0.16, 0.72, 0.82, 1.0), metallic=0.25, roughness=0.40)
    mat_watch = make_pbr_mat("WatchCase", (0.14, 0.16, 0.20, 1.0), metallic=0.85, roughness=0.25)
    mat_screen = make_pbr_mat("WatchScreen", (0.10, 0.82, 0.90, 1.0), metallic=0.1, roughness=0.12,
                              emission_color=(0.12, 0.88, 0.96), emission_strength=1.5)

    root = bpy.data.objects.new(f"Hand_{side}_Root", None)
    bpy.context.scene.collection.objects.link(root)
    all_objs = [root]

    # Wrist cuff + short forearm stub
    bm_wrist = bmesh.new()
    add_tube_along_points(bm_wrist,
                          [Vector((0, -0.095, 0)), Vector((0, -0.03, 0)), Vector((0, 0.008, 0))],
                          [0.034, 0.032, 0.034], segs=18)
    obj_wrist = create_mesh_obj("Wrist_Forearm", bm_wrist, mat_skin)
    link_to_parent(obj_wrist, root)
    all_objs.append(obj_wrist)

    # Glove cuff strap
    bm_cuff = bmesh.new()
    add_tube_along_points(bm_cuff,
                          [Vector((0, -0.025, 0)), Vector((0, 0.005, 0))],
                          [0.035, 0.036], segs=18)
    obj_cuff = create_mesh_obj("Glove_Cuff", bm_cuff, mat_trim)
    link_to_parent(obj_cuff, root)
    all_objs.append(obj_cuff)

    # Sculpted Palm (gloved metacarpal region)
    bm_palm = bmesh.new()
    palm_pts = [Vector((0, 0.005, 0)), Vector((0, 0.045, 0.002)), Vector((0, 0.088, 0.003))]
    palm_rads = [0.035, 0.041, 0.040]
    add_tube_along_points(bm_palm, palm_pts, palm_rads, segs=20)
    # Flatten palm thickness along Z, widen along X
    for v in bm_palm.verts:
        v.co.z *= 0.44
        v.co.x *= 1.08
    # Add subtle rounded knuckle bumps seated cleanly inside palm ridge
    for kx, ky, kr in [(-0.028 * s, 0.082, 0.0095), (-0.009 * s, 0.087, 0.010),
                       (0.011 * s, 0.083, 0.0095), (0.027 * s, 0.076, 0.0085)]:
        bmesh.ops.create_icosphere(bm_palm, subdivisions=2, radius=kr,
                                   matrix=Matrix.Translation((kx, ky, 0.001)))
    obj_palm = create_mesh_obj("Palm", bm_palm, mat_glove)
    link_to_parent(obj_palm, root)
    all_objs.append(obj_palm)

    # Smart Fishing Watch on LEFT wrist (seated cleanly above forearm skin!)
    if side == "left":
        bm_w = bmesh.new()
        add_uv_box(bm_w, (0, -0.052, 0.032), (0.038, 0.044, 0.012), bevel_w=0.004)
        obj_w = create_mesh_obj("Wrist_Watch", bm_w, mat_watch)
        link_to_parent(obj_w, root)
        all_objs.append(obj_w)

        bm_ws = bmesh.new()
        add_uv_box(bm_ws, (0, -0.052, 0.0385), (0.030, 0.036, 0.003), bevel_w=0.001)
        obj_ws = create_mesh_obj("Wrist_WatchScreen", bm_ws, mat_screen)
        link_to_parent(obj_ws, root)
        all_objs.append(obj_ws)

    # 5 Articulated Fingers (3 segments each, pivoted at knuckle joint!)
    finger_specs = [
        # (name, base_pos, base_euler_deg, lengths, radii, glove_first_seg)
        ("Thumb",  (-0.034 * s, 0.032, -0.005), (-12, 22 * s, 46 * s), (0.032, 0.028, 0.022), (0.0125, 0.0105, 0.0090), True),
        ("Index",  (-0.028 * s, 0.088, 0.003),  (0, 0, 5 * s),         (0.036, 0.024, 0.019), (0.0105, 0.0093, 0.0080), False),
        ("Middle", (-0.009 * s, 0.094, 0.004),  (0, 0, 0),             (0.040, 0.027, 0.020), (0.0108, 0.0095, 0.0082), False),
        ("Ring",   (0.011 * s, 0.089, 0.003),   (0, 0, -4 * s),        (0.037, 0.025, 0.019), (0.0100, 0.0088, 0.0076), False),
        ("Pinky",  (0.029 * s, 0.080, 0.001),   (0, 0, -9 * s),        (0.029, 0.020, 0.017), (0.0088, 0.0078, 0.0068), False),
    ]

    for fname, bpos, beul, lens, rads, glove_0 in finger_specs:
        parent = root
        for j in range(3):
            bm_seg = bmesh.new()
            length = lens[j]
            r0 = rads[j]
            r1 = rads[j] * (0.76 if j == 2 else 0.90)
            # Rounded joint ball + slightly flattened phalanx extending along +Y
            bmesh.ops.create_icosphere(bm_seg, subdivisions=2, radius=r0 * 0.96,
                                       matrix=Matrix.Translation((0, 0, 0)))
            add_tube_along_points(bm_seg,
                                  [Vector((0, 0, 0)), Vector((0, length * 0.55, 0)), Vector((0, length, 0))],
                                  [r0, (r0 + r1) * 0.52, r1], segs=12)
            # Distal rounded fingertip
            if j == 2:
                bmesh.ops.create_icosphere(bm_seg, subdivisions=2, radius=r1 * 0.95,
                                           matrix=Matrix.Translation((0, length, 0)))
            mat_seg = mat_glove if (j == 0 and glove_0) else mat_skin
            obj_seg = create_mesh_obj(f"{fname}_{j}", bm_seg, mat_seg)
            if j == 0:
                obj_seg.location = Vector(bpos)
                obj_seg.rotation_euler = Euler([math.radians(a) for a in beul])
            else:
                obj_seg.location = Vector((0, lens[j - 1], 0))
            link_to_parent(obj_seg, parent)
            all_objs.append(obj_seg)
            parent = obj_seg

    export_selected_glb(f"vr_hand_{side}.glb", all_objs)
    if side == "right":
        render_preview("preview_hand.png", (0, 0.05, 0.0), (0.20, 0.16, 0.24), fov_deg=42)
    else:
        render_preview("preview_hand_left.png", (0, 0.02, 0.01), (-0.18, 0.08, 0.26), fov_deg=42)


# ---------------------------------------------------------------------------
# 3. Classic Red & White Bobber (bobber.glb)
# ---------------------------------------------------------------------------

def build_bobber():
    clear_scene()
    bobber_img = gen_bobber_tex()
    mat_body = make_pbr_mat("BobberPaint", (1, 1, 1, 1), metallic=0.08, roughness=0.18, image=bobber_img)
    mat_brass = make_pbr_mat("Brass", (0.86, 0.68, 0.25, 1.0), metallic=0.92, roughness=0.25)
    mat_glow = make_pbr_mat("TipGlow", (1.0, 0.32, 0.10, 1.0), metallic=0.0, roughness=0.15,
                            emission_color=(1.0, 0.38, 0.12), emission_strength=3.0)

    root = bpy.data.objects.new("Bobber_Root", None)
    bpy.context.scene.collection.objects.link(root)

    # Tear-drop buoyant body along Z (vertical in sea!)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    profile = []
    for k in range(19):
        t = k / 18.0
        ang = t * math.pi  # 0 bottom -> pi top
        z = -0.088 * math.cos(ang)
        # Slightly wider upper float buoy silhouette
        r = max(0.007, 0.064 * math.sin(ang) * (0.94 + 0.14 * t))
        profile.append((z, r))
    segs = 24
    rings = []
    for iz, (z, r) in enumerate(profile):
        ring = []
        for s in range(segs):
            a = s / segs * math.pi * 2.0
            ring.append(bm.verts.new(Vector((math.cos(a) * r, math.sin(a) * r, z))))
        rings.append(ring)
    for i in range(len(rings) - 1):
        v0 = i / (len(rings) - 1)
        v1 = (i + 1) / (len(rings) - 1)
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
            f.loops[0][uv].uv = (s / segs, v0)
            f.loops[1][uv].uv = ((s + 1) / segs, v0)
            f.loops[2][uv].uv = ((s + 1) / segs, v1)
            f.loops[3][uv].uv = (s / segs, v1)
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    obj_body = create_mesh_obj("Bobber_Body", bm, mat_body)
    link_to_parent(obj_body, root)

    # Stem & glowing high-visibility tip
    bm_stem = bmesh.new()
    add_tube_along_points(bm_stem, [Vector((0, 0, -0.145)), Vector((0, 0, 0.16))], [0.006, 0.007], segs=12)
    add_torus(bm_stem, Vector((0, 0, -0.152)), Vector((0, 1, 0)), 0.012, 0.003, maj_segs=14, min_segs=6)
    obj_stem = create_mesh_obj("Bobber_Stem", bm_stem, mat_brass)
    link_to_parent(obj_stem, root)

    bm_tip = bmesh.new()
    bmesh.ops.create_icosphere(bm_tip, subdivisions=2, radius=0.016, matrix=Matrix.Translation((0, 0, 0.175)))
    obj_tip = create_mesh_obj("Bobber_TipGlow", bm_tip, mat_glow)
    link_to_parent(obj_tip, root)

    export_selected_glb("bobber.glb", [root, obj_body, obj_stem, obj_tip])
    render_preview("preview_bobber.png", (0, 0, 0.02), (0.32, -0.35, 0.16), fov_deg=42)


# ---------------------------------------------------------------------------
# 4. Five Detailed Ocean Fish Species
# ---------------------------------------------------------------------------

def add_fin_blade(bm, pts_outline, thickness=0.008, uv_layer=None, base_uv=(0.5, 0.65)):
    """Extrude a smooth tapered 3D fin blade from an outline loop in the YZ plane."""
    n = len(pts_outline)
    left_v = []
    right_v = []
    for i, (y, z, th_mul) in enumerate(pts_outline):
        t = thickness * th_mul
        left_v.append(bm.verts.new(Vector((-t, y, z))))
        right_v.append(bm.verts.new(Vector((t, y, z))))
    f_l = bm.faces.new(left_v)
    f_r = bm.faces.new(list(reversed(right_v)))
    if uv_layer is not None:
        for l in f_l.loops:
            l[uv_layer].uv = base_uv
        for l in f_r.loops:
            l[uv_layer].uv = base_uv
    for i in range(n):
        inext = (i + 1) % n
        fs = bm.faces.new((left_v[i], right_v[i], right_v[inext], left_v[inext]))
        if uv_layer is not None:
            for l in fs.loops:
                l[uv_layer].uv = base_uv


def build_fish_species(filename, length, max_height, max_width,
                       body_profile_fn, dorsal_fin_pts, tail_fin_pts,
                       pec_fin_spec, tex_params, fin_color,
                       bill_len=0.0, crest_bonus=False):
    """
    Parametric anatomical fish builder.
    Nose faces +Y, tail faces -Y, dorsal +Z, belly -Z.
    Separate Tail_Pivot child node enables real-time wagging animation in OpenGL!
    """
    clear_scene()
    img = gen_fish_tex(filename.replace(".glb", ""), **tex_params)
    mat_body = make_pbr_mat(f"{filename}_Body", (1, 1, 1, 1), metallic=0.38, roughness=0.24, image=img)
    mat_fin = make_pbr_mat(f"{filename}_Fin", (*fin_color, 1.0), metallic=0.22, roughness=0.38)
    mat_eye_white = make_pbr_mat("EyeIris", (0.94, 0.84, 0.34, 1.0), metallic=0.1, roughness=0.12)
    mat_pupil = make_pbr_mat("EyePupil", (0.03, 0.04, 0.06, 1.0), metallic=0.3, roughness=0.05)

    root = bpy.data.objects.new(f"{filename}_Root", None)
    bpy.context.scene.collection.objects.link(root)

    # Body loft: u=0 nose (+length/2) -> u=1 tail base (-length/2)
    bm_body = bmesh.new()
    uv = bm_body.loops.layers.uv.new("UVMap")
    u_steps = 30
    v_segs = 22
    rings = []
    for iu in range(u_steps + 1):
        u = iu / u_steps
        y = (0.5 - u) * length
        h_mul, w_mul, z_off = body_profile_fn(u)
        if crest_bonus and 0.04 < u < 0.25:
            h_mul *= 1.15
        hz = max(0.004, max_height * 0.5 * h_mul)
        wx = max(0.003, max_width * 0.5 * w_mul)
        ring = []
        for iv in range(v_segs):
            # v_ang: 0 at belly (-Z), pi/2 right side (+X), pi dorsal (+Z), 3pi/2 left (-X)
            v_ang = iv / v_segs * math.pi * 2.0
            x = math.sin(v_ang) * wx
            z = -math.cos(v_ang) * hz + z_off * max_height
            # Slight pinched keel ridge on dorsal spine
            if abs(v_ang - math.pi) < 0.35:
                z += hz * 0.05
            # Slight gill bulge around u ~ 0.21
            if 0.17 < u < 0.25:
                x *= 1.0 + 0.08 * math.sin((u - 0.17) / 0.08 * math.pi)
            ring.append(bm_body.verts.new(Vector((x, y, z))))
        rings.append(ring)

    for iu in range(u_steps):
        u0 = iu / u_steps
        u1 = (iu + 1) / u_steps
        for iv in range(v_segs):
            ivn = (iv + 1) % v_segs
            v0 = iv / v_segs
            v1 = (iv + 1) / v_segs
            # Map v so dorsal spine (v_ang=pi) maps near 0.5 in texture
            f = bm_body.faces.new((rings[iu][iv], rings[iu + 1][iv], rings[iu + 1][ivn], rings[iu][ivn]))
            f.loops[0][uv].uv = (u0, v0)
            f.loops[1][uv].uv = (u1, v0)
            f.loops[2][uv].uv = (u1, v1)
            f.loops[3][uv].uv = (u0, v1)

    bm_body.faces.new(list(reversed(rings[0])))
    bm_body.faces.new(rings[-1])

    # Optional marlin spear bill!
    if bill_len > 0.0:
        add_tube_along_points(bm_body,
                              [Vector((0, length * 0.46, max_height * 0.05)),
                               Vector((0, length * 0.50 + bill_len * 0.5, max_height * 0.06)),
                               Vector((0, length * 0.50 + bill_len, max_height * 0.07))],
                              [max_width * 0.22, max_width * 0.09, 0.005], segs=12, uv_layer=uv)

    obj_body = create_mesh_obj("Fish_Body", bm_body, mat_body)
    link_to_parent(obj_body, root)

    # Dorsal, Anal & Pectoral fins
    bm_fin = bmesh.new()
    add_fin_blade(bm_fin, dorsal_fin_pts, thickness=max_width * 0.07)
    # Anal fin
    anal_pts = [
        (-length * 0.14, -max_height * 0.28, 0.8),
        (-length * 0.24, -max_height * 0.48, 0.4),
        (-length * 0.34, -max_height * 0.18, 0.6),
    ]
    add_fin_blade(bm_fin, anal_pts, thickness=max_width * 0.05)

    # Swept pectoral fins (left & right)
    py, pz, plen, pdrop = pec_fin_spec
    for sx in (-1, 1):
        p_pts = [
            Vector((sx * max_width * 0.42, py, pz)),
            Vector((sx * (max_width * 0.42 + plen * 0.55), py - plen * 0.50, pz - pdrop * 0.3)),
            Vector((sx * (max_width * 0.42 + plen * 0.90), py - plen * 0.95, pz - pdrop * 0.85)),
            Vector((sx * max_width * 0.44, py - plen * 0.42, pz - pdrop * 0.65)),
        ]
        vl = [bm_fin.verts.new(p + Vector((0, 0, 0.004))) for p in p_pts]
        vr = [bm_fin.verts.new(p - Vector((0, 0, 0.004))) for p in p_pts]
        bm_fin.faces.new(vl)
        bm_fin.faces.new(list(reversed(vr)))
        for i in range(4):
            inext = (i + 1) % 4
            bm_fin.faces.new((vl[i], vr[i], vr[inext], vl[inext]))

    obj_fins = create_mesh_obj("Fish_Fins", bm_fin, mat_fin)
    link_to_parent(obj_fins, root)

    # Articulated Tail_Pivot at caudal peduncle (-length * 0.48)
    tail_pivot = Vector((0, -length * 0.46, 0))
    bm_tail = bmesh.new()
    # Shift outline into local coords relative to tail_pivot
    local_tail = [(y - tail_pivot.y, z, th) for (y, z, th) in tail_fin_pts]
    add_fin_blade(bm_tail, local_tail, thickness=max_width * 0.07)
    obj_tail = create_mesh_obj("Fish_Tail", bm_tail, mat_fin)
    obj_tail.location = tail_pivot
    link_to_parent(obj_tail, root)

    # Glossy 3D eyes on left & right of head
    ey = length * 0.36
    ez = max_height * 0.14
    ex = max_width * 0.39
    er = max_height * 0.095
    bm_iris = bmesh.new()
    bm_pupil = bmesh.new()
    for sx in (-1, 1):
        bmesh.ops.create_icosphere(bm_iris, subdivisions=2, radius=er,
                                   matrix=Matrix.Translation((sx * ex, ey, ez)))
        bmesh.ops.create_icosphere(bm_pupil, subdivisions=2, radius=er * 0.62,
                                   matrix=Matrix.Translation((sx * (ex + er * 0.42), ey + er * 0.08, ez)))
    obj_iris = create_mesh_obj("Fish_Eyes", bm_iris, mat_eye_white)
    obj_pupil = create_mesh_obj("Fish_Pupils", bm_pupil, mat_pupil)
    link_to_parent(obj_iris, root)
    link_to_parent(obj_pupil, root)

    export_selected_glb(filename, [root, obj_body, obj_fins, obj_tail, obj_iris, obj_pupil])
    render_preview(f"preview_{filename.replace('.glb', '.png')}",
                   (0, 0.0, 0.0), (length * 1.15, length * 0.35, max_height * 0.45), fov_deg=42)


def build_all_fish():
    # 1. Silver Salmon
    def salmon_prof(u):
        h = math.sin(max(0.0, min(1.0, u)) ** 0.78 * math.pi)
        if u > 0.78:
            h = max(h, 0.17)
        w = h * 0.92
        return (h, w, 0.0)

    build_fish_species(
        "fish_salmon.glb", length=0.72, max_height=0.20, max_width=0.11,
        body_profile_fn=salmon_prof,
        dorsal_fin_pts=[
            (0.06, 0.09, 0.9), (-0.01, 0.19, 0.4), (-0.11, 0.14, 0.5), (-0.15, 0.07, 0.8),
        ],
        tail_fin_pts=[
            (-0.32, 0.03, 1.0), (-0.49, 0.14, 0.4), (-0.43, 0.0, 0.5),
            (-0.49, -0.14, 0.4), (-0.32, -0.03, 1.0),
        ],
        pec_fin_spec=(0.14, -0.05, 0.14, 0.06),
        tex_params=dict(
            dorsal_rgb=(0.16, 0.36, 0.46), mid_rgb=(0.76, 0.84, 0.88), belly_rgb=(0.94, 0.90, 0.88),
            spots_rgb=(0.10, 0.18, 0.24), nose_rgb=(0.24, 0.46, 0.50),
        ),
        fin_color=(0.30, 0.46, 0.52),
    )

    # 2. Bluefin Tuna (thick muscular torpedo!)
    def tuna_prof(u):
        h = math.sin(max(0.0, min(1.0, u)) ** 0.70 * math.pi)
        if u < 0.4:
            h *= 1.06
        if u > 0.8:
            h = max(0.14, h)
        return (h, h * 0.95, 0.0)

    build_fish_species(
        "fish_tuna.glb", length=0.95, max_height=0.32, max_width=0.22,
        body_profile_fn=tuna_prof,
        dorsal_fin_pts=[
            (0.12, 0.15, 0.9), (0.04, 0.30, 0.4), (-0.06, 0.21, 0.5),
            (-0.14, 0.28, 0.4), (-0.23, 0.12, 0.8),
        ],
        tail_fin_pts=[
            (-0.43, 0.03, 1.0), (-0.61, 0.24, 0.35), (-0.51, 0.0, 0.5),
            (-0.61, -0.24, 0.35), (-0.43, -0.03, 1.0),
        ],
        pec_fin_spec=(0.18, -0.04, 0.24, 0.08),
        tex_params=dict(
            dorsal_rgb=(0.06, 0.16, 0.42), mid_rgb=(0.34, 0.56, 0.78), belly_rgb=(0.92, 0.95, 0.98),
            stripe_rgb=(0.04, 0.10, 0.26), stripe_freq=10, stripe_strength=0.45,
        ),
        fin_color=(0.88, 0.72, 0.16),
    )

    # 3. Golden Mahi-Mahi (Dorado)
    def dorado_prof(u):
        # Iconic steep blunt dolphin forehead tapering gracefully to slender tail
        if u < 0.12:
            h = (u / 0.12) ** 0.38
        else:
            h = (1.0 - (u - 0.12) / 0.88) ** 0.82
        h = max(0.11, h)
        w = h * 0.78
        return (h, w, 0.04 * (1.0 - u))

    build_fish_species(
        "fish_dorado.glb", length=0.88, max_height=0.28, max_width=0.11,
        body_profile_fn=dorado_prof, crest_bonus=True,
        dorsal_fin_pts=[
            (0.32, 0.16, 0.8), (0.20, 0.24, 0.4), (-0.05, 0.22, 0.4),
            (-0.28, 0.14, 0.5), (-0.36, 0.06, 0.7),
        ],
        tail_fin_pts=[
            (-0.40, 0.03, 1.0), (-0.59, 0.20, 0.35), (-0.49, 0.0, 0.45),
            (-0.59, -0.20, 0.35), (-0.40, -0.03, 1.0),
        ],
        pec_fin_spec=(0.18, -0.04, 0.22, 0.06),
        tex_params=dict(
            dorsal_rgb=(0.06, 0.62, 0.58), mid_rgb=(0.94, 0.78, 0.16), belly_rgb=(0.98, 0.94, 0.54),
            spots_rgb=(0.08, 0.56, 0.88), nose_rgb=(0.08, 0.72, 0.66),
        ),
        fin_color=(0.14, 0.64, 0.82),
    )

    # 4. Royal Blue Marlin (legendary trophy catch!)
    def marlin_prof(u):
        h = math.sin(max(0.0, min(1.0, u)) ** 0.66 * math.pi)
        h = max(0.10, h)
        return (h, h * 0.82, 0.0)

    build_fish_species(
        "fish_marlin.glb", length=1.40, max_height=0.34, max_width=0.18,
        body_profile_fn=marlin_prof, bill_len=0.46,
        dorsal_fin_pts=[
            (0.42, 0.14, 0.9), (0.34, 0.48, 0.35), (0.14, 0.36, 0.38),
            (-0.18, 0.20, 0.45), (-0.48, 0.08, 0.7),
        ],
        tail_fin_pts=[
            (-0.64, 0.04, 1.0), (-0.92, 0.38, 0.32), (-0.76, 0.0, 0.5),
            (-0.92, -0.38, 0.32), (-0.64, -0.04, 1.0),
        ],
        pec_fin_spec=(0.30, -0.06, 0.32, 0.12),
        tex_params=dict(
            dorsal_rgb=(0.04, 0.14, 0.52), mid_rgb=(0.18, 0.48, 0.86), belly_rgb=(0.90, 0.95, 0.99),
            stripe_rgb=(0.38, 0.88, 1.00), stripe_freq=14, stripe_strength=0.68,
        ),
        fin_color=(0.08, 0.24, 0.68),
    )

    # 5. Red Snapper (compact coral reef beauty)
    def snapper_prof(u):
        h = math.sin(max(0.0, min(1.0, u)) ** 0.74 * math.pi)
        h = max(0.18, h)
        return (h, h * 0.72, 0.0)

    build_fish_species(
        "fish_snapper.glb", length=0.52, max_height=0.22, max_width=0.10,
        body_profile_fn=snapper_prof,
        dorsal_fin_pts=[
            (0.09, 0.09, 0.8), (0.01, 0.18, 0.4), (-0.11, 0.14, 0.45), (-0.16, 0.07, 0.75),
        ],
        tail_fin_pts=[
            (-0.23, 0.03, 1.0), (-0.35, 0.11, 0.4), (-0.30, 0.0, 0.5),
            (-0.35, -0.11, 0.4), (-0.23, -0.03, 1.0),
        ],
        pec_fin_spec=(0.09, -0.04, 0.11, 0.05),
        tex_params=dict(
            dorsal_rgb=(0.82, 0.18, 0.16), mid_rgb=(0.94, 0.42, 0.34), belly_rgb=(0.99, 0.86, 0.82),
            spots_rgb=(0.98, 0.74, 0.30),
        ),
        fin_color=(0.90, 0.24, 0.18),
    )


# ---------------------------------------------------------------------------
# 5. Weathered Wooden Pier & Angler Props (wooden_pier.glb)
# ---------------------------------------------------------------------------

def build_wooden_pier():
    clear_scene()
    wood_img = gen_wood_tex()
    mat_wood = make_pbr_mat("PierWood", (0.58, 0.42, 0.28, 1.0), metallic=0.0, roughness=0.84, image=wood_img)
    mat_piling = make_pbr_mat("WetPiling", (0.28, 0.21, 0.15, 1.0), metallic=0.0, roughness=0.90, image=wood_img)
    mat_rope = make_pbr_mat("HempRope", (0.72, 0.60, 0.38, 1.0), metallic=0.0, roughness=0.94)
    mat_bucket = make_pbr_mat("GalvSteel", (0.64, 0.68, 0.72, 1.0), metallic=0.82, roughness=0.35)
    mat_tackle_red = make_pbr_mat("TackleRed", (0.76, 0.16, 0.14, 1.0), metallic=0.08, roughness=0.36)
    mat_tackle_cream = make_pbr_mat("TackleCream", (0.92, 0.88, 0.78, 1.0), metallic=0.05, roughness=0.40)
    mat_brass = make_pbr_mat("LanternBrass", (0.74, 0.56, 0.24, 1.0), metallic=0.88, roughness=0.30)
    mat_lantern_glow = make_pbr_mat("LanternGlow", (1.0, 0.78, 0.34, 1.0), metallic=0.0, roughness=0.1,
                                    emission_color=(1.0, 0.74, 0.28), emission_strength=3.5)

    root = bpy.data.objects.new("Pier_Root", None)
    bpy.context.scene.collection.objects.link(root)

    bm_planks = bmesh.new()
    uv = bm_planks.loops.layers.uv.new("UVMap")
    # 18 weathered transverse oak planks from y = -2.4 to +1.85
    for i in range(18):
        py = -2.35 + i * 0.245
        jit = math.sin(i * 3.7) * 0.008
        add_uv_box(bm_planks, (0.0, py, -0.04 + jit), (4.6, 0.225, 0.075),
                   uv_layer=uv, bevel_w=0.008)
    # Longitudinal support beams beneath
    for bx in (-1.9, 0.0, 1.9):
        add_uv_box(bm_planks, (bx, -0.25, -0.18), (0.24, 4.4, 0.22), uv_layer=uv)
    # Low side curb rails (keep front open for fishing!)
    for sx in (-2.22, 2.22):
        add_uv_box(bm_planks, (sx, -0.25, 0.06), (0.14, 4.3, 0.14), uv_layer=uv, bevel_w=0.01)
    # Lantern timber post on front-right corner
    add_uv_box(bm_planks, (1.82, 1.56, 0.92), (0.15, 0.15, 1.92), uv_layer=uv, bevel_w=0.012)
    add_uv_box(bm_planks, (1.62, 1.56, 1.78), (0.50, 0.10, 0.10), uv_layer=uv, bevel_w=0.01)
    bm_planks.normal_update()
    for f in bm_planks.faces:
        n = f.normal
        for l in f.loops:
            co = l.vert.co
            if abs(n.z) > 0.5:
                l[uv].uv = (co.x * 0.45 + 0.5, co.y * 0.45 + 0.5)
            elif abs(n.x) > 0.5:
                l[uv].uv = (co.y * 0.45 + 0.5, co.z * 0.45 + 0.5)
            else:
                l[uv].uv = (co.x * 0.45 + 0.5, co.z * 0.45 + 0.5)
    obj_deck = create_mesh_obj("Pier_Deck", bm_planks, mat_wood, smooth=False)
    link_to_parent(obj_deck, root)

    # Heavy timber pilings & bollards
    bm_pilings = bmesh.new()
    uv_p = bm_pilings.loops.layers.uv.new("UVMap")
    for px in (-2.02, 2.02):
        for py in (-2.0, -0.2, 1.58):
            top_z = 0.68 if py == 1.58 else 0.56
            if px > 0 and py == 1.58:
                top_z = 0.72
            add_tube_along_points(bm_pilings,
                                  [Vector((px, py, -4.5)), Vector((px, py, top_z))],
                                  [0.19, 0.175], segs=16, uv_layer=uv_p)
    obj_pilings = create_mesh_obj("Pier_Pilings", bm_pilings, mat_piling)
    link_to_parent(obj_pilings, root)

    # Coiled nautical rope near front-left piling
    bm_rope = bmesh.new()
    rope_pts = []
    for i in range(90):
        t = i / 89.0
        ang = t * math.pi * 2.0 * 4.5
        rad = 0.16 + t * 0.18
        rope_pts.append(Vector((-1.32 + math.cos(ang) * rad, 1.25 + math.sin(ang) * rad, 0.02 + (1.0 - t) * 0.025)))
    add_tube_along_points(bm_rope, rope_pts, [0.022] * len(rope_pts), segs=8)
    # Also wrap rope around left front bollard
    for k in range(3):
        add_torus(bm_rope, Vector((-2.02, 1.58, 0.25 + k * 0.05)), Vector((0, 0, 1)), 0.195, 0.024, maj_segs=18, min_segs=8)
    obj_rope = create_mesh_obj("Pier_Rope", bm_rope, mat_rope)
    link_to_parent(obj_rope, root)

    # Galvanized Fishing Bucket on left
    bm_bucket = bmesh.new()
    add_tube_along_points(bm_bucket,
                          [Vector((-1.15, 0.78, 0.00)), Vector((-1.15, 0.78, 0.34))],
                          [0.135, 0.175], segs=20)
    add_torus(bm_bucket, Vector((-1.15, 0.78, 0.34)), Vector((0, 0, 1)), 0.175, 0.012, maj_segs=20, min_segs=8)
    obj_bucket = create_mesh_obj("Pier_Bucket", bm_bucket, mat_bucket)
    link_to_parent(obj_bucket, root)

    # Tackle Box on right
    bm_t1 = bmesh.new()
    add_uv_box(bm_t1, (1.18, 0.92, 0.12), (0.48, 0.26, 0.22), rot_euler=(0, 0, -0.35), bevel_w=0.015)
    obj_t1 = create_mesh_obj("TackleBox_Base", bm_t1, mat_tackle_red)
    link_to_parent(obj_t1, root)

    bm_t2 = bmesh.new()
    add_uv_box(bm_t2, (1.18, 0.92, 0.24), (0.50, 0.28, 0.06), rot_euler=(0, 0, -0.35), bevel_w=0.012)
    obj_t2 = create_mesh_obj("TackleBox_Lid", bm_t2, mat_tackle_cream)
    link_to_parent(obj_t2, root)

    # Brass coastal lantern hanging on right post
    bm_lat = bmesh.new()
    add_tube_along_points(bm_lat, [Vector((1.42, 1.56, 1.74)), Vector((1.42, 1.56, 1.62))], [0.008, 0.008], segs=8)
    add_tube_along_points(bm_lat, [Vector((1.42, 1.56, 1.56)), Vector((1.42, 1.56, 1.63))], [0.13, 0.04], segs=12)
    add_tube_along_points(bm_lat, [Vector((1.42, 1.56, 1.24)), Vector((1.42, 1.56, 1.32))], [0.09, 0.11], segs=12)
    obj_lat = create_mesh_obj("Lantern_Frame", bm_lat, mat_brass)
    link_to_parent(obj_lat, root)

    bm_lg = bmesh.new()
    add_tube_along_points(bm_lg, [Vector((1.42, 1.56, 1.32)), Vector((1.42, 1.56, 1.56))], [0.085, 0.092], segs=12)
    obj_lg = create_mesh_obj("Lantern_Glass", bm_lg, mat_lantern_glow)
    link_to_parent(obj_lg, root)

    export_selected_glb("wooden_pier.glb",
                        [root, obj_deck, obj_pilings, obj_rope, obj_bucket, obj_t1, obj_t2, obj_lat, obj_lg])
    render_preview("preview_pier.png", (0.0, 0.8, 0.35), (0.0, -3.2, 2.2), fov_deg=55)


# ---------------------------------------------------------------------------
# 6. Island & Lighthouse (island_lighthouse.glb), Buoy & Seagull
# ---------------------------------------------------------------------------

def build_island_lighthouse():
    clear_scene()
    lh_img = gen_lighthouse_tex()
    mat_rock = make_pbr_mat("BasaltRock", (0.36, 0.35, 0.34, 1.0), metallic=0.0, roughness=0.92)
    mat_grass = make_pbr_mat("CoastalGrass", (0.24, 0.44, 0.24, 1.0), metallic=0.0, roughness=0.86)
    mat_pine = make_pbr_mat("PineFoliage", (0.12, 0.30, 0.18, 1.0), metallic=0.0, roughness=0.88)
    mat_tower = make_pbr_mat("LighthouseStripes", (1, 1, 1, 1), metallic=0.05, roughness=0.45, image=lh_img)
    mat_roof = make_pbr_mat("LighthouseRoof", (0.76, 0.16, 0.14, 1.0), metallic=0.25, roughness=0.35)
    mat_beacon = make_pbr_mat("BeaconGlow", (1.0, 0.94, 0.70, 1.0), metallic=0.0, roughness=0.08,
                              emission_color=(1.0, 0.92, 0.62), emission_strength=4.5)

    root = bpy.data.objects.new("Island_Root", None)
    bpy.context.scene.collection.objects.link(root)

    # Sculpted island rock mound
    bm_rock = bmesh.new()
    segs = 32
    rings = []
    for ir in range(8):
        t = ir / 7.0
        r_base = 24.0 * (1.0 - t * 0.68)
        z = -2.0 + t * 11.5
        ring = []
        for s in range(segs):
            a = s / segs * math.pi * 2.0
            noise = 1.0 + 0.18 * math.sin(a * 3.0 + t * 2.0) + 0.10 * math.cos(a * 5.0 - t * 3.0)
            rx = math.cos(a) * r_base * noise * 1.35
            ry = math.sin(a) * r_base * noise * 0.85
            ring.append(bm_rock.verts.new(Vector((rx, ry, z))))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm_rock.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
    bm_rock.faces.new(rings[-1])
    obj_rock = create_mesh_obj("Island_Rock", bm_rock, mat_rock)
    link_to_parent(obj_rock, root)

    # Green grassy crest cap
    bm_grass = bmesh.new()
    bmesh.ops.create_icosphere(bm_grass, subdivisions=3, radius=11.0,
                               matrix=Matrix.Translation((-2.0, 0.0, 7.6)) @ Matrix.Diagonal((1.6, 0.9, 0.35, 1.0)))
    obj_grass = create_mesh_obj("Island_Grass", bm_grass, mat_grass)
    link_to_parent(obj_grass, root)

    # Stylized coastal pines
    bm_pines = bmesh.new()
    for px, py, pz, sc in [(-11, -1, 8.8, 1.2), (-8, 2.2, 9.2, 1.0), (-5.5, -2.5, 9.0, 0.95),
                           (7.5, 1.5, 8.6, 1.1), (10.5, -1.8, 8.4, 0.9), (-13.5, 1.5, 8.0, 0.85)]:
        add_tube_along_points(bm_pines, [Vector((px, py, pz)), Vector((px, py, pz + 4.8 * sc))],
                              [1.9 * sc, 0.05], segs=8)
        add_tube_along_points(bm_pines, [Vector((px, py, pz + 2.2 * sc)), Vector((px, py, pz + 6.8 * sc))],
                              [1.4 * sc, 0.05], segs=8)
    obj_pines = create_mesh_obj("Island_Pines", bm_pines, mat_pine)
    link_to_parent(obj_pines, root)

    # Lighthouse tower
    bm_tw = bmesh.new()
    uv = bm_tw.loops.layers.uv.new("UVMap")
    add_tube_along_points(bm_tw,
                          [Vector((2.0, 0.0, 9.0)), Vector((2.0, 0.0, 26.5))],
                          [3.2, 2.1], segs=24, uv_layer=uv)
    # Remap UV so stripes run horizontally along Z
    for f in bm_tw.faces:
        for l in f.loops:
            z = l.vert.co.z
            l[uv].uv = (0.5, (z - 9.0) / 17.5)
    obj_tw = create_mesh_obj("Lighthouse_Tower", bm_tw, mat_tower)
    link_to_parent(obj_tw, root)

    # Lantern gallery & dome roof
    bm_roof = bmesh.new()
    add_tube_along_points(bm_roof, [Vector((2.0, 0.0, 26.3)), Vector((2.0, 0.0, 27.1))], [2.75, 2.75], segs=24)
    add_tube_along_points(bm_roof, [Vector((2.0, 0.0, 29.5)), Vector((2.0, 0.0, 32.0))], [2.45, 0.12], segs=24)
    obj_roof = create_mesh_obj("Lighthouse_Roof", bm_roof, mat_roof)
    link_to_parent(obj_roof, root)

    bm_bc = bmesh.new()
    add_tube_along_points(bm_bc, [Vector((2.0, 0.0, 27.1)), Vector((2.0, 0.0, 29.5))], [1.85, 1.85], segs=20)
    obj_bc = create_mesh_obj("Lighthouse_Beacon", bm_bc, mat_beacon)
    link_to_parent(obj_bc, root)

    export_selected_glb("island_lighthouse.glb",
                        [root, obj_rock, obj_grass, obj_pines, obj_tw, obj_roof, obj_bc])
    render_preview("preview_island.png", (0, 0, 12), (0, -68, 22), fov_deg=45)


def build_buoy():
    clear_scene()
    mat_red = make_pbr_mat("BuoyRed", (0.86, 0.16, 0.12, 1.0), metallic=0.25, roughness=0.40)
    mat_white = make_pbr_mat("BuoyWhite", (0.94, 0.94, 0.90, 1.0), metallic=0.1, roughness=0.45)
    mat_beacon = make_pbr_mat("BuoyGlow", (1.0, 0.72, 0.18, 1.0), metallic=0.0, roughness=0.1,
                              emission_color=(1.0, 0.72, 0.18), emission_strength=3.5)

    root = bpy.data.objects.new("Buoy_Root", None)
    bpy.context.scene.collection.objects.link(root)

    bm_base = bmesh.new()
    add_tube_along_points(bm_base, [Vector((0, 0, -0.65)), Vector((0, 0, 0.0)), Vector((0, 0, 0.55))],
                          [0.52, 0.68, 0.58], segs=18)
    for k in range(4):
        a = k * math.pi * 0.5
        add_tube_along_points(bm_base,
                              [Vector((math.cos(a) * 0.45, math.sin(a) * 0.45, 0.55)),
                               Vector((math.cos(a) * 0.16, math.sin(a) * 0.16, 1.85))],
                              [0.045, 0.035], segs=8)
    obj_base = create_mesh_obj("Buoy_Body", bm_base, mat_red)
    link_to_parent(obj_base, root)

    bm_w = bmesh.new()
    add_tube_along_points(bm_w, [Vector((0, 0, 0.18)), Vector((0, 0, 0.36))], [0.64, 0.62], segs=18)
    obj_w = create_mesh_obj("Buoy_Stripe", bm_w, mat_white)
    link_to_parent(obj_w, root)

    bm_g = bmesh.new()
    bmesh.ops.create_icosphere(bm_g, subdivisions=2, radius=0.16, matrix=Matrix.Translation((0, 0, 1.98)))
    obj_g = create_mesh_obj("Buoy_Light", bm_g, mat_beacon)
    link_to_parent(obj_g, root)

    export_selected_glb("buoy.glb", [root, obj_base, obj_w, obj_g])


def build_seagull():
    clear_scene()
    mat_white = make_pbr_mat("GullWhite", (0.95, 0.96, 0.98, 1.0), metallic=0.0, roughness=0.65)
    mat_grey = make_pbr_mat("GullGrey", (0.62, 0.68, 0.74, 1.0), metallic=0.0, roughness=0.70)
    mat_beak = make_pbr_mat("GullBeak", (0.95, 0.72, 0.14, 1.0), metallic=0.0, roughness=0.40)

    root = bpy.data.objects.new("Seagull_Root", None)
    bpy.context.scene.collection.objects.link(root)

    bm_body = bmesh.new()
    add_tube_along_points(bm_body,
                          [Vector((0, -0.35, 0.0)), Vector((0, -0.10, 0.02)),
                           Vector((0, 0.16, 0.04)), Vector((0, 0.32, 0.07))],
                          [0.03, 0.085, 0.095, 0.055], segs=14)
    obj_body = create_mesh_obj("Gull_Body", bm_body, mat_white)
    link_to_parent(obj_body, root)

    bm_bk = bmesh.new()
    add_tube_along_points(bm_bk, [Vector((0, 0.34, 0.07)), Vector((0, 0.48, 0.055))], [0.028, 0.004], segs=8)
    obj_bk = create_mesh_obj("Gull_Beak", bm_bk, mat_beak)
    link_to_parent(obj_bk, root)

    wing_objs = []
    for sx, name in [(-1, "Wing_L"), (1, "Wing_R")]:
        bm_w = bmesh.new()
        pts = [
            Vector((0.0, 0.12, 0.0)),
            Vector((sx * 0.48, 0.08, 0.12)),
            Vector((sx * 0.96, -0.16, -0.02)),
            Vector((sx * 0.46, -0.14, 0.06)),
            Vector((0.0, -0.16, -0.02)),
        ]
        vt = [bm_w.verts.new(p + Vector((0, 0, 0.018))) for p in pts]
        vb = [bm_w.verts.new(p - Vector((0, 0, 0.012))) for p in pts]
        bm_w.faces.new(vt)
        bm_w.faces.new(list(reversed(vb)))
        for i in range(len(pts)):
            inext = (i + 1) % len(pts)
            bm_w.faces.new((vt[i], vb[i], vb[inext], vt[inext]))
        obj_w = create_mesh_obj(name, bm_w, mat_grey)
        obj_w.location = Vector((sx * 0.06, 0.04, 0.06))
        link_to_parent(obj_w, root)
        wing_objs.append(obj_w)

    export_selected_glb("seagull.glb", [root, obj_body, obj_bk, *wing_objs])


def main():
    print("=== SeaVR Fishing: Generating Blender 3D Assets ===")
    build_fishing_rod()
    build_vr_hand("right")
    build_vr_hand("left")
    build_bobber()
    build_all_fish()
    build_wooden_pier()
    build_island_lighthouse()
    build_buoy()
    build_seagull()
    print("=== ALL BLENDER ASSETS EXPORTED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
