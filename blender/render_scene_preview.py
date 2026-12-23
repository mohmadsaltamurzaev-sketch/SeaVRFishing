"""
Assemble exported SeaVR Fishing GLB assets inside Blender to verify
exact proportions, placement, colors, and render a hero VR diorama shot.
"""
import math
import os
import bpy
import bmesh
from mathutils import Vector, Euler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLB_DIR = os.path.join(ROOT, "app", "src", "main", "assets", "models")
OUT_PNG = os.path.join(ROOT, "blender", "renders", "scene_diorama.png")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def import_glb(filename, loc=(0, 0, 0), rot_deg=(0, 0, 0), scale=1.0):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(GLB_DIR, filename))
    new_objs = [o for o in bpy.data.objects if o not in before]
    roots = [o for o in new_objs if o.parent is None]
    for r in roots:
        r.location = Vector(loc)
        r.rotation_euler = Euler([math.radians(a) for a in rot_deg])
        r.scale = Vector((scale, scale, scale))
    return roots

# Note: Blender world is Z-up, +Y forward toward sea
import_glb("wooden_pier.glb", (0, 0, 0))
import_glb("island_lighthouse.glb", (-16, 48, -0.8), (0, 0, -22), 0.72)
import_glb("buoy.glb", (-7, 14, -0.85))
import_glb("buoy.glb", (9, 18, -0.85))
import_glb("seagull.glb", (-5, 16, 5.2), (0, 12, -30), 1.3)
import_glb("seagull.glb", (6, 20, 6.2), (0, -8, 120), 1.3)

# Fishing rod + hands held from angler POV
import_glb("fishing_rod.glb", (0.28, 0.72, 1.32), (24, 0, 6))
import_glb("vr_hand_right.glb", (0.29, 0.68, 1.30), (30, -78, 6))
import_glb("vr_hand_left.glb", (0.19, 0.80, 1.18), (18, 68, 0))

# Bobber + leaping marlin & dorado
import_glb("bobber.glb", (0.8, 7.5, -0.78), (0, 10, 0), 1.8)
import_glb("fish_marlin.glb", (-2.6, 10.5, 0.65), (32, 0, -68), 1.35)
import_glb("fish_dorado.glb", (3.2, 8.8, 0.15), (18, 0, 72), 1.25)
import_glb("fish_tuna.glb", (1.6, 12.2, -0.35), (8, 0, -110), 1.15)

# Stylized ocean plane
bm = bmesh.new()
bmesh.ops.create_grid(bm, x_segments=64, y_segments=64, size=70)
for v in bm.verts:
    v.co.y += 32.0
    v.co.z = -0.85 + 0.16 * math.sin(v.co.x * 0.25 + v.co.y * 0.18) + 0.10 * math.cos(v.co.x * 0.42 - v.co.y * 0.31)
mesh = bpy.data.meshes.new("Ocean")
bm.to_mesh(mesh)
bm.free()
ocean = bpy.data.objects.new("Ocean", mesh)
scene.collection.objects.link(ocean)
ocean.data.polygons.foreach_set("use_smooth", [True] * len(ocean.data.polygons))
mat_sea = bpy.data.materials.new("SeaMat")
mat_sea.diffuse_color = (0.06, 0.30, 0.46, 1.0)
ocean.data.materials.append(mat_sea)

# Render crisp angled VR diorama view
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.display.shading.light = 'STUDIO'
scene.display.shading.studio_light = 'outdoor.sl'
scene.display.shading.color_type = 'MATERIAL'
scene.display.shading.show_specular_highlight = True
scene.display.shading.show_cavity = True
scene.view_settings.view_transform = 'Standard'
world = bpy.data.worlds.new("Sky")
world.color = (0.86, 0.56, 0.38)
scene.world = world

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens_unit = 'FOV'
cam_data.angle = math.radians(66)
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
cam.location = Vector((-0.05, -0.55, 1.72))
direction = Vector((0.0, 9.0, 0.65)) - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

scene.render.filepath = OUT_PNG
bpy.ops.render.render(write_still=True)
print(f"[DIORAMA] Saved {OUT_PNG}")
