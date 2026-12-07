import bpy
import math
from mathutils import Vector

TEMPLATE = "/Users/sam/Desktop/projects/brain2motion/scripts/arm_rig_template.blend"


def mat(name, rgba, rough=0.4, metal=0.0, coat=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgba
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
    return m


def box(name, center, size, material, bevel=0.012):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    o = bpy.context.object
    o.name = name
    o.scale = (size[0], size[1], size[2])
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        bv = o.modifiers.new("Bevel", "BEVEL")
        bv.width = bevel
        bv.segments = 3
        bpy.ops.object.modifier_apply(modifier="Bevel")
    o.data.materials.append(material)
    for p in o.data.polygons:
        p.use_smooth = True
    return o


for o in list(bpy.data.objects):
    if o.name.startswith(("Desk", "Backdrop", "Focus")):
        bpy.data.objects.remove(o, do_unlink=True)

human = bpy.data.objects["Human"]
human.data.materials.clear()
human.data.materials.append(mat("Robot", (0.66, 0.67, 0.70, 1.0), rough=0.28, metal=0.05, coat=0.4))

desk_mat = mat("Desk", (0.055, 0.060, 0.070, 1.0), rough=0.55)
edge_mat = mat("DeskEdge", (0.035, 0.038, 0.045, 1.0), rough=0.60)

box("DeskTop", (0.0, -0.41, 0.735), (1.34, 0.62, 0.05), desk_mat, 0.018)
box("DeskPanelL", (0.58, -0.41, 0.355), (0.05, 0.58, 0.71), edge_mat, 0.006)
box("DeskPanelR", (-0.58, -0.41, 0.355), (0.05, 0.58, 0.71), edge_mat, 0.006)

floor = bpy.data.objects.get("Floor")
if floor:
    floor.data.materials.clear()
    floor.data.materials.append(mat("Floor", (0.085, 0.09, 0.10, 1.0), rough=0.65))

bpy.ops.mesh.primitive_plane_add(size=9, location=(0, 2.2, 0))
back = bpy.context.object
back.name = "Backdrop"
back.rotation_euler = (math.radians(90), 0, 0)
back.data.materials.append(mat("Backdrop", (0.055, 0.06, 0.07, 1.0), rough=0.8))

for name, loc, energy, size, rot in (
    ("Key", (1.5, -1.9, 2.1), 260, 1.8, (46, 0, 32)),
    ("Fill", (-1.9, -1.3, 1.4), 80, 2.6, (72, 0, -52)),
    ("Rim", (0.4, 1.9, 1.9), 240, 1.4, (112, 0, 172)),
):
    light = bpy.data.objects.get(name)
    if light is None:
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.name = name
    light.location = loc
    light.data.energy = energy
    light.data.size = size
    light.rotation_euler = tuple(math.radians(v) for v in rot)

target = bpy.data.objects.get("CamTarget")
target.location = (0.0, -0.10, 1.09)

cam = bpy.data.objects["Camera"]
cam.location = (1.02, -1.72, 1.38)
cam.data.lens = 52

bpy.ops.object.empty_add(location=(0.0, -0.30, 1.02))
focus = bpy.context.object
focus.name = "Focus"

cam.data.dof.use_dof = True
cam.data.dof.focus_object = focus
cam.data.dof.aperture_fstop = 2.4
cam.data.dof.aperture_blades = 7

scene = bpy.context.scene
scene.render.resolution_x = 900
scene.render.resolution_y = 1126
scene.eevee.taa_render_samples = 48
scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = -0.2

bpy.ops.wm.save_as_mainfile(filepath=TEMPLATE)
print("TEMPLATE", [o.name for o in bpy.data.objects])
print("OBJECTS", len(bpy.data.objects), "materials", len(bpy.data.materials))
