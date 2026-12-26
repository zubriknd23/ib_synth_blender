import math
import os
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for item in list(block):
            if item.users == 0:
                block.remove(item)

def make_pbr_material(
    name,
    base_color,
    metallic=0.0,
    roughness=0.5,
    noise_scale=0.0,
    bump_strength=0.0,
    secondary_color=None,
    emission_color=None,
    emission_strength=0.0,
):
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return mat

    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness

    if emission_color is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength

    if noise_scale > 0.0 and (bump_strength > 0.0 or secondary_color is not None):
        tex_coord = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.6
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

        if bump_strength > 0.0:
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = bump_strength
            bump.inputs["Distance"].default_value = 0.004
            links.new(noise.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        if secondary_color is not None:
            ramp = nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.35
            ramp.color_ramp.elements[0].color = (*base_color, 1.0)
            ramp.color_ramp.elements[1].position = 0.68
            ramp.color_ramp.elements[1].color = (*secondary_color, 1.0)
            links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
            links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    return mat

def set_smooth(obj, smooth=True):
    mesh = obj.data
    if hasattr(mesh, "polygons") and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))
        mesh.update()

def add_box(
    name,
    size,
    location=(0, 0, 0),
    rotation=(0, 0, 0),
    material=None,
    bevel_width=0.0,
    bevel_segments=3,
):
    bm = bmesh.new()
    mat_scale = (
        Matrix.Scale(size[0], 4, (1, 0, 0))
        @ Matrix.Scale(size[1], 4, (0, 1, 0))
        @ Matrix.Scale(size[2], 4, (0, 0, 1))
    )
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat_scale)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation), "XYZ")
    if material is not None:
        obj.data.materials.append(material)

    if bevel_width > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = bevel_segments
        mod.limit_method = "ANGLE"
        set_smooth(obj, True)

    return obj

def add_cylinder(
    name,
    radius1,
    radius2,
    depth,
    location=(0, 0, 0),
    rotation=(0, 0, 0),
    segments=28,
    material=None,
    bevel_width=0.0,
):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation), "XYZ")
    if material is not None:
        obj.data.materials.append(material)
    set_smooth(obj, True)

    if bevel_width > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = 2
        mod.limit_method = "ANGLE"
    return obj

def add_sphere(name, radius, scale=(1, 1, 1), location=(0, 0, 0), rotation=(0, 0, 0), material=None):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=radius)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.scale = Vector(scale)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation), "XYZ")
    if material is not None:
        obj.data.materials.append(material)
    set_smooth(obj, True)
    return obj

def add_hemisphere(name, radius, location=(0, 0, 0), rotation=(0, 0, 0), material=None):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=18, radius=radius)
    to_del = [v for v in bm.verts if v.co.z < -1e-5]
    bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation), "XYZ")
    if material is not None:
        obj.data.materials.append(material)
    set_smooth(obj, True)
    return obj

def ground_and_center(objs, extra_rotation_deg=None):
    bpy.context.view_layer.update()
    if extra_rotation_deg is not None:
        rot_mat = Euler(tuple(math.radians(a) for a in extra_rotation_deg), "XYZ").to_matrix().to_4x4()
        for o in objs:
            o.matrix_world = rot_mat @ o.matrix_world
        bpy.context.view_layer.update()

    coords = []
    for o in objs:
        if o.type == "MESH":
            for c in o.bound_box:
                coords.append(o.matrix_world @ Vector(c))
    if not coords:
        return

    cx = 0.5 * (min(v.x for v in coords) + max(v.x for v in coords))
    cy = 0.5 * (min(v.y for v in coords) + max(v.y for v in coords))
    min_z = min(v.z for v in coords)
    shift = Vector((-cx, -cy, -min_z))
    for o in objs:
        o.location += shift
    bpy.context.view_layer.update()

def export_glb(objs, category, filename, extra_rotation_deg=None):
    ground_and_center(objs, extra_rotation_deg=extra_rotation_deg)
    out_dir = os.path.join(ASSETS_DIR, category)
    os.makedirs(out_dir, exist_ok=True)
    filepath = os.path.join(out_dir, filename)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        if obj and obj.name in bpy.data.objects:
            obj.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )
    print(f"[ASSET OK] {filepath}")

def _build_usba_plug(origin_x, z_center, metal_mat, tongue_mat, gold_mat, hole_mat):
    parts = []
    plug_len, plug_w, plug_h, wall = 0.0125, 0.012, 0.0045, 0.00055
    cx = origin_x + plug_len * 0.5

    parts.append(add_box("USB_Top", (plug_len, plug_w, wall), (cx, 0, z_center + plug_h * 0.5 - wall * 0.5), material=metal_mat, bevel_width=0.0002))
    parts.append(add_box("USB_Bot", (plug_len, plug_w, wall), (cx, 0, z_center - plug_h * 0.5 + wall * 0.5), material=metal_mat, bevel_width=0.0002))
    parts.append(add_box("USB_SideL", (plug_len, wall, plug_h), (cx, plug_w * 0.5 - wall * 0.5, z_center), material=metal_mat, bevel_width=0.0002))
    parts.append(add_box("USB_SideR", (plug_len, wall, plug_h), (cx, -plug_w * 0.5 + wall * 0.5, z_center), material=metal_mat, bevel_width=0.0002))
    parts.append(add_box("USB_Tongue", (plug_len * 0.92, plug_w - 0.0014, 0.0016), (cx - 0.0003, 0, z_center - 0.0007), material=tongue_mat))

    for y_off in (-0.0036, -0.0012, 0.0012, 0.0036):
        parts.append(add_box("USB_Pin", (plug_len * 0.72, 0.0011, 0.0003), (cx + 0.0005, y_off, z_center + 0.0002), material=gold_mat))

    for y_off in (-0.0031, 0.0031):
        parts.append(add_box("USB_HoleT", (0.0024, 0.0022, 0.0002), (cx + 0.0015, y_off, z_center + plug_h * 0.5 + 0.00005), material=hole_mat))
        parts.append(add_box("USB_HoleB", (0.0024, 0.0022, 0.0002), (cx + 0.0015, y_off, z_center - plug_h * 0.5 - 0.00005), material=hole_mat))

    return parts

def generate_usb_assets():
    clear_scene()
    body_mat = make_pbr_material("Plastic_Dark", (0.05, 0.055, 0.065), metallic=0.05, roughness=0.38, noise_scale=240, bump_strength=0.06)
    accent_mat = make_pbr_material("Plastic_Red", (0.60, 0.04, 0.04), roughness=0.32)
    metal_mat = make_pbr_material("Steel_USB", (0.82, 0.84, 0.86), metallic=0.95, roughness=0.22, noise_scale=180, bump_strength=0.03)
    tongue_mat = make_pbr_material("Tongue_USB3", (0.05, 0.25, 0.72), roughness=0.4)
    gold_mat = make_pbr_material("Gold_Pins", (0.90, 0.70, 0.22), metallic=0.98, roughness=0.18)
    hole_mat = make_pbr_material("Dark_Recess", (0.015, 0.015, 0.018), roughness=0.9)

    objs = [
        add_box("Body_Main", (0.046, 0.019, 0.0085), (0.0, 0.0, 0.00425), material=body_mat, bevel_width=0.0018, bevel_segments=4),
        add_box("Body_Stripe", (0.034, 0.0196, 0.0022), (-0.002, 0.0, 0.00425), material=accent_mat, bevel_width=0.0004),
        add_box("Slider_Btn", (0.009, 0.007, 0.0014), (0.006, 0.0, 0.0088), material=accent_mat, bevel_width=0.0003),
        add_box("Loop_L", (0.007, 0.0025, 0.0055), (-0.0255, 0.005, 0.00425), material=body_mat, bevel_width=0.0006),
        add_box("Loop_R", (0.007, 0.0025, 0.0055), (-0.0255, -0.005, 0.00425), material=body_mat, bevel_width=0.0006),
        add_box("Loop_Back", (0.0028, 0.0125, 0.0055), (-0.0285, 0.0, 0.00425), material=body_mat, bevel_width=0.0006),
    ]
    objs.extend(_build_usba_plug(0.0225, 0.00425, metal_mat, tongue_mat, gold_mat, hole_mat))
    export_glb(objs, "usb_drive", "usb_classic_black_red.glb")

    clear_scene()
    body_mat = make_pbr_material("Rubber_Navy", (0.07, 0.14, 0.28), roughness=0.65, noise_scale=300, bump_strength=0.10)
    clip_mat = make_pbr_material("Alum_Brushed", (0.76, 0.78, 0.81), metallic=0.92, roughness=0.28, noise_scale=220, bump_strength=0.04)
    metal_mat = make_pbr_material("Steel_USB2", (0.82, 0.84, 0.86), metallic=0.95, roughness=0.22)
    tongue_mat = make_pbr_material("Tongue_White", (0.85, 0.85, 0.83), roughness=0.45)
    gold_mat = make_pbr_material("Gold_Pins2", (0.90, 0.70, 0.22), metallic=0.98, roughness=0.18)
    hole_mat = make_pbr_material("Dark_Recess2", (0.015, 0.015, 0.018), roughness=0.9)

    objs = [
        add_box("Swivel_Core", (0.042, 0.0165, 0.0072), (0.0, 0.0, 0.005), material=body_mat, bevel_width=0.0012),
        add_box("Clip_Top", (0.036, 0.0185, 0.0011), (-0.006, 0.0, 0.0094), material=clip_mat, bevel_width=0.0003),
        add_box("Clip_Bot", (0.036, 0.0185, 0.0011), (-0.006, 0.0, 0.0006), material=clip_mat, bevel_width=0.0003),
        add_box("Clip_End", (0.0022, 0.0185, 0.0099), (-0.0235, 0.0, 0.005), material=clip_mat, bevel_width=0.0005),
        add_cylinder("Swivel_Pin", 0.0042, 0.0042, 0.0108, location=(0.002, 0.0, 0.005), material=clip_mat, bevel_width=0.0004),
    ]
    objs.extend(_build_usba_plug(0.0205, 0.005, metal_mat, tongue_mat, gold_mat, hole_mat))
    export_glb(objs, "usb_drive", "usb_swivel_blue.glb")

    clear_scene()
    steel_mat = make_pbr_material("Steel_Matte", (0.70, 0.72, 0.75), metallic=0.94, roughness=0.30, noise_scale=260, bump_strength=0.05)
    tongue_mat = make_pbr_material("Tongue_Black", (0.06, 0.06, 0.07), roughness=0.45)
    gold_mat = make_pbr_material("Gold_Pins3", (0.90, 0.70, 0.22), metallic=0.98, roughness=0.18)
    hole_mat = make_pbr_material("Dark_Recess3", (0.015, 0.015, 0.018), roughness=0.9)

    objs = [
        add_box("Slim_Body", (0.028, 0.0124, 0.0046), (0.0, 0.0, 0.0023), material=steel_mat, bevel_width=0.0007),
        add_box("Ring_L", (0.011, 0.0022, 0.0044), (-0.019, 0.0051, 0.0023), material=steel_mat, bevel_width=0.0005),
        add_box("Ring_R", (0.011, 0.0022, 0.0044), (-0.019, -0.0051, 0.0023), material=steel_mat, bevel_width=0.0005),
        add_box("Ring_Back", (0.0025, 0.0124, 0.0044), (-0.024, 0.0, 0.0023), material=steel_mat, bevel_width=0.0005),
    ]
    objs.extend(_build_usba_plug(0.0138, 0.0023, steel_mat, tongue_mat, gold_mat, hole_mat))
    export_glb(objs, "usb_drive", "usb_metal_slim.glb")

    clear_scene()
    body_mat = make_pbr_material("Graphite_Body", (0.14, 0.15, 0.17), metallic=0.45, roughness=0.35, noise_scale=200, bump_strength=0.04)
    grip_mat = make_pbr_material("Grip_Orange", (0.85, 0.34, 0.05), roughness=0.55)
    metal_mat = make_pbr_material("Steel_USB4", (0.82, 0.84, 0.86), metallic=0.95, roughness=0.20)
    tongue_mat = make_pbr_material("Tongue_USB3_4", (0.05, 0.25, 0.72), roughness=0.4)
    gold_mat = make_pbr_material("Gold_Pins4", (0.90, 0.70, 0.22), metallic=0.98, roughness=0.18)
    hole_mat = make_pbr_material("Dark_Recess4", (0.015, 0.015, 0.018), roughness=0.9)

    objs = [add_box("Dual_Body", (0.038, 0.0175, 0.0080), (0.0, 0.0, 0.004), material=body_mat, bevel_width=0.0022, bevel_segments=4)]
    for x_rib in (-0.008, -0.004, 0.0, 0.004, 0.008):
        objs.append(add_box("Rib", (0.0014, 0.0182, 0.0045), (x_rib, 0.0, 0.004), material=grip_mat, bevel_width=0.0003))
    objs.append(add_box("USBC_Plug", (0.0075, 0.0083, 0.0025), (-0.0225, 0.0, 0.004), material=metal_mat, bevel_width=0.0009, bevel_segments=4))
    objs.extend(_build_usba_plug(0.0185, 0.004, metal_mat, tongue_mat, gold_mat, hole_mat))
    export_glb(objs, "usb_drive", "usb_dual_usbc.glb")

def _build_pistol_geometry(slide_mat, frame_mat, grip_mat, steel_mat, length_scale=1.0):
    objs = []
    L = length_scale
    objs.append(add_box("Slide", (0.185 * L, 0.027, 0.028), (0.01 * L, 0.0, 0.016), material=slide_mat, bevel_width=0.0025))
    for i in range(6):
        x_pos = (-0.068 + i * 0.0055) * L
        objs.append(add_box(f"Serr_{i}", (0.0018, 0.0282, 0.021), (x_pos, 0.0, 0.016), material=steel_mat))
    objs.append(add_box("EjectionPort", (0.032 * L, 0.014, 0.015), (0.012 * L, -0.008, 0.021), material=steel_mat, bevel_width=0.0008))
    objs.append(add_cylinder("Barrel", 0.0068, 0.0068, 0.022 * L, location=(0.105 * L, 0.0, 0.017), rotation=(0, 90, 0), material=steel_mat))
    objs.append(add_box("FrontSight", (0.007, 0.0038, 0.0055), (0.094 * L, 0.0, 0.032), material=steel_mat, bevel_width=0.0005))
    objs.append(add_box("RearSightL", (0.008, 0.0055, 0.0055), (-0.073 * L, 0.0058, 0.032), material=steel_mat, bevel_width=0.0005))
    objs.append(add_box("RearSightR", (0.008, 0.0055, 0.0055), (-0.073 * L, -0.0058, 0.032), material=steel_mat, bevel_width=0.0005))

    objs.append(add_box("Frame", (0.175 * L, 0.026, 0.018), (0.008 * L, 0.0, -0.004), material=frame_mat, bevel_width=0.002))
    for i in range(3):
        objs.append(add_box(f"Rail_{i}", (0.005, 0.022, 0.004), ((0.062 + i * 0.011) * L, 0.0, -0.014), material=frame_mat))

    objs.append(add_box("Grip", (0.048, 0.028, 0.108), (-0.058 * L, 0.0, -0.056), rotation=(0, 18, 0), material=frame_mat, bevel_width=0.0045))
    objs.append(add_box("GripPanelL", (0.040, 0.003, 0.088), (-0.058 * L, 0.0142, -0.056), rotation=(0, 18, 0), material=grip_mat, bevel_width=0.0012))
    objs.append(add_box("GripPanelR", (0.040, 0.003, 0.088), (-0.058 * L, -0.0142, -0.056), rotation=(0, 18, 0), material=grip_mat, bevel_width=0.0012))
    objs.append(add_box("MagBase", (0.053, 0.030, 0.009), (-0.076 * L, 0.0, -0.109), rotation=(0, 18, 0), material=steel_mat, bevel_width=0.0015))

    objs.append(add_box("Guard_Bot", (0.046, 0.011, 0.0048), (-0.005 * L, 0.0, -0.042), material=frame_mat, bevel_width=0.001))
    objs.append(add_box("Guard_Front", (0.0055, 0.011, 0.032), (0.017 * L, 0.0, -0.027), rotation=(0, -10, 0), material=frame_mat, bevel_width=0.001))
    objs.append(add_box("Trigger", (0.0055, 0.006, 0.024), (-0.008 * L, 0.0, -0.023), rotation=(0, 22, 0), material=steel_mat, bevel_width=0.001))
    return objs


def generate_weapon_assets():
    clear_scene()
    slide_mat = make_pbr_material("GunMetal_Black", (0.055, 0.058, 0.064), metallic=0.88, roughness=0.34, noise_scale=160, bump_strength=0.05)
    frame_mat = make_pbr_material("Polymer_Matte", (0.045, 0.045, 0.048), metallic=0.05, roughness=0.62, noise_scale=280, bump_strength=0.12)
    grip_mat = make_pbr_material("Grip_Stippled", (0.035, 0.035, 0.038), roughness=0.78, noise_scale=420, bump_strength=0.22)
    steel_mat = make_pbr_material("Steel_Dark", (0.14, 0.15, 0.16), metallic=0.92, roughness=0.28)
    objs = _build_pistol_geometry(slide_mat, frame_mat, grip_mat, steel_mat, length_scale=1.0)
    export_glb(objs, "weapon", "pistol_tactical_black.glb", extra_rotation_deg=(90, 0, 0))

    clear_scene()
    slide_mat = make_pbr_material("Chrome_Brushed", (0.76, 0.78, 0.80), metallic=0.96, roughness=0.22, noise_scale=200, bump_strength=0.04)
    frame_mat = make_pbr_material("Alloy_Dark", (0.11, 0.11, 0.12), metallic=0.85, roughness=0.35)
    grip_mat = make_pbr_material("Wood_Walnut", (0.24, 0.12, 0.05), roughness=0.52, noise_scale=45, bump_strength=0.10, secondary_color=(0.12, 0.06, 0.02))
    steel_mat = make_pbr_material("Steel_Bright", (0.62, 0.64, 0.66), metallic=0.94, roughness=0.25)
    objs = _build_pistol_geometry(slide_mat, frame_mat, grip_mat, steel_mat, length_scale=0.86)
    export_glb(objs, "weapon", "pistol_compact_chrome.glb", extra_rotation_deg=(90, 0, 0))

    clear_scene()
    blade_mat = make_pbr_material("Blade_BlackOxide", (0.12, 0.13, 0.14), metallic=0.90, roughness=0.30, noise_scale=150, bump_strength=0.03)
    handle_mat = make_pbr_material("Handle_Rubber", (0.06, 0.07, 0.06), roughness=0.72, noise_scale=300, bump_strength=0.16)
    guard_mat = make_pbr_material("Guard_Steel", (0.18, 0.19, 0.20), metallic=0.92, roughness=0.32)

    bm = bmesh.new()
    vt = [
        bm.verts.new((0.0, -0.013, 0.0022)),
        bm.verts.new((0.0, 0.015, 0.0022)),
        bm.verts.new((0.105, 0.014, 0.0018)),
        bm.verts.new((0.155, 0.002, 0.0004)),
        bm.verts.new((0.115, -0.013, 0.0005)),
    ]
    vb = [bm.verts.new((v.co.x, v.co.y, -v.co.z)) for v in vt]
    bm.faces.new(vt)
    bm.faces.new(list(reversed(vb)))
    for i in range(len(vt)):
        j = (i + 1) % len(vt)
        bm.faces.new((vt[i], vb[i], vb[j], vt[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Tactical_Blade")
    bm.to_mesh(mesh)
    bm.free()
    blade_obj = bpy.data.objects.new("Tactical_Blade", mesh)
    bpy.context.collection.objects.link(blade_obj)
    blade_obj.data.materials.append(blade_mat)

    objs = [
        blade_obj,
        add_box("Guard", (0.007, 0.048, 0.018), (-0.003, 0.0, 0.0), material=guard_mat, bevel_width=0.0015),
        add_box("Handle", (0.112, 0.028, 0.022), (-0.062, 0.0, 0.0), material=handle_mat, bevel_width=0.006, bevel_segments=4),
        add_box("Pommel", (0.012, 0.026, 0.020), (-0.122, 0.0, 0.0), material=guard_mat, bevel_width=0.0025),
    ]
    for i in range(5):
        objs.append(add_box(f"Ring_{i}", (0.005, 0.030, 0.0235), (-0.024 - i * 0.018, 0.0, 0.0), material=guard_mat, bevel_width=0.001))
    export_glb(objs, "weapon", "knife_tactical.glb")

    clear_scene()
    steel_mat = make_pbr_material("Stainless_Steel", (0.82, 0.84, 0.86), metallic=0.97, roughness=0.16, noise_scale=180, bump_strength=0.02)
    wood_mat = make_pbr_material("Handle_DarkWood", (0.14, 0.07, 0.04), roughness=0.48, noise_scale=60, bump_strength=0.08, secondary_color=(0.08, 0.04, 0.02))
    rivet_mat = make_pbr_material("Brass_Rivet", (0.82, 0.68, 0.30), metallic=0.95, roughness=0.22)

    bm = bmesh.new()
    vt = [
        bm.verts.new((0.0, -0.024, 0.0014)),
        bm.verts.new((0.0, 0.014, 0.0014)),
        bm.verts.new((0.185, 0.010, 0.0003)),
        bm.verts.new((0.120, -0.016, 0.0003)),
    ]
    vb = [bm.verts.new((v.co.x, v.co.y, -v.co.z)) for v in vt]
    bm.faces.new(vt)
    bm.faces.new(list(reversed(vb)))
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((vt[i], vb[i], vb[j], vt[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Chef_Blade")
    bm.to_mesh(mesh)
    bm.free()
    b_obj = bpy.data.objects.new("Chef_Blade", mesh)
    bpy.context.collection.objects.link(b_obj)
    b_obj.data.materials.append(steel_mat)

    objs = [
        b_obj,
        add_box("Bolster", (0.012, 0.024, 0.015), (-0.006, 0.002, 0.0), material=steel_mat, bevel_width=0.002),
        add_box("Chef_Handle", (0.115, 0.024, 0.018), (-0.068, 0.002, 0.0), material=wood_mat, bevel_width=0.005),
    ]
    for rx in (-0.032, -0.068, -0.104):
        objs.append(add_cylinder(f"Rivet_{rx}", 0.0032, 0.0032, 0.019, location=(rx, 0.002, 0.0), material=rivet_mat))
    export_glb(objs, "weapon", "knife_chef.glb")

def generate_camera_assets():
    clear_scene()
    white_body = make_pbr_material("Cam_WhiteMetal", (0.86, 0.87, 0.89), metallic=0.15, roughness=0.34, noise_scale=180, bump_strength=0.03)
    black_bezel = make_pbr_material("Cam_BlackBezel", (0.04, 0.04, 0.045), roughness=0.25)
    lens_glass = make_pbr_material("Cam_LensGlass", (0.02, 0.05, 0.11), metallic=0.85, roughness=0.04)
    ir_led = make_pbr_material("Cam_IR_LED", (0.35, 0.03, 0.03), metallic=0.2, roughness=0.2, emission_color=(0.9, 0.08, 0.05), emission_strength=0.6)
    bracket_mat = make_pbr_material("Cam_Bracket", (0.72, 0.74, 0.76), metallic=0.75, roughness=0.35)
    cable_mat = make_pbr_material("Cam_Cable", (0.04, 0.04, 0.04), roughness=0.65)

    objs = [
        add_cylinder("Bullet_Body", 0.034, 0.034, 0.135, location=(0.0, 0.0, 0.085), rotation=(0, 90, 0), material=white_body, bevel_width=0.003),
        add_cylinder("Bullet_Rear", 0.030, 0.033, 0.016, location=(-0.072, 0.0, 0.085), rotation=(0, 90, 0), material=black_bezel, bevel_width=0.002),
        add_box("Hood_Top", (0.145, 0.074, 0.005), (0.014, 0.0, 0.123), material=white_body, bevel_width=0.0015),
        add_box("Hood_L", (0.138, 0.005, 0.036), (0.010, 0.0355, 0.106), material=white_body, bevel_width=0.0012),
        add_box("Hood_R", (0.138, 0.005, 0.036), (0.010, -0.0355, 0.106), material=white_body, bevel_width=0.0012),
        add_cylinder("Front_Face", 0.031, 0.031, 0.008, location=(0.068, 0.0, 0.085), rotation=(0, 90, 0), material=black_bezel),
        add_cylinder("Lens_Barrel", 0.0135, 0.012, 0.014, location=(0.074, 0.0, 0.085), rotation=(0, 90, 0), material=black_bezel, bevel_width=0.001),
        add_sphere("Lens_Glass", 0.0105, scale=(0.45, 1.0, 1.0), location=(0.079, 0.0, 0.085), material=lens_glass),
        add_cylinder("Mount_Base", 0.034, 0.036, 0.010, location=(-0.040, 0.0, 0.005), material=bracket_mat, bevel_width=0.0015),
        add_cylinder("Mount_Stem", 0.009, 0.009, 0.056, location=(-0.035, 0.0, 0.036), rotation=(0, 12, 0), material=bracket_mat),
        add_sphere("Mount_Joint", 0.013, location=(-0.028, 0.0, 0.060), material=black_bezel),
        add_cylinder("Cable_Tail", 0.0038, 0.0038, 0.045, location=(-0.095, 0.0, 0.078), rotation=(0, 75, 0), material=cable_mat),
    ]
    for k in range(10):
        ang = 2.0 * math.pi * k / 10.0
        ly = 0.022 * math.cos(ang)
        lz = 0.085 + 0.022 * math.sin(ang)
        objs.append(add_cylinder(f"IR_LED_{k}", 0.0028, 0.0028, 0.004, location=(0.0725, ly, lz), rotation=(0, 90, 0), material=ir_led))
    export_glb(objs, "camera", "camera_bullet_white.glb")

    clear_scene()
    dome_housing = make_pbr_material("Dome_Housing", (0.10, 0.105, 0.115), metallic=0.25, roughness=0.38, noise_scale=200, bump_strength=0.04)
    dome_ring = make_pbr_material("Dome_Ring", (0.20, 0.21, 0.23), metallic=0.6, roughness=0.30)
    dome_shell = make_pbr_material("Dome_TintedGlass", (0.025, 0.03, 0.045), metallic=0.82, roughness=0.05)
    lens_ring = make_pbr_material("Dome_LensRing", (0.04, 0.04, 0.045), metallic=0.7, roughness=0.25)
    lens_glass = make_pbr_material("Dome_LensGlass", (0.02, 0.07, 0.14), metallic=0.92, roughness=0.03)
    status_led = make_pbr_material("Dome_LED", (0.05, 0.85, 0.20), emission_color=(0.1, 0.9, 0.2), emission_strength=1.2)

    objs = [
        add_cylinder("Dome_Base", 0.062, 0.060, 0.016, location=(0, 0, 0.008), material=dome_housing, bevel_width=0.0025),
        add_cylinder("Dome_Collar", 0.057, 0.054, 0.022, location=(0, 0, 0.026), material=dome_ring, bevel_width=0.003),
        add_hemisphere("Dome_Cap", 0.049, location=(0, 0, 0.035), material=dome_shell),
        add_cylinder("Turret_LensBarrel", 0.015, 0.013, 0.016, location=(0.036, 0.0, 0.062), rotation=(0, 52, 0), material=lens_ring, bevel_width=0.0012),
        add_sphere("Turret_Lens", 0.0105, scale=(1.0, 1.0, 0.5), location=(0.042, 0.0, 0.066), rotation=(0, 52, 0), material=lens_glass),
        add_sphere("Status_LED", 0.0025, location=(0.048, 0.024, 0.026), material=status_led),
    ]
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0 + 0.4
        objs.append(add_cylinder(f"Screw_{k}", 0.003, 0.003, 0.004, location=(0.054 * math.cos(ang), 0.054 * math.sin(ang), 0.0165), material=dome_ring))
    export_glb(objs, "camera", "camera_dome_black.glb")

    clear_scene()
    white_plastic = make_pbr_material("PTZ_White", (0.90, 0.91, 0.92), roughness=0.28, noise_scale=160, bump_strength=0.02)
    black_face = make_pbr_material("PTZ_Face", (0.025, 0.025, 0.03), roughness=0.08)
    silver_trim = make_pbr_material("PTZ_Silver", (0.78, 0.80, 0.82), metallic=0.9, roughness=0.22)
    lens_glass = make_pbr_material("PTZ_Lens", (0.015, 0.04, 0.12), metallic=0.9, roughness=0.03)
    led_blue = make_pbr_material("PTZ_BlueLED", (0.05, 0.35, 0.95), emission_color=(0.1, 0.45, 1.0), emission_strength=1.5)

    objs = [
        add_cylinder("PTZ_Base", 0.042, 0.039, 0.018, location=(0, 0, 0.009), material=white_plastic, bevel_width=0.003),
        add_cylinder("PTZ_Neck", 0.028, 0.032, 0.024, location=(0, 0, 0.029), material=white_plastic, bevel_width=0.002),
        add_box("PTZ_ArmL", (0.022, 0.010, 0.056), (0.0, 0.035, 0.062), material=white_plastic, bevel_width=0.003),
        add_box("PTZ_ArmR", (0.022, 0.010, 0.056), (0.0, -0.035, 0.062), material=white_plastic, bevel_width=0.003),
        add_sphere("PTZ_Head", 0.033, location=(0.0, 0.0, 0.078), material=white_plastic),
        add_cylinder("PTZ_BlackFace", 0.022, 0.022, 0.012, location=(0.027, 0.0, 0.080), rotation=(0, 90, 0), material=black_face, bevel_width=0.002),
        add_cylinder("PTZ_LensRing", 0.0125, 0.0115, 0.008, location=(0.033, 0.0, 0.080), rotation=(0, 90, 0), material=silver_trim, bevel_width=0.0008),
        add_sphere("PTZ_LensGlass", 0.0095, scale=(0.45, 1.0, 1.0), location=(0.036, 0.0, 0.080), material=lens_glass),
        add_sphere("PTZ_LED", 0.0022, location=(0.0335, 0.0, 0.095), material=led_blue),
        add_cylinder("Ant_L", 0.0038, 0.0026, 0.095, location=(-0.036, 0.022, 0.062), rotation=(8, -10, 0), material=white_plastic, bevel_width=0.001),
        add_cylinder("Ant_R", 0.0038, 0.0026, 0.095, location=(-0.036, -0.022, 0.062), rotation=(-8, -10, 0), material=white_plastic, bevel_width=0.001),
    ]
    export_glb(objs, "camera", "camera_ptz_ip.glb")

    clear_scene()
    matte_black = make_pbr_material("Mini_MatteBlack", (0.045, 0.047, 0.052), roughness=0.58, noise_scale=320, bump_strength=0.10)
    chrome_ring = make_pbr_material("Mini_Chrome", (0.80, 0.82, 0.85), metallic=0.96, roughness=0.18)
    lens_glass = make_pbr_material("Mini_Lens", (0.015, 0.03, 0.09), metallic=0.92, roughness=0.03)
    btn_silver = make_pbr_material("Mini_Btn", (0.65, 0.67, 0.70), metallic=0.85, roughness=0.28)
    ir_dark = make_pbr_material("Mini_IR", (0.14, 0.02, 0.02), roughness=0.15)

    objs = [
        add_box("Cube_Body", (0.038, 0.038, 0.038), (0.0, 0.0, 0.019), material=matte_black, bevel_width=0.0045, bevel_segments=4),
        add_cylinder("Mini_Ring", 0.0115, 0.0110, 0.006, location=(0.020, 0.0, 0.020), rotation=(0, 90, 0), material=chrome_ring, bevel_width=0.0008),
        add_cylinder("Mini_Barrel", 0.0088, 0.0080, 0.007, location=(0.021, 0.0, 0.020), rotation=(0, 90, 0), material=matte_black),
        add_sphere("Mini_Glass", 0.0068, scale=(0.45, 1.0, 1.0), location=(0.0235, 0.0, 0.020), material=lens_glass),
        add_cylinder("Btn_Power", 0.0042, 0.0042, 0.0025, location=(0.004, 0.007, 0.0385), material=btn_silver),
        add_cylinder("Btn_Mode", 0.0042, 0.0042, 0.0025, location=(0.004, -0.007, 0.0385), material=btn_silver),
        add_box("Clip_Mount", (0.014, 0.020, 0.030), (-0.025, 0.0, 0.019), material=matte_black, bevel_width=0.002),
    ]
    for dy in (-0.012, 0.012):
        for dz in (-0.011, 0.011):
            objs.append(add_cylinder(f"Mini_IR_{dy}_{dz}", 0.0022, 0.0022, 0.002, location=(0.0192, dy, 0.020 + dz), rotation=(0, 90, 0), material=ir_dark))
    export_glb(objs, "camera", "camera_mini_cube.glb")

def generate_voice_recorder_assets():
    clear_scene()
    body_mat = make_pbr_material("Rec_DarkBody", (0.07, 0.075, 0.085), metallic=0.18, roughness=0.42, noise_scale=240, bump_strength=0.06)
    front_silver = make_pbr_material("Rec_Gunmetal", (0.22, 0.24, 0.27), metallic=0.72, roughness=0.32)
    screen_mat = make_pbr_material("Rec_LCD", (0.26, 0.36, 0.34), metallic=0.10, roughness=0.12, emission_color=(0.30, 0.48, 0.44), emission_strength=0.25)
    red_btn = make_pbr_material("Rec_RedBtn", (0.78, 0.05, 0.05), roughness=0.30)
    dark_btn = make_pbr_material("Rec_DarkBtn", (0.035, 0.035, 0.04), roughness=0.45)
    mic_mesh = make_pbr_material("Rec_MicMesh", (0.58, 0.60, 0.63), metallic=0.90, roughness=0.34, noise_scale=480, bump_strength=0.24)

    objs = [
        add_box("Rec1_Body", (0.114, 0.038, 0.016), (0.0, 0.0, 0.008), material=body_mat, bevel_width=0.0032, bevel_segments=4),
        add_box("Rec1_Faceplate", (0.098, 0.033, 0.002), (0.002, 0.0, 0.0156), material=front_silver, bevel_width=0.0006),
        add_box("Rec1_ScreenBezel", (0.034, 0.027, 0.0018), (0.028, 0.0, 0.0164), material=dark_btn, bevel_width=0.0005),
        add_box("Rec1_LCD", (0.029, 0.022, 0.0012), (0.028, 0.0, 0.0169), material=screen_mat),
        add_cylinder("Rec1_DPad", 0.0125, 0.0125, 0.0026, location=(-0.006, 0.0, 0.0168), material=dark_btn, bevel_width=0.0006),
        add_cylinder("Rec1_CenterBtn", 0.0052, 0.0052, 0.0032, location=(-0.006, 0.0, 0.0170), material=front_silver, bevel_width=0.0004),
        add_cylinder("Rec1_REC", 0.0046, 0.0046, 0.0030, location=(0.007, -0.010, 0.0169), material=red_btn, bevel_width=0.0005),
        add_box("Rec1_STOP", (0.007, 0.007, 0.0028), (0.007, 0.010, 0.0169), material=dark_btn, bevel_width=0.0006),
        add_box("Rec1_MicL", (0.007, 0.012, 0.009), (0.055, 0.010, 0.009), material=mic_mesh, bevel_width=0.0015),
        add_box("Rec1_MicR", (0.007, 0.012, 0.009), (0.055, -0.010, 0.009), material=mic_mesh, bevel_width=0.0015),
        add_box("Rec1_SideSwitch", (0.014, 0.0025, 0.0045), (0.018, -0.0195, 0.008), material=front_silver, bevel_width=0.0005),
        add_box("Rec1_VolRocker", (0.020, 0.0022, 0.0045), (-0.012, 0.0195, 0.008), material=dark_btn, bevel_width=0.0005),
    ]
    for k in range(5):
        objs.append(add_box(f"Rec1_Spk_{k}", (0.0020, 0.022, 0.0010), (-0.028 - k * 0.0048, 0.0, 0.0164), material=dark_btn))
    export_glb(objs, "voice_recorder", "recorder_classic_sony.glb")

    clear_scene()
    rugged_black = make_pbr_material("ProRec_Body", (0.05, 0.052, 0.056), roughness=0.62, noise_scale=340, bump_strength=0.14)
    steel_cage = make_pbr_material("ProRec_Cage", (0.72, 0.74, 0.77), metallic=0.94, roughness=0.24)
    mic_capsule = make_pbr_material("ProRec_Mic", (0.16, 0.17, 0.19), metallic=0.88, roughness=0.32, noise_scale=520, bump_strength=0.28)
    oled_screen = make_pbr_material("ProRec_OLED", (0.04, 0.08, 0.12), roughness=0.08, emission_color=(0.15, 0.55, 0.85), emission_strength=0.35)
    red_rec = make_pbr_material("ProRec_Red", (0.85, 0.04, 0.04), roughness=0.25)
    knob_mat = make_pbr_material("ProRec_Knob", (0.28, 0.29, 0.31), metallic=0.75, roughness=0.30)

    objs = [
        add_box("Pro_Body", (0.105, 0.048, 0.024), (-0.010, 0.0, 0.012), material=rugged_black, bevel_width=0.004, bevel_segments=4),
        add_box("Pro_Screen", (0.026, 0.034, 0.0015), (0.016, 0.0, 0.0240), material=oled_screen, bevel_width=0.0004),
        add_cylinder("Pro_REC_Ring", 0.0085, 0.0085, 0.0022, location=(-0.010, 0.0, 0.0242), material=steel_cage),
        add_cylinder("Pro_REC_Btn", 0.0066, 0.0066, 0.0036, location=(-0.010, 0.0, 0.0246), material=red_rec, bevel_width=0.0006),
        add_cylinder("Pro_GainDial", 0.009, 0.009, 0.0045, location=(-0.036, 0.0, 0.0245), material=knob_mat, bevel_width=0.0006),
        add_cylinder("XY_Mic_L", 0.0075, 0.0068, 0.028, location=(0.052, 0.012, 0.015), rotation=(0, 90, -35), material=mic_capsule, bevel_width=0.001),
        add_cylinder("XY_Mic_R", 0.0075, 0.0068, 0.028, location=(0.052, -0.012, 0.015), rotation=(0, 90, 35), material=mic_capsule, bevel_width=0.001),
        add_box("Guard_L", (0.032, 0.004, 0.018), (0.054, 0.023, 0.014), rotation=(0, 0, -8), material=steel_cage, bevel_width=0.001),
        add_box("Guard_R", (0.032, 0.004, 0.018), (0.054, -0.023, 0.014), rotation=(0, 0, 8), material=steel_cage, bevel_width=0.001),
    ]
    for idx, y_b in enumerate((-0.015, -0.005, 0.005, 0.015)):
        objs.append(add_box(f"Pro_Btn_{idx}", (0.0055, 0.007, 0.0025), (-0.024, y_b, 0.0243), material=knob_mat, bevel_width=0.0005))
    export_glb(objs, "voice_recorder", "recorder_pro_tascam.glb")

    clear_scene()
    alum_dark = make_pbr_material("Slim_Gunmetal", (0.16, 0.17, 0.19), metallic=0.92, roughness=0.26, noise_scale=220, bump_strength=0.03)
    glass_strip = make_pbr_material("Slim_OLED", (0.02, 0.02, 0.025), roughness=0.06)
    red_accent = make_pbr_material("Slim_RedAccent", (0.82, 0.08, 0.06), roughness=0.35)
    chrome_port = make_pbr_material("Slim_Chrome", (0.82, 0.84, 0.86), metallic=0.96, roughness=0.18)

    objs = [
        add_box("Slim_Body", (0.086, 0.032, 0.0075), (0.0, 0.0, 0.00375), material=alum_dark, bevel_width=0.0015, bevel_segments=4),
        add_box("Slim_GlassPanel", (0.044, 0.024, 0.0008), (0.012, 0.0, 0.0077), material=glass_strip, bevel_width=0.0003),
        add_box("Slim_RecSlider", (0.012, 0.0028, 0.0036), (0.016, -0.0168, 0.0038), material=red_accent, bevel_width=0.0005),
        add_cylinder("Slim_MainBtn", 0.0055, 0.0055, 0.0014, location=(-0.022, 0.0, 0.0078), material=chrome_port, bevel_width=0.0003),
        add_box("Slim_USBC", (0.0015, 0.0085, 0.0028), (-0.0432, 0.0, 0.00375), material=glass_strip),
    ]
    for k in range(6):
        objs.append(add_cylinder(f"Slim_MicHole_{k}", 0.0009, 0.0009, 0.001, location=(0.0431, -0.010 + k * 0.004, 0.0038), rotation=(0, 90, 0), material=glass_strip))
    export_glb(objs, "voice_recorder", "recorder_slim_metal.glb")

    clear_scene()
    silver_body = make_pbr_material("ClipRec_Silver", (0.74, 0.76, 0.79), metallic=0.82, roughness=0.28, noise_scale=200, bump_strength=0.04)
    dark_trim = make_pbr_material("ClipRec_Trim", (0.07, 0.08, 0.095), roughness=0.45)
    blue_lcd = make_pbr_material("ClipRec_LCD", (0.12, 0.28, 0.52), roughness=0.10, emission_color=(0.15, 0.42, 0.85), emission_strength=0.35)
    red_dot = make_pbr_material("ClipRec_Red", (0.85, 0.05, 0.05), roughness=0.28)
    mic_gold = make_pbr_material("ClipRec_Mic", (0.42, 0.44, 0.46), metallic=0.90, roughness=0.32, noise_scale=440, bump_strength=0.22)

    objs = [
        add_box("ClipRec_Body", (0.096, 0.036, 0.014), (0.0, 0.0, 0.008), material=silver_body, bevel_width=0.003, bevel_segments=4),
        add_box("ClipRec_TrimBand", (0.097, 0.037, 0.0035), (0.0, 0.0, 0.008), material=dark_trim, bevel_width=0.0006),
        add_box("ClipRec_Screen", (0.030, 0.024, 0.0012), (0.020, 0.0, 0.0151), material=blue_lcd, bevel_width=0.0003),
        add_cylinder("ClipRec_PlayBtn", 0.010, 0.010, 0.0022, location=(-0.014, 0.0, 0.0153), material=dark_trim, bevel_width=0.0005),
        add_cylinder("ClipRec_RecBtn", 0.0045, 0.0045, 0.0026, location=(-0.032, -0.008, 0.0154), material=red_dot, bevel_width=0.0004),
        add_cylinder("ClipRec_MicCapL", 0.0055, 0.0055, 0.008, location=(0.050, 0.009, 0.008), rotation=(0, 90, 0), material=mic_gold, bevel_width=0.0008),
        add_cylinder("ClipRec_MicCapR", 0.0055, 0.0055, 0.008, location=(0.050, -0.009, 0.008), rotation=(0, 90, 0), material=mic_gold, bevel_width=0.0008),
        add_box("ClipRec_Clip", (0.056, 0.014, 0.0022), (-0.006, 0.0, 0.0008), material=dark_trim, bevel_width=0.0005),
    ]
    export_glb(objs, "voice_recorder", "recorder_pocket_clip.glb")

def main():
    generate_usb_assets()
    generate_weapon_assets()
    generate_camera_assets()
    generate_voice_recorder_assets()
    print("\nВсе 16 hard-surface 3D-ассетов успешно сгенерированы в:", ASSETS_DIR)

if __name__ == "__main__":
    main()