import math
import os
import random
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

SUPPORTED_EXTS = (".glb", ".gltf", ".obj", ".fbx")

METRIC_BOUNDS = {
    "usb_drive": (0.045, 0.090),
    "weapon": (0.16, 0.30),
    "camera": (0.035, 0.24),
    "voice_recorder": (0.075, 0.15),
}

FALLBACK_TARGET_DIM = {
    "usb_drive": (0.055, 0.080),
    "weapon": (0.19, 0.27),
    "camera": (0.09, 0.18),
    "voice_recorder": (0.09, 0.13),
}

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.images):
        for item in list(block):
            if item.users == 0:
                block.remove(item)

def get_mesh_hierarchy(root_obj):
    meshes = []
    if root_obj.type == "MESH":
        meshes.append(root_obj)
    for child in root_obj.children_recursive:
        if child.type == "MESH":
            meshes.append(child)
    return meshes

def create_material(name, base_color, metallic=0.0, roughness=0.55, noise_scale=0.0, bump_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if noise_scale > 0.0 and bump_strength > 0.0:
            tc = nodes.new("ShaderNodeTexCoord")
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = noise_scale
            noise.inputs["Detail"].default_value = 5.0
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = bump_strength
            bump.inputs["Distance"].default_value = 0.005
            links.new(tc.outputs["Object"], noise.inputs["Vector"])
            links.new(noise.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

def _build_mesh_from_bmesh(bm, name, material=None, smooth=False):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
    return obj

def _add_child_box(parent, name, size, location, rotation=(0, 0, 0), material=None, bevel_width=0.0):
    bm = bmesh.new()
    m = (
        Matrix.Scale(size[0], 4, (1, 0, 0))
        @ Matrix.Scale(size[1], 4, (0, 1, 0))
        @ Matrix.Scale(size[2], 4, (0, 0, 1))
    )
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    obj = _build_mesh_from_bmesh(bm, name, material=material, smooth=(bevel_width > 0.0))
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation), "XYZ")
    if bevel_width > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = 3
        mod.limit_method = "ANGLE"
    obj.parent = parent
    return obj

def _add_child_cyl(parent, name, r1, r2, depth, location, rotation=(0, 0, 0), segments=24, material=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r1, radius2=r2, depth=depth
    )
    obj = _build_mesh_from_bmesh(bm, name, material=material, smooth=True)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation), "XYZ")
    obj.parent = parent
    return obj

def build_environment(mode):
    env_objs = []
    if mode == "checkpoint_desk":
        bm = bmesh.new()
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Scale(2.0, 4, (1, 0, 0)) @ Matrix.Scale(1.4, 4, (0, 1, 0)) @ Matrix.Scale(0.06, 4, (0, 0, 1))
        )
        desk_mat = create_material("Env_CheckpointDesk", (0.48, 0.50, 0.52), metallic=0.18, roughness=0.45, noise_scale=35, bump_strength=0.05)
        desk = _build_mesh_from_bmesh(bm, "Env_CheckpointDesk", desk_mat)
        desk.location = (0.0, 0.0, -0.03)
        env_objs.append(desk)

        if random.random() < 0.65:
            bm_m = bmesh.new()
            bmesh.ops.create_cube(
                bm_m, size=1.0,
                matrix=Matrix.Scale(0.95, 4, (1, 0, 0)) @ Matrix.Scale(0.65, 4, (0, 1, 0)) @ Matrix.Scale(0.003, 4, (0, 0, 1))
            )
            mat_pad = create_material("Env_InspectionMat", (0.11, 0.13, 0.16), roughness=0.82, noise_scale=120, bump_strength=0.08)
            pad = _build_mesh_from_bmesh(bm_m, "Env_InspectionMat", mat_pad)
            pad.location = (0.0, 0.0, -0.001)
            env_objs.append(pad)

        bm_w = bmesh.new()
        bmesh.ops.create_cube(
            bm_w, size=1.0,
            matrix=Matrix.Scale(3.6, 4, (1, 0, 0)) @ Matrix.Scale(0.1, 4, (0, 1, 0)) @ Matrix.Scale(2.4, 4, (0, 0, 1))
        )
        wall_mat = create_material("Env_CheckpointWall", (0.62, 0.64, 0.66), roughness=0.85, noise_scale=25, bump_strength=0.06)
        wall = _build_mesh_from_bmesh(bm_w, "Env_CheckpointWall", wall_mat)
        wall.location = (0.0, 0.95, 1.1)
        env_objs.append(wall)
    else:
        bm = bmesh.new()
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Scale(2.2, 4, (1, 0, 0)) @ Matrix.Scale(1.5, 4, (0, 1, 0)) @ Matrix.Scale(0.06, 4, (0, 0, 1))
        )
        wood_mat = create_material("Env_OfficeTable", (0.30, 0.21, 0.14), roughness=0.52, noise_scale=18, bump_strength=0.06)
        table = _build_mesh_from_bmesh(bm, "Env_OfficeTable", wood_mat)
        table.location = (0.0, 0.0, -0.03)
        env_objs.append(table)

        bm_w = bmesh.new()
        bmesh.ops.create_cube(
            bm_w, size=1.0,
            matrix=Matrix.Scale(4.0, 4, (1, 0, 0)) @ Matrix.Scale(0.1, 4, (0, 1, 0)) @ Matrix.Scale(2.6, 4, (0, 0, 1))
        )
        wall_mat = create_material("Env_OfficeWall", (0.45, 0.47, 0.50), roughness=0.88, noise_scale=20, bump_strength=0.05)
        wall = _build_mesh_from_bmesh(bm_w, "Env_OfficeWall", wall_mat)
        wall.location = (0.0, 1.15, 1.2)
        env_objs.append(wall)
    return env_objs

def _create_fallback_target(class_name, idx):
    root = bpy.data.objects.new(f"Fallback_{class_name}_{idx}", None)
    bpy.context.collection.objects.link(root)
    dims = {
        "usb_drive": (0.06, 0.018, 0.008),
        "weapon": (0.20, 0.03, 0.03),
        "camera": (0.10, 0.07, 0.07),
        "voice_recorder": (0.11, 0.038, 0.016),
    }.get(class_name, (0.10, 0.05, 0.03))
    bm = bmesh.new()
    bmesh.ops.create_cube(
        bm, size=1.0,
        matrix=Matrix.Scale(dims[0], 4, (1, 0, 0)) @ Matrix.Scale(dims[1], 4, (0, 1, 0)) @ Matrix.Scale(dims[2], 4, (0, 0, 1))
    )
    mat = create_material(f"Fallback_{class_name}_{idx}", (0.2, 0.22, 0.25), roughness=0.5)
    mesh_obj = _build_mesh_from_bmesh(bm, f"FallbackMesh_{class_name}_{idx}", mat)
    mesh_obj.location = (0.0, 0.0, dims[2] * 0.5)
    mesh_obj.parent = root
    return root

def _normalize_imported_asset(root_obj, class_name):
    bpy.context.view_layer.update()
    meshes = get_mesh_hierarchy(root_obj)
    if not meshes:
        return

    coords = [m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box]
    min_v = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    max_v = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    max_dim = max((max_v - min_v).x, (max_v - min_v).y, (max_v - min_v).z, 1e-5)

    lo_ok, hi_ok = METRIC_BOUNDS.get(class_name, (0.03, 0.30))
    if lo_ok <= max_dim <= hi_ok:
        scale_factor = random.uniform(0.92, 1.10)
    else:
        t_lo, t_hi = FALLBACK_TARGET_DIM.get(class_name, (0.08, 0.16))
        scale_factor = random.uniform(t_lo, t_hi) / max_dim

    root_obj.scale = (
        root_obj.scale.x * scale_factor,
        root_obj.scale.y * scale_factor,
        root_obj.scale.z * scale_factor,
    )
    bpy.context.view_layer.update()

    coords = [m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box]
    min_z = min(c.z for c in coords)
    cx = 0.5 * (min(c.x for c in coords) + max(c.x for c in coords))
    cy = 0.5 * (min(c.y for c in coords) + max(c.y for c in coords))
    root_obj.location -= Vector((cx, cy, min_z))
    bpy.context.view_layer.update()

def spawn_target_object(class_name, assets_dir, idx):
    class_dir = os.path.join(assets_dir, class_name)
    candidates = []
    if os.path.isdir(class_dir):
        candidates = [
            os.path.join(class_dir, f)
            for f in os.listdir(class_dir)
            if f.lower().endswith(SUPPORTED_EXTS)
        ]

    if not candidates:
        return _create_fallback_target(class_name, idx)

    filepath = random.choice(candidates)
    before = set(bpy.data.objects)

    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)

    imported = list(set(bpy.data.objects) - before)
    root = bpy.data.objects.new(f"Asset_{class_name}_{idx}", None)
    bpy.context.collection.objects.link(root)

    for o in imported:
        if o.parent is None:
            o.parent = root

    _normalize_imported_asset(root, class_name)
    return root

def _build_smartphone(root, idx):
    frame_col = random.choice([(0.06, 0.06, 0.07), (0.72, 0.74, 0.78), (0.14, 0.22, 0.36), (0.45, 0.12, 0.14)])
    frame_mat = create_material(f"Phone_Frame_{idx}", frame_col, metallic=0.82, roughness=0.25)
    screen_mat = create_material(f"Phone_Screen_{idx}", (0.015, 0.018, 0.024), metallic=0.1, roughness=0.05)
    lens_mat = create_material(f"Phone_Lens_{idx}", (0.02, 0.04, 0.08), metallic=0.9, roughness=0.05)

    L = random.uniform(0.142, 0.162)
    W = random.uniform(0.068, 0.077)
    H = random.uniform(0.0075, 0.0092)

    _add_child_box(root, f"Phone_Body_{idx}", (L, W, H), (0, 0, H * 0.5), material=frame_mat, bevel_width=0.0022)
    if random.random() < 0.65:
        _add_child_box(root, f"Phone_Glass_{idx}", (L * 0.94, W * 0.92, 0.0008), (0, 0, H + 0.0002), material=screen_mat)
        _add_child_box(root, f"Phone_Speaker_{idx}", (0.002, 0.014, 0.0005), (L * 0.44, 0, H + 0.0006), material=frame_mat)
    else:
        _add_child_box(root, f"Phone_CamIsland_{idx}", (0.032, 0.032, 0.0022), (L * 0.31, W * 0.20, H + 0.001), material=screen_mat, bevel_width=0.001)
        for dy in (-0.007, 0.007):
            _add_child_cyl(root, f"Phone_CamLens_{idx}_{dy}", 0.0055, 0.0055, 0.0026, (L * 0.31 - 0.005, W * 0.20 + dy, H + 0.0015), material=lens_mat)

def _build_pen(root, idx):
    body_col = random.choice([(0.06, 0.07, 0.09), (0.08, 0.20, 0.58), (0.65, 0.08, 0.08), (0.78, 0.80, 0.82)])
    body_mat = create_material(f"Pen_Body_{idx}", body_col, metallic=0.15, roughness=0.32)
    chrome_mat = create_material(f"Pen_Chrome_{idx}", (0.82, 0.84, 0.87), metallic=0.95, roughness=0.18)

    r = random.uniform(0.0044, 0.0054)
    z = r
    _add_child_cyl(root, f"Pen_Barrel_{idx}", r, r, 0.115, (0.0, 0.0, z), rotation=(0, 90, 0), material=body_mat)
    _add_child_cyl(root, f"Pen_TipCone_{idx}", r, 0.0012, 0.022, (0.068, 0.0, z), rotation=(0, 90, 0), material=chrome_mat)
    _add_child_cyl(root, f"Pen_Clicker_{idx}", r * 0.72, r * 0.72, 0.012, (-0.062, 0.0, z), rotation=(0, 90, 0), material=chrome_mat)
    _add_child_box(root, f"Pen_Clip_{idx}", (0.040, 0.0024, 0.0022), (-0.032, 0.0, z + r + 0.0012), material=chrome_mat, bevel_width=0.0004)

def _build_mouse(root, idx):
    col = random.choice([(0.05, 0.052, 0.058), (0.84, 0.85, 0.87), (0.16, 0.18, 0.22)])
    body_mat = create_material(f"Mouse_Body_{idx}", col, roughness=0.38, noise_scale=220, bump_strength=0.04)
    wheel_mat = create_material(f"Mouse_Wheel_{idx}", (0.02, 0.02, 0.025), roughness=0.65)

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=1.0)
    for v in bm.verts:
        v.co.x *= 0.058
        v.co.y *= 0.033
        v.co.z = max(0.0, v.co.z * 0.037)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    body_obj = _build_mesh_from_bmesh(bm, f"Mouse_Shell_{idx}", material=body_mat, smooth=True)
    body_obj.parent = root

    _add_child_cyl(root, f"Mouse_Wheel_{idx}", 0.008, 0.008, 0.006, (0.028, 0.0, 0.026), rotation=(90, 0, 0), material=wheel_mat)
    _add_child_box(root, f"Mouse_Seam_{idx}", (0.045, 0.0012, 0.0015), (0.030, 0.0, 0.031), rotation=(0, 20, 0), material=wheel_mat)

def _build_cable(root, idx):
    col = random.choice([(0.04, 0.04, 0.045), (0.86, 0.87, 0.88), (0.20, 0.22, 0.25)])
    cable_mat = create_material(f"Cable_Mat_{idx}", col, roughness=0.58)

    r = random.uniform(0.0022, 0.0036)
    length = random.uniform(0.20, 0.36)
    amp = random.uniform(0.030, 0.080)
    freq = random.uniform(1.3, 2.6)
    n_pts = 18

    pts = []
    for k in range(n_pts):
        t = k / float(n_pts - 1)
        px = (t - 0.5) * length
        py = amp * math.sin(t * math.pi * freq)
        pts.append(Vector((px, py, r)))

    for k in range(n_pts - 1):
        p0, p1 = pts[k], pts[k + 1]
        seg = p1 - p0
        seg_len = seg.length
        if seg_len < 1e-5:
            continue
        mid = (p0 + p1) * 0.5
        ang_z = math.degrees(math.atan2(seg.y, seg.x))
        _add_child_cyl(root, f"Cable_Seg_{idx}_{k}", r, r, seg_len * 1.12, mid, rotation=(0, 90, ang_z), segments=10, material=cable_mat)

def _build_classic_office(root, kind, idx):
    if kind == "folder":
        sx, sy, sz = random.uniform(0.21, 0.26), random.uniform(0.28, 0.33), random.uniform(0.010, 0.026)
        col = random.choice([(0.82, 0.80, 0.74), (0.18, 0.28, 0.48), (0.55, 0.22, 0.18), (0.20, 0.22, 0.24)])
        mat = create_material(f"Occ_Folder_{idx}", col, roughness=random.uniform(0.55, 0.85))
        _add_child_box(root, f"Folder_{idx}", (sx, sy, sz), (0, 0, sz * 0.5), material=mat, bevel_width=0.0015)
    elif kind == "notebook":
        sx, sy, sz = random.uniform(0.14, 0.18), random.uniform(0.20, 0.24), random.uniform(0.015, 0.026)
        col = random.choice([(0.10, 0.11, 0.14), (0.38, 0.18, 0.12), (0.24, 0.30, 0.26)])
        mat = create_material(f"Occ_Note_{idx}", col, roughness=0.62)
        _add_child_box(root, f"Note_{idx}", (sx, sy, sz), (0, 0, sz * 0.5), material=mat, bevel_width=0.002)
    elif kind == "mug":
        r = random.uniform(0.036, 0.043)
        h = random.uniform(0.085, 0.102)
        col = random.choice([(0.85, 0.85, 0.84), (0.14, 0.16, 0.20), (0.62, 0.15, 0.14), (0.16, 0.38, 0.30)])
        mat = create_material(f"Occ_Mug_{idx}", col, roughness=0.22)
        _add_child_cyl(root, f"Mug_{idx}", r * 0.92, r, h, (0, 0, h * 0.5), segments=28, material=mat)
        _add_child_box(root, f"Mug_Handle_{idx}", (0.022, 0.010, h * 0.52), (r + 0.008, 0, h * 0.52), material=mat, bevel_width=0.003)
    else:
        sx, sy, sz = random.uniform(0.10, 0.18), random.uniform(0.10, 0.16), random.uniform(0.05, 0.12)
        col = (random.uniform(0.45, 0.65), random.uniform(0.35, 0.50), random.uniform(0.22, 0.34))
        mat = create_material(f"Occ_Box_{idx}", col, roughness=0.78)
        _add_child_box(root, f"Box_{idx}", (sx, sy, sz), (0, 0, sz * 0.5), material=mat, bevel_width=0.002)

def spawn_occluder(idx, existing_positions=None):
    kinds = ["smartphone", "pen", "mouse", "cable", "folder", "notebook", "mug", "box"]
    weights = [1.5, 1.2, 1.2, 0.4, 1.2, 1.2, 1.2, 1.0]
    kind = random.choices(kinds, weights=weights, k=1)[0]

    root = bpy.data.objects.new(f"Distractor_{kind}_{idx}", None)
    bpy.context.collection.objects.link(root)

    if kind == "smartphone":
        _build_smartphone(root, idx)
    elif kind == "pen":
        _build_pen(root, idx)
    elif kind == "mouse":
        _build_mouse(root, idx)
    elif kind == "cable":
        _build_cable(root, idx)
    else:
        _build_classic_office(root, kind, idx)

    px, py = random.uniform(-0.46, 0.46), random.uniform(-0.32, 0.34)
    if existing_positions:
        for _ in range(20):
            cx, cy = random.uniform(-0.46, 0.46), random.uniform(-0.32, 0.34)
            if all(math.hypot(cx - ox, cy - oy) >= 0.12 for ox, oy in existing_positions):
                px, py = cx, cy
                break

    root.location = (px, py, 0.0)
    root.rotation_euler = Euler((0.0, 0.0, random.uniform(0.0, 2.0 * math.pi)), "XYZ")
    return root, (px, py), kind