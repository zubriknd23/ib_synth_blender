import math
import random
import bpy
from mathutils import Euler, Vector

def setup_world_and_weather(scene, rand_cfg):
    world = bpy.data.worlds.new("SynthWorld")
    scene.world = world
    if world.node_tree is None and hasattr(world, "use_nodes"):
        world.use_nodes = True

    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    if rand_cfg.get("enable_lighting", True):
        presets = [
            ("bright_office", (0.85, 0.88, 0.94), random.uniform(0.75, 1.35)),
            ("neutral_day", (0.72, 0.74, 0.78), random.uniform(0.50, 0.95)),
            ("warm_evening", (0.62, 0.48, 0.36), random.uniform(0.28, 0.60)),
            ("low_light_night", (0.10, 0.13, 0.20), random.uniform(0.10, 0.25)),
        ]
        lighting_mode, sky_col, strength = random.choice(presets)
    else:
        lighting_mode, sky_col, strength = "neutral_day", (0.8, 0.84, 0.90), 0.9

    bg.inputs["Color"].default_value = (*sky_col, 1.0)
    bg.inputs["Strength"].default_value = strength

    fog_density = 0.0
    if rand_cfg.get("enable_weather_fog", True) and random.random() < 0.30:
        lo, hi = rand_cfg.get("fog_density_range", [0.0, 0.025])
        fog_density = random.uniform(lo, hi)
        if fog_density > 0.001:
            vol = nodes.new("ShaderNodeVolumeScatter")
            vol.inputs["Color"].default_value = (0.80, 0.82, 0.86, 1.0)
            vol.inputs["Density"].default_value = fog_density
            vol.inputs["Anisotropy"].default_value = random.uniform(0.1, 0.5)
            links.new(vol.outputs["Volume"], out.inputs["Volume"])

    return {
        "lighting_mode": lighting_mode,
        "ambient_strength": round(strength, 3),
        "fog_density": round(fog_density, 4),
    }

def setup_lights(rand_cfg):
    lights_meta = []
    enable = rand_cfg.get("enable_lighting", True)

    key_data = bpy.data.lights.new(name="Key_Light", type="AREA")
    key_data.energy = random.uniform(35.0, 150.0) if enable else 85.0
    key_data.size = random.uniform(0.35, 1.35) if enable else 0.75
    key_data.color = (
        random.choice([(1.0, 0.90, 0.76), (1.0, 1.0, 1.0), (0.84, 0.93, 1.0)])
        if enable else (1.0, 1.0, 1.0)
    )
    key_obj = bpy.data.objects.new(name="Key_Light", object_data=key_data)
    bpy.context.collection.objects.link(key_obj)
    key_obj.location = (
        (random.uniform(-0.8, 0.8), random.uniform(-0.7, 0.7), random.uniform(1.3, 2.4))
        if enable else (0.2, -0.3, 1.8)
    )
    key_obj.rotation_euler = Euler(
        (math.radians(random.uniform(-22, 22) if enable else 0),
         math.radians(random.uniform(-22, 22) if enable else 0), 0.0),
        "XYZ",
    )
    lights_meta.append({"type": "AREA", "energy": round(key_data.energy, 2)})

    if enable and random.random() < 0.75:
        fill_data = bpy.data.lights.new(name="Fill_Light", type="POINT")
        fill_data.energy = random.uniform(12.0, 75.0)
        fill_data.color = random.choice([(1.0, 0.86, 0.70), (0.86, 0.94, 1.0), (1.0, 0.98, 0.95)])
        fill_obj = bpy.data.objects.new(name="Fill_Light", object_data=fill_data)
        bpy.context.collection.objects.link(fill_obj)
        fill_obj.location = (random.uniform(-1.2, 1.2), random.uniform(-1.0, 0.8), random.uniform(0.55, 1.5))
        lights_meta.append({"type": "POINT", "energy": round(fill_data.energy, 2)})

    return lights_meta

def randomize_materials(env_objs, rand_cfg):
    if not rand_cfg.get("enable_materials", True):
        return
    for obj in env_objs:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or not mat.node_tree:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                r, g, b, a = bsdf.inputs["Base Color"].default_value
                jitter = lambda v: max(0.03, min(0.95, v + random.uniform(-0.18, 0.18)))
                bsdf.inputs["Base Color"].default_value = (jitter(r), jitter(g), jitter(b), a)
                bsdf.inputs["Roughness"].default_value = random.uniform(0.22, 0.92)

def setup_cctv_camera(scene, mode, focus_point, rand_cfg):
    cam_data = bpy.data.cameras.new("CCTV_Camera")
    cam_obj = bpy.data.objects.new("CCTV_Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    jitter = rand_cfg.get("enable_camera_jitter", True)
    fov_lo, fov_hi = rand_cfg.get("camera_fov_range", [35.0, 62.0])
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(random.uniform(fov_lo, fov_hi) if jitter else 48.0)

    if mode == "checkpoint_desk":
        dist = random.uniform(0.58, 1.25) if jitter else 0.90
        azimuth = math.radians(random.uniform(-165, -15) if jitter else -90)
        elev = math.radians(random.uniform(32, 78) if jitter else 55)
    else:
        dist = random.uniform(0.68, 1.40) if jitter else 1.05
        azimuth = math.radians(random.uniform(-160, -20) if jitter else -90)
        elev = math.radians(random.uniform(22, 65) if jitter else 42)

    cx = focus_point.x + dist * math.cos(elev) * math.cos(azimuth)
    cy = focus_point.y + dist * math.cos(elev) * math.sin(azimuth)
    cz = max(0.22, focus_point.z + dist * math.sin(elev))
    cam_obj.location = Vector((cx, cy, cz))

    offset = Vector((random.uniform(-0.10, 0.10), random.uniform(-0.10, 0.10), 0.0)) if jitter else Vector((0, 0, 0))
    direction = (focus_point + offset) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    return cam_obj, {
        "location": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "fov_deg": round(math.degrees(cam_data.angle), 2),
        "distance_m": round(dist, 3),
    }