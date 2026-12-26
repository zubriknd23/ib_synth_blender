import json
import os
import bpy
from bpy_extras.object_utils import world_to_camera_view
from core.scene_builder import get_mesh_hierarchy

def compute_object_bbox(scene, camera, root_obj, ann_cfg):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = get_mesh_hierarchy(root_obj)
    if not meshes:
        return None

    res_x = scene.render.resolution_x
    res_y = scene.render.resolution_y
    cam_loc = camera.matrix_world.translation

    world_verts = []
    for obj in meshes:
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        mw = eval_obj.matrix_world
        for v in eval_mesh.vertices:
            world_verts.append(mw @ v.co)
        eval_obj.to_mesh_clear()

    if not world_verts:
        return None

    max_samples = ann_cfg.get("raycast_samples", 140)
    step = max(1, len(world_verts) // max_samples)
    sampled_verts = world_verts[::step]

    in_frame_uv = []
    visible_uv = []
    mesh_set = set(meshes)

    for v_world in sampled_verts:
        proj = world_to_camera_view(scene, camera, v_world)
        if proj.z <= 0.0:
            continue
        if 0.0 <= proj.x <= 1.0 and 0.0 <= proj.y <= 1.0:
            u = proj.x
            v = 1.0 - proj.y
            in_frame_uv.append((u, v))

            ray_vec = v_world - cam_loc
            dist = ray_vec.length
            if dist < 1e-4:
                continue
            hit, hit_loc, _, _, hit_obj, _ = scene.ray_cast(
                depsgraph, cam_loc, ray_vec / dist, distance=dist + 0.03
            )
            if not hit or (hit_obj in mesh_set) or ((hit_loc - v_world).length < 0.025):
                visible_uv.append((u, v))

    if not in_frame_uv:
        return None

    visibility = len(visible_uv) / len(in_frame_uv)
    if visibility < ann_cfg.get("min_visibility_ratio", 0.15):
        return None

    pts = visible_uv if len(visible_uv) >= 6 else in_frame_uv
    if visibility > 0.72:
        full_uv = []
        for v_world in world_verts:
            proj = world_to_camera_view(scene, camera, v_world)
            if proj.z > 0.0:
                u = max(0.0, min(1.0, proj.x))
                v = max(0.0, min(1.0, 1.0 - proj.y))
                full_uv.append((u, v))
        if full_uv:
            pts = full_uv

    u_min = max(0.0, min(p[0] for p in pts))
    u_max = min(1.0, max(p[0] for p in pts))
    v_min = max(0.0, min(p[1] for p in pts))
    v_max = min(1.0, max(p[1] for p in pts))

    px_w = (u_max - u_min) * res_x
    px_h = (v_max - v_min) * res_y
    min_px = ann_cfg.get("min_bbox_pixels", 12)
    if px_w < min_px or px_h < min_px:
        return None

    return {
        "yolo": [
            round((u_min + u_max) * 0.5, 6),
            round((v_min + v_max) * 0.5, 6),
            round(u_max - u_min, 6),
            round(v_max - v_min, 6),
        ],
        "coco_bbox": [
            round(u_min * res_x, 2),
            round(v_min * res_y, 2),
            round(px_w, 2),
            round(px_h, 2),
        ],
        "area": round(px_w * px_h, 2),
        "visibility": round(visibility, 3),
    }

def write_yolo_label(label_path, detections):
    lines = [
        f"{d['class_id']} {d['yolo'][0]:.6f} {d['yolo'][1]:.6f} {d['yolo'][2]:.6f} {d['yolo'][3]:.6f}"
        for d in detections
    ]
    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def write_yolo_yaml(output_dir, classes):
    yaml_path = os.path.join(output_dir, "data.yaml")
    lines = [
        f"path: {os.path.abspath(output_dir)}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for c in classes:
        lines.append(f"  {c['id']}: {c['name']}")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

class CocoAccumulator:
    def __init__(self, classes):
        self.data = {
            "info": {"description": "Synthetic IB Prohibited Devices Dataset (Blender 5.2.6)"},
            "images": [],
            "annotations": [],
            "categories": [
                {"id": c["id"], "name": c["name"], "supercategory": "ib_prohibited_item"}
                for c in classes
            ],
        }
        self._ann_id = 1

    def add_image(self, image_id, file_name, width, height, detections):
        self.data["images"].append(
            {"id": image_id, "file_name": file_name, "width": width, "height": height}
        )
        for det in detections:
            self.data["annotations"].append(
                {
                    "id": self._ann_id,
                    "image_id": image_id,
                    "category_id": det["class_id"],
                    "bbox": det["coco_bbox"],
                    "area": det["area"],
                    "iscrowd": 0,
                    "visibility": det["visibility"],
                }
            )
            self._ann_id += 1

    def save(self, filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
