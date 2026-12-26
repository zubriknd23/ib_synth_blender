import argparse
import json
import math
import os
import random
import sys
from collections import Counter
import bpy
from mathutils import Vector

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.scene_builder import clear_scene, build_environment, spawn_target_object, spawn_occluder
from core.randomizer import setup_world_and_weather, setup_lights, randomize_materials, setup_cctv_camera
from core.annotator import compute_object_bbox, write_yolo_label, write_yolo_yaml, CocoAccumulator
from core.compositor import list_backgrounds, find_suspicious_backgrounds, composite_on_real_background

def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Blender 5.2.6 IB Synthetic Dataset Generator")
    parser.add_argument("--config", type=str, default=os.path.join(PROJECT_ROOT, "config_train.json"))
    return parser.parse_args(argv)

def configure_render(scene, render_cfg, transparent=False):
    engine = render_cfg.get("engine", "BLENDER_EEVEE")
    if engine == "BLENDER_EEVEE_NEXT" and bpy.app.version >= (5, 0, 0):
        engine = "BLENDER_EEVEE"
    scene.render.engine = engine

    scene.render.resolution_x = render_cfg.get("resolution_x", 640)
    scene.render.resolution_y = render_cfg.get("resolution_y", 640)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent

    if transparent:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
    else:
        fmt = render_cfg.get("file_format", "JPEG")
        scene.render.image_settings.file_format = fmt
        scene.render.image_settings.color_mode = "RGB"
        if fmt == "JPEG":
            scene.render.image_settings.quality = render_cfg.get("jpeg_quality", 90)

    samples = render_cfg.get("samples", 24)
    if engine == "BLENDER_EEVEE":
        scene.eevee.taa_render_samples = samples
    elif engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True

def place_objects_non_overlapping(classes, assets_dir, count):
    placed = []
    positions = []

    x_lim, y_lim, min_dist = (-0.42, 0.42), (-0.28, 0.28), 0.17

    selected_classes = random.sample(classes, k=min(count, len(classes)))
    while len(selected_classes) < count:
        selected_classes.append(random.choice(classes))
    random.shuffle(selected_classes)

    for idx, cls in enumerate(selected_classes):
        obj = spawn_target_object(cls["name"], assets_dir, idx)

        px, py = 0.0, 0.0
        for _ in range(30):
            cand_x = random.uniform(*x_lim)
            cand_y = random.uniform(*y_lim)
            if all(math.hypot(cand_x - ox, cand_y - oy) >= min_dist for ox, oy in positions):
                px, py = cand_x, cand_y
                break

        positions.append((px, py))
        obj.location.x += px
        obj.location.y += py
        obj.rotation_euler.z += random.uniform(0.0, 2.0 * math.pi)
        placed.append((cls, obj))

    return placed, positions

def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    random.seed(cfg.get("seed", 303))

    out_dir = os.path.abspath(os.path.join(PROJECT_ROOT, cfg["output_dir"]))
    assets_dir = os.path.abspath(os.path.join(PROJECT_ROOT, cfg["assets_dir"]))
    bg_dir = os.path.abspath(os.path.join(PROJECT_ROOT, cfg.get("backgrounds_dir", "./backgrounds")))
    bg_files = list_backgrounds(bg_dir)

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    classes = cfg["classes"]
    coco_train = CocoAccumulator(classes)
    coco_val = CocoAccumulator(classes)
    metadata_log = []

    num_images = cfg.get("num_images", 600)
    split_idx = int(num_images * cfg.get("train_val_split", 0.85))
    final_fmt = cfg["render"].get("file_format", "JPEG")
    ext = ".jpg" if final_fmt == "JPEG" else ".png"

    sc_cfg = cfg["scenarios"]
    desk_ratio = sc_cfg.get("checkpoint_desk_ratio", 0.5)
    empty_ratio = sc_cfg.get("empty_scene_ratio", 0.07)
    real_bg_ratio = sc_cfg.get("real_bg_ratio", 0.15)

    if bg_files and real_bg_ratio > 0.0:
        print(f"[Real-BG] Найдено реальных фонов: {len(bg_files)} (доля композитинга: {int(real_bg_ratio*100)}%)")
        flagged = find_suspicious_backgrounds(bg_files)
        if flagged:
            print(f"[ВНИМАНИЕ] В папке backgrounds/ есть подозрительные имена: {flagged}")
            print("           Убедитесь, что на фоновых фото НЕТ флешек, оружия, камер или диктофонов!")
    else:
        print(f"[Real-BG] Режим 3D-интерьеров Blender (real_bg_ratio={real_bg_ratio}, файлов в backgrounds/: {len(bg_files)}).")

    tmp_fg_path = os.path.join(out_dir, "_tmp_fg_rgba.png")

    for i in range(num_images):
        clear_scene()
        scene = bpy.context.scene

        is_empty = random.random() < empty_ratio
        use_real_bg = bool(bg_files) and (random.random() < real_bg_ratio)
        configure_render(scene, cfg["render"], transparent=use_real_bg)

        mode = "checkpoint_desk" if random.random() < desk_ratio else "office_room"
        env_objs = []
        if not use_real_bg:
            env_objs = build_environment(mode)
            randomize_materials(env_objs, cfg["randomization"])

        if is_empty:
            placed_targets, occupied_pos = [], []
        else:
            obj_lo, obj_hi = sc_cfg["objects_per_scene"]
            placed_targets, occupied_pos = place_objects_non_overlapping(
                classes, assets_dir, random.randint(obj_lo, obj_hi)
            )

        distractor_kinds = []
        if cfg["randomization"].get("enable_occlusions", True):
            if is_empty:
                if use_real_bg and random.random() < 0.40:
                    occ_count = 0
                else:
                    e_lo, e_hi = sc_cfg.get("empty_distractors_per_scene", [1, 3])
                    occ_count = random.randint(e_lo, e_hi)
            else:
                occ_lo, occ_hi = sc_cfg["occluders_per_scene"]
                occ_count = random.randint(occ_lo, occ_hi)

            for oi in range(occ_count):
                _, pos, kind = spawn_occluder(oi, existing_positions=occupied_pos)
                occupied_pos.append(pos)
                distractor_kinds.append(kind)

        rand_for_world = dict(cfg["randomization"])
        if use_real_bg:
            rand_for_world["enable_weather_fog"] = False
        world_meta = setup_world_and_weather(scene, rand_for_world)
        lights_meta = setup_lights(cfg["randomization"])

        focus = Vector((0.0, 0.0, 0.04))
        camera, cam_meta = setup_cctv_camera(scene, mode, focus, cfg["randomization"])
        bpy.context.view_layer.update()

        split = "train" if i < split_idx else "val"
        stem = f"frame_{i:05d}"
        img_rel = f"images/{split}/{stem}{ext}"
        img_abs = os.path.join(out_dir, img_rel)
        lbl_abs = os.path.join(out_dir, f"labels/{split}/{stem}.txt")

        bg_used_name = None
        if use_real_bg:
            scene.render.filepath = tmp_fg_path
            bpy.ops.render.render(write_still=True)
            bg_path = random.choice(bg_files)
            bg_used_name = os.path.basename(bg_path)
            composite_on_real_background(tmp_fg_path, bg_path, img_abs, file_format=final_fmt)
        else:
            scene.render.filepath = img_abs
            bpy.ops.render.render(write_still=True)

        detections = []
        for cls, root_obj in placed_targets:
            bbox = compute_object_bbox(scene, camera, root_obj, cfg["annotation"])
            if bbox is not None:
                bbox["class_id"] = cls["id"]
                bbox["class_name"] = cls["name"]
                detections.append(bbox)

        write_yolo_label(lbl_abs, detections)
        coco_acc = coco_train if split == "train" else coco_val
        coco_acc.add_image(
            image_id=i + 1,
            file_name=img_rel,
            width=scene.render.resolution_x,
            height=scene.render.resolution_y,
            detections=detections,
        )

        metadata_log.append({
            "frame_id": i + 1,
            "split": split,
            "mode": "real_bg" if use_real_bg else mode,
            "background_file": bg_used_name,
            "is_empty_scene": is_empty,
            "distractors": distractor_kinds,
            "image": img_rel,
            "world": world_meta,
            "lights": lights_meta,
            "camera": cam_meta,
            "num_detections": len(detections),
            "classes_present": [d["class_name"] for d in detections],
        })
        tag = "EMPTY" if is_empty else f"det={len(detections)}"
        bg_tag = f"real_bg({bg_used_name})" if use_real_bg else mode
        print(f"[{i + 1}/{num_images}] {bg_tag} | {split} | {tag} | деструкторов: {len(distractor_kinds)}")

    if os.path.exists(tmp_fg_path):
        os.remove(tmp_fg_path)

    write_yolo_yaml(out_dir, classes)
    coco_train.save(os.path.join(out_dir, "annotations_train_coco.json"))
    coco_val.save(os.path.join(out_dir, "annotations_val_coco.json"))
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata_log, f, ensure_ascii=False, indent=2)

    cls_counts = Counter(c for m in metadata_log for c in m["classes_present"])
    empty_total = sum(1 for m in metadata_log if m["is_empty_scene"])
    real_bg_total = sum(1 for m in metadata_log if m["mode"] == "real_bg")
    print("\n" + "=" * 60)
    print(f"Готово! Датасет сохранён в: {out_dir}")
    print(f"Всего кадров: {num_images} | Пустых: {empty_total} | Real-BG: {real_bg_total}")
    print(f"Объектов по классам: {dict(cls_counts)}")
    print("=" * 60)

if __name__ == "__main__":
    main()
