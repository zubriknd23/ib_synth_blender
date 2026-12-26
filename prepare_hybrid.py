import argparse
import os
import random
import shutil
import sys

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_CLASSES = {
    0: "usb_drive",
    1: "weapon",
    2: "camera",
    3: "voice_recorder",
}

def parse_args():
    parser = argparse.ArgumentParser(description="Сборка гибридного датасета")
    parser.add_argument("--synth", type=str, default="./output/dataset_balanced", help="Папка синтетического датасета")
    parser.add_argument("--real", type=str, default="./real_data", help="Папка с реальными фото")
    parser.add_argument("--out", type=str, default="./output/dataset_hybrid", help="Выходная папка гибридного датасета")
    parser.add_argument("--real-repeat", type=int, default=3, help="Во сколько раз продублировать реальные train-фото")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Доля реальных фото, отправляемых в val")
    parser.add_argument("--seed", type=int, default=42, help="Seed для воспроизводимого разбиения")
    return parser.parse_args()

def copy_split_files(src_dir, dst_dir, split):
    src_img_dir = os.path.join(src_dir, "images", split)
    src_lbl_dir = os.path.join(src_dir, "labels", split)
    dst_img_dir = os.path.join(dst_dir, "images", split)
    dst_lbl_dir = os.path.join(dst_dir, "labels", split)
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    count = 0
    if not os.path.isdir(src_img_dir):
        return 0
    for fname in sorted(os.listdir(src_img_dir)):
        if not fname.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(fname)[0]
        shutil.copy2(os.path.join(src_img_dir, fname), os.path.join(dst_img_dir, f"synth_{fname}"))
        lbl_src = os.path.join(src_lbl_dir, f"{stem}.txt")
        lbl_dst = os.path.join(dst_lbl_dir, f"synth_{stem}.txt")
        if os.path.exists(lbl_src):
            shutil.copy2(lbl_src, lbl_dst)
        else:
            open(lbl_dst, "w", encoding="utf-8").close()
        count += 1
    return count

def collect_real_pairs(real_dir):
    img_dir = os.path.join(real_dir, "images")
    lbl_dir = os.path.join(real_dir, "labels")
    pairs = []
    skipped = 0
    if os.path.isdir(img_dir):
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith(IMG_EXTS):
                continue
            stem = os.path.splitext(fname)[0]
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
            if os.path.exists(lbl_path):
                pairs.append((os.path.join(img_dir, fname), lbl_path))
            else:
                skipped += 1
    return pairs, skipped

def collect_negatives(real_dir):
    neg_dir = os.path.join(real_dir, "negatives")
    if not os.path.isdir(neg_dir):
        return []
    return sorted(
        os.path.join(neg_dir, f)
        for f in os.listdir(neg_dir)
        if f.lower().endswith(IMG_EXTS)
    )

def parse_names_from_yaml(yaml_path):
    if not os.path.exists(yaml_path):
        return dict(DEFAULT_CLASSES)
    names = {}
    in_names = False
    with open(yaml_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip()
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("names:"):
                in_names = True
                continue
            if in_names:
                if not raw_line.startswith((" ", "\t")):
                    break
                if ":" in stripped:
                    k, v = stripped.split(":", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k.isdigit() and v:
                        names[int(k)] = v
    return names if names else dict(DEFAULT_CLASSES)

def write_data_yaml(out_dir, class_names):
    out_yaml = os.path.join(out_dir, "data.yaml")
    posix_out = out_dir.replace("\\", "/")
    lines = [
        f"path: {posix_out}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for cid in sorted(class_names):
        lines.append(f"  {cid}: {class_names[cid]}")
    with open(out_yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_yaml

def main():
    args = parse_args()
    random.seed(args.seed)

    synth_dir = os.path.abspath(args.synth)
    real_dir = os.path.abspath(args.real)
    out_dir = os.path.abspath(args.out)

    if not os.path.isdir(synth_dir):
        print(f"[ОШИБКА] Синтетический датасет не найден: {synth_dir}")
        sys.exit(1)

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    s_train = copy_split_files(synth_dir, out_dir, "train")
    s_val = copy_split_files(synth_dir, out_dir, "val")

    pairs, skipped = collect_real_pairs(real_dir)
    negatives = collect_negatives(real_dir)

    if not pairs and not negatives:
        print(f"Папка {real_dir} пуста или не содержит размеченных пар images/ + labels/.")
        print("Создайте real_data/images/, real_data/labels/ и real_data/negatives/.")

    random.shuffle(pairs)
    val_count = max(1, int(round(len(pairs) * args.val_ratio))) if len(pairs) >= 5 else 0
    real_val = pairs[:val_count]
    real_train = pairs[val_count:]

    r_train_added = 0
    for idx, (img_p, lbl_p) in enumerate(real_train):
        ext = os.path.splitext(img_p)[1]
        for rep in range(max(1, args.real_repeat)):
            tag = f"real_{idx:04d}_r{rep}"
            shutil.copy2(img_p, os.path.join(out_dir, "images", "train", f"{tag}{ext}"))
            shutil.copy2(lbl_p, os.path.join(out_dir, "labels", "train", f"{tag}.txt"))
            r_train_added += 1

    r_val_added = 0
    for idx, (img_p, lbl_p) in enumerate(real_val):
        ext = os.path.splitext(img_p)[1]
        tag = f"real_val_{idx:04d}"
        shutil.copy2(img_p, os.path.join(out_dir, "images", "val", f"{tag}{ext}"))
        shutil.copy2(lbl_p, os.path.join(out_dir, "labels", "val", f"{tag}.txt"))
        r_val_added += 1

    neg_added = 0
    for idx, neg_p in enumerate(negatives):
        ext = os.path.splitext(neg_p)[1]
        tag = f"real_neg_{idx:04d}"
        shutil.copy2(neg_p, os.path.join(out_dir, "images", "train", f"{tag}{ext}"))
        open(os.path.join(out_dir, "labels", "train", f"{tag}.txt"), "w", encoding="utf-8").close()
        neg_added += 1

    class_names = parse_names_from_yaml(os.path.join(synth_dir, "data.yaml"))
    out_yaml = write_data_yaml(out_dir, class_names)

    print("=" * 64)
    print(f"Гибридный датасет собран: {out_dir}")
    print(f"  Синтетика:       train={s_train}, val={s_val}")
    print(f"  Реальные: train={len(real_train)} (x{args.real_repeat} -> {r_train_added}), val={r_val_added}")
    if skipped:
        print(f"  Пропущено фото без .txt разметки: {skipped}")
    print(f"  Реальные пустые: {neg_added}")
    print(f"  Конфиг YOLO: {out_yaml}")
    print("=" * 64)

if __name__ == "__main__":
    main()