import argparse
import json
import os
import sys
from ultralytics import YOLO

SUPPORTED_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def parse_args():
    parser = argparse.ArgumentParser(description="Детекция запрещённых объектов на фотографиях")
    parser.add_argument("--source", type=str, required=True, help="Путь к фото или папке с фото")
    parser.add_argument(
        "--weights",
        type=str,
        default="./runs/detect/ib_detector/weights/best.pt",
        help="Путь к обученным весам .pt",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--iou", type=float, default=0.45, help="Порог NMS IoU")
    parser.add_argument("--out", type=str, default="./output/predictions", help="Папка сохранения результатов")
    return parser.parse_args()

def collect_images(source_path):
    if os.path.isfile(source_path):
        return [source_path]
    if os.path.isdir(source_path):
        return sorted(
            os.path.join(source_path, f)
            for f in os.listdir(source_path)
            if f.lower().endswith(SUPPORTED_IMG_EXTS)
        )
    return []

def main():
    args = parse_args()

    if not os.path.exists(args.weights):
        print(f"Файл весов не найден: {args.weights}")
        print("Сначала обучите модель командой: python train_detector.py")
        sys.exit(1)

    images = collect_images(args.source)
    if not images:
        print(f"Изображения не найдены по пути: {args.source}")
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)
    report = []

    for img_path in images:
        results = model.predict(
            source=img_path,
            conf=args.conf,
            iou=args.iou,
            verbose=False,
        )
        res = results[0]
        fname = os.path.basename(img_path)
        out_img = os.path.join(args.out, f"det_{fname}")
        res.save(filename=out_img)

        detections = []
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox_xyxy": [x1, y1, x2, y2],
                }
            )

        print(f"[ФОТО] {fname} -> найдено объектов: {len(detections)}")
        for d in detections:
            print(f"   - {d['class_name']}: {d['confidence']*100:.1f}% | bbox={d['bbox_xyxy']}")

        report.append({"file": fname, "saved_to": out_img, "detections": detections})

    report_path = os.path.join(args.out, "detection_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nГотово! Размеченные фото и отчёт сохранены в: {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()
