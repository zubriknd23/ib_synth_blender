import argparse
import os
import sys
import torch
from ultralytics import YOLO

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def parse_args():
    parser = argparse.ArgumentParser(description="Обучение детектора ИБ")
    parser.add_argument(
        "--data",
        type=str,
        default="./output/dataset_balanced/data.yaml",
        help="Путь к файлу data.yaml датасета",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Базовая модель",
    )
    parser.add_argument("--epochs", type=int, default=45, help="Количество эпох обучения")
    parser.add_argument("--imgsz", type=int, default=640, help="Размер входного изображения")
    parser.add_argument("--batch", type=int, default=16, help="Размер батча")
    parser.add_argument("--lr0", type=float, default=None, help="Начальный learning rate")
    parser.add_argument("--name", type=str, default="ib_detector_balanced", help="Имя запуска в runs/detect/")
    parser.add_argument("--device", type=str, default="auto", help="Устройство: auto, 0 (GPU), cpu")
    return parser.parse_args()

def main():
    args = parse_args()

    data_path = os.path.abspath(args.data)
    if not os.path.exists(data_path):
        print(f"Файл датасета не найден: {data_path}")
        print("Сначала сгенерируйте датасет: generate_dataset.py -- --config config_train.json")
        sys.exit(1)

    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    project_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "runs", "detect"))

    print("=" * 64)
    print(f"Датасет:     {data_path}")
    print(f"Модель:      {args.model}")
    print(f"Устройство:  {device} (CUDA доступна: {torch.cuda.is_available()})")
    print(f"Эпох:        {args.epochs} | Batch: {args.batch} | Imgsz: {args.imgsz} | lr0: {args.lr0 or 'auto'}")
    print(f"Сохранение:  {os.path.join(project_dir, args.name)}")
    print("=" * 64)

    model = YOLO(args.model)

    train_kwargs = dict(
        data=data_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch if device != "cpu" else min(args.batch, 8),
        device=device,
        project=project_dir,
        name=args.name,
        exist_ok=True,
        patience=15,
        pretrained=True,
        cos_lr=True,
        hsv_h=0.025,
        hsv_s=0.55,
        hsv_v=0.40,
        degrees=20.0,
        translate=0.12,
        scale=0.50,
        perspective=0.0005,
        fliplr=0.5,
        flipud=0.10,
        mosaic=1.0,
        close_mosaic=10,
        mixup=0.05,
        erasing=0.05,
        workers=2 if os.name == "nt" else 4,
    )
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0
        train_kwargs["optimizer"] = "AdamW"
        train_kwargs["warmup_epochs"] = 2.0
        train_kwargs["mosaic"] = 0.5
        train_kwargs["flipud"] = 0.0

    results = model.train(**train_kwargs)

    if hasattr(model, "trainer") and getattr(model.trainer, "best", None):
        actual_best = str(model.trainer.best)
    else:
        actual_best = os.path.join(project_dir, args.name, "weights", "best.pt")

    print("\n" + "=" * 64)
    print("Обучение завершено!")
    print(f"Лучшие веса сохранены в: {os.path.abspath(actual_best)}")
    if hasattr(results, "results_dict"):
        metrics = results.results_dict
        print("Ключевые метрики на валидации:")
        for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            if k in metrics:
                print(f"  {k}: {metrics[k]:.4f}")
    print("=" * 64)

if __name__ == "__main__":
    main()
