from pathlib import Path
import cv2

CLASSES = {0: "usb_drive", 1: "weapon", 2: "camera", 3: "voice_recorder"}
COLORS = {0: (255, 140, 0), 1: (0, 0, 230), 2: (0, 180, 0), 3: (0, 165, 255)}

img_dir = Path("images")
lbl_dir = Path("labels")
out_dir = Path("preview_checked")
out_dir.mkdir(exist_ok=True)

for txt_path in sorted(lbl_dir.glob("*.txt")):
    img_path = None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = img_dir / f"{txt_path.stem}{ext}"
        if cand.exists():
            img_path = cand
            break
    if img_path is None:
        print(f"[SKIP] Не найдено изображение для {txt_path.name}")
        continue

    img = cv2.imread(str(img_path))
    h_img, w_img = img.shape[:2]
    lines = [l.strip() for l in txt_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    for line in lines:
        parts = line.split()
        assert len(parts) == 5, f"Неверный формат строки в {txt_path.name}: {line}"
        cls_id = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])
        assert cls_id in CLASSES, f"Неизвестный класс {cls_id} в {txt_path.name}"
        assert 0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1, f"Координаты вне [0,1] в {txt_path.name}"

        x1 = int((xc - w / 2) * w_img)
        y1 = int((yc - h / 2) * h_img)
        x2 = int((xc + w / 2) * w_img)
        y2 = int((yc + h / 2) * h_img)

        color = COLORS[cls_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, f"{cls_id}:{CLASSES[cls_id]}", (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    out_file = out_dir / f"checked_{img_path.name}"
    cv2.imwrite(str(out_file), img)
    print(f"[OK] {img_path.name}: {len(lines)} объектов -> {out_file}")