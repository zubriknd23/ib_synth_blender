import glob
import io
import json
import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Детектор запрещённых устройств",
    page_icon="0",
    layout="wide",
)

CLASS_RU = {
    "usb_drive": "USB-флешка",
    "weapon": "Оружие",
    "camera": "Камера",
    "voice_recorder": "Диктофон",
}

RISK_LEVEL = {
    "weapon": "КРИТИЧЕСКИЙ",
    "camera": "ВЫСОКИЙ",
    "voice_recorder": "ВЫСОКИЙ",
    "usb_drive": "СРЕДНИЙ",
}

CLASS_COLORS_BGR = {
    "usb_drive": (255, 200, 0),
    "weapon": (50, 50, 255),
    "camera": (90, 220, 90),
    "voice_recorder": (40, 180, 255),
}

def discover_weights():
    found = glob.glob(os.path.join("runs", "**", "best.pt"), recursive=True)
    found = sorted(set(found), key=os.path.getmtime, reverse=True)

    def priority(path):
        p = path.replace("\\", "/").lower()
        if "hybrid" in p or "finetuned" in p:
            return 0
        if "balanced" in p:
            return 1
        return 2

    found.sort(key=priority)
    return found

@st.cache_resource
def load_model(weights_path: str):
    return YOLO(weights_path)

def draw_detections(pil_img: Image.Image, detections: list) -> Image.Image:
    img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
        cls_name = det["class_name"]
        conf = det["confidence"]
        color = CLASS_COLORS_BGR.get(cls_name, (255, 255, 255))

        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
        label = f"{cls_name} {conf * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        y_text_top = max(0, y1 - th - 10)
        cv2.rectangle(img_bgr, (x1, y_text_top), (x1 + tw + 8, y_text_top + th + 10), color, -1)
        cv2.putText(
            img_bgr,
            label,
            (x1 + 4, y_text_top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

def main():
    st.title("Детектор запрещённых устройств")
    st.caption(
        "Загрузите реальные фотографии — нейросеть найдёт USB-флешки, оружие, камеры видеонаблюдения и диктофоны. В боковой панели можно быстро сравнивать разные версии весов."
    )

    with st.sidebar:
        st.header("Параметры модели")
        discovered = discover_weights()
        if discovered:
            selected_weight = st.selectbox("Выберите обученные веса", options=discovered, index=0)
            weights_path = st.text_input("Или укажите путь вручную", value=selected_weight)
        else:
            default_w = os.path.join("runs", "detect", "ib_detector_balanced", "weights", "best.pt")
            weights_path = st.text_input("Путь к обученным весам", value=default_w)

        uploaded_weights = st.file_uploader("Либо загрузите файл весов", type=["pt"])
        if uploaded_weights is not None:
            os.makedirs("tmp_weights", exist_ok=True)
            weights_path = os.path.join("tmp_weights", uploaded_weights.name)
            with open(weights_path, "wb") as f:
                f.write(uploaded_weights.getbuffer())

        conf_thresh = st.slider("Порог уверенности", 0.05, 0.95, 0.25, 0.05)
        iou_thresh = st.slider("Порог перекрытия рамок", 0.10, 0.90, 0.45, 0.05)

        st.divider()
        st.subheader("Фильтр классов")
        enabled_classes = {
            cls: st.checkbox(f"{CLASS_RU[cls]} ({cls})", value=True)
            for cls in ("usb_drive", "weapon", "camera", "voice_recorder")
        }

    if not os.path.exists(weights_path):
        st.warning(
            f"Файл весов **{weights_path}** не найден. "
            "Запустите обучение командой `python train_detector.py`."
        )
        st.stop()

    try:
        model = load_model(weights_path)
    except Exception as exc:
        st.error(f"Не удалось загрузить веса модели: {exc}")
        st.stop()

    uploaded_files = st.file_uploader(
        "Загрузите фотографии для анализа",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Перетащите сюда ваши фотографии.")
        return

    all_reports = []

    for up_file in uploaded_files:
        pil_img = Image.open(up_file).convert("RGB")
        results = model.predict(source=pil_img, conf=conf_thresh, iou=iou_thresh, verbose=False)
        res = results[0]

        detections = []
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            if cls_name in enabled_classes and not enabled_classes[cls_name]:
                continue
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "class_ru": CLASS_RU.get(cls_name, cls_name),
                    "risk": RISK_LEVEL.get(cls_name, "ИНФО"),
                    "confidence": round(conf, 4),
                    "bbox_xyxy": [x1, y1, x2, y2],
                }
            )

        annotated_img = draw_detections(pil_img, detections)

        st.divider()
        st.subheader(f"📷 {up_file.name}")

        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_img, caption="Исходное фото", use_container_width=True)
        with col2:
            st.image(annotated_img, caption=f"Результат детекции (найдено: {len(detections)})", use_container_width=True)

        if detections:
            table_rows = [
                {
                    "Объект": d["class_ru"],
                    "Класс": d["class_name"],
                    "Уровень риска ИБ": d["risk"],
                    "Уверенность": f"{d['confidence'] * 100:.1f}%",
                    "Координаты [x1, y1, x2, y2]": str(d["bbox_xyxy"]),
                }
                for d in detections
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)
        else:
            st.success("Запрещённые объекты с заданным порогом уверенности не обнаружены.")

        buf = io.BytesIO()
        annotated_img.save(buf, format="JPEG", quality=92)
        st.download_button(
            label=f"Скачать размеченное фото ({up_file.name})",
            data=buf.getvalue(),
            file_name=f"detected_{up_file.name}",
            mime="image/jpeg",
            key=f"dl_{up_file.name}",
        )

        all_reports.append({"file": up_file.name, "detections": detections})

    st.divider()
    st.download_button(
        label="Скачать общий отчёт инцидентов",
        data=json.dumps(all_reports, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="ib_detection_report.json",
        mime="application/json",
    )

if __name__ == "__main__":
    main()