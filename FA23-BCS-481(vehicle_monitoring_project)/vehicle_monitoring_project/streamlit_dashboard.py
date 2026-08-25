import streamlit as st
import cv2, imutils
from datetime import datetime
import numpy as np
import os
from vehicle_monitoring_alert import load_yolo, yolo_detect, detect_color, load_smtp_config, send_email
from ultralytics import YOLO
import easyocr

def main():
    st.set_page_config(page_title="Vehicle Monitoring Dashboard", layout="wide")
    st.title("🚗 Vehicle Monitoring Alert Dashboard")

    video_source = st.sidebar.radio("Video Source", ["Webcam", "Upload Video"])
    send_email_toggle = st.sidebar.checkbox("Send Email Alerts", value=True)
    uploaded_file = st.sidebar.file_uploader("Upload video", type=["mp4","avi"]) if video_source=="Upload Video" else None
    start_btn = st.sidebar.button("Start")
    stop_btn = st.sidebar.button("Stop")

    if 'running' not in st.session_state: st.session_state.running = False
    if 'plate_gallery' not in st.session_state: st.session_state.plate_gallery = []
    if start_btn: st.session_state.running = True
    if stop_btn: st.session_state.running = False

    net, ln, _ = load_yolo()
    lp_model = YOLO(r"models/yolov8n-license-plate.pt")
    ocr_reader = easyocr.Reader(['en'], gpu=False)
    smtp_conf = load_smtp_config()

    with open("models/coco.names", "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    VEHICLE_CLASSES = ["car", "truck", "bus", "motorbike"]

    PLATE_DIR = "detected_plates"
    os.makedirs(PLATE_DIR, exist_ok=True)

    if video_source=="Webcam":
        cap = cv2.VideoCapture(0)
    else:
        if uploaded_file is None:
            st.warning("Upload a video to start.")
            st.stop()
        with open("temp_video.mp4","wb") as f:
            f.write(uploaded_file.read())
        cap = cv2.VideoCapture("temp_video.mp4")

col1, col2 = st.columns([3,1])
frame_placeholder = col1.empty()
plate_preview_placeholder = col2.empty()
log_placeholder = st.sidebar.empty()
seen_recent = set()

def detect_plate_yolo(frame):
    results = lp_model.predict(source=frame, conf=0.55, iou=0.5, imgsz=640, verbose=False)
    if results and len(results[0].boxes.xyxy) > 0:
        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            w, h = x2-x1, y2-y1
            if 2 <= w/max(h,1) <= 5:
                crop = frame[y1:y2, x1:x2]
                if crop is not None and crop.size > 0:
                    return crop
    return None

def read_plate_text(plate_img):
    if plate_img is None or plate_img.size==0: return ""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    results = ocr_reader.readtext(gray)
    texts = [r[1] for r in results if r[2] > 0.4]
    return " ".join(texts).strip()

while st.session_state.running and cap.isOpened():
    grabbed, frame = cap.read()
    if not grabbed or frame is None:
        break

    frame = imutils.resize(frame, width=900)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    yolo_dets = yolo_detect(frame, net, ln, class_names)
    log_texts=[]
    latest_plate = None
    latest_plate_text = ""
    latest_vehicle_class = ""

    for (bbox, conf, cls_name) in yolo_dets:
        if cls_name not in VEHICLE_CLASSES: continue
        x, y, w, h = bbox
        if w<=0 or h<=0: continue
        crop = frame[y:y+h, x:x+w]
        if crop is None or crop.size==0: continue

        color = detect_color(crop)
        plate_img = detect_plate_yolo(crop)
        plate_text = read_plate_text(plate_img) if plate_img is not None else ""

        ts = datetime.now()
        log_texts.append(f"{ts.strftime('%H:%M:%S')} | {cls_name} | {color} | {plate_text or 'N/A'}")

        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"{cls_name} | {color} | {plate_text or 'N/A'}",
                    (x, max(20,y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        if plate_img is not None and plate_img.size > 0:
            plate_rgb = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)
            latest_plate = plate_rgb
            latest_plate_text = plate_text
            latest_vehicle_class = cls_name
            filename = f"{ts.strftime('%Y%m%d_%H%M%S')}_{plate_text or 'unknown'}.jpg"
            cv2.imwrite(os.path.join(PLATE_DIR, filename), plate_img)

        key = (plate_text.strip().upper(), color, cls_name)
        if send_email_toggle and key not in seen_recent and smtp_conf.get("username"):
            seen_recent.add(key)
            if len(seen_recent) > 500: seen_recent.clear()
            image_bytes = None
            if plate_img is not None and plate_img.size > 0:
                _, buf = cv2.imencode(".jpg", plate_img)
                image_bytes = buf.tobytes()
            send_email(
                smtp_conf,
                f"Vehicle Alert - {ts.strftime('%Y-%m-%d %H:%M:%S')}",
                f"Type: {cls_name}\nColor: {color}\nPlate: {plate_text or 'N/A'}",
                image_bytes
            )

    if frame is not None and frame.size > 0:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB")

    if latest_plate is not None:
        plate_preview_placeholder.image(
            latest_plate,
            caption=f"{latest_vehicle_class} Plate: {latest_plate_text or 'N/A'}",
            use_container_width=True
        )
    else:
        plate_preview_placeholder.empty()

    log_placeholder.text("\n".join(log_texts[-10:]))

    cap.release()
    st.success("Stream ended.")

if __name__ == "__main__":
    main()
