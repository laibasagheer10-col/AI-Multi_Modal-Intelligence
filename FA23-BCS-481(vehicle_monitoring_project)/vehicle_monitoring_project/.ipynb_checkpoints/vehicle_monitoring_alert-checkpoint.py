import os
import json
from datetime import datetime
import cv2
import numpy as np
import imutils
import easyocr
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

MODEL_DIR = "models"
YOLO_CFG = os.path.join(MODEL_DIR, "yolov3.cfg")
YOLO_WEIGHTS = os.path.join(MODEL_DIR, "yolov3.weights")
YOLO_NAMES = os.path.join(MODEL_DIR, "coco.names")
HAAR_CASCADE_PATH = os.path.join(MODEL_DIR, "car.xml")
SMTP_CONFIG_PATH = "smtp_config.json"

VEHICLE_CLASSES = {"car", "bus", "truck", "motorbike", "motorcycle"}


# ---------------------------------------------------------------------
# ✅ FIXED: SMTP CONFIG LOADER (MATCHES YOUR smtp_config.json EXACTLY)
# ---------------------------------------------------------------------
def load_smtp_config(path=SMTP_CONFIG_PATH):
    if os.path.exists(path):
        with open(path, "r") as f:
            conf = json.load(f)
            return {
                "host": conf.get("host"),
                "port": conf.get("port", 587),
                "username": conf.get("username"),
                "password": conf.get("password"),
                "from_email": conf.get("from_email"),
                "to_email": conf.get("to_email"),
                "use_tls": conf.get("use_tls", True)
            }

    # fallback to environment variables
    return {
        "host": os.getenv("SMTP_SERVER"),
        "port": int(os.getenv("SMTP_PORT") or 587),
        "username": os.getenv("SMTP_USER"),
        "password": os.getenv("SMTP_PASS"),
        "from_email": os.getenv("SMTP_FROM"),
        "to_email": os.getenv("SMTP_TO"),
        "use_tls": True
    }


# ---------------------------------------------------------------------
# ✅ FIXED: EMAIL SENDING FUNCTION (NOW USES CORRECT KEYS)
# ---------------------------------------------------------------------
def send_email(smtp_conf, subject, body, image_bytes=None, image_name="plate.jpg"):
    msg = MIMEMultipart()
    msg["From"] = smtp_conf["from_email"]
    msg["To"] = smtp_conf["to_email"]
    msg["Subject"] = subject

    msg.attach(MIMEText(body, "plain"))

    # If screenshot image exists, attach it
    if image_bytes:
        img = MIMEImage(image_bytes, name=image_name)
        msg.attach(img)

    try:
        print("[INFO] Connecting to SMTP server...")

        server = smtplib.SMTP(smtp_conf["host"], smtp_conf["port"], timeout=10)

        if smtp_conf.get("use_tls", True):
            server.starttls()

        print("[INFO] Logging in...")
        server.login(smtp_conf["username"], smtp_conf["password"])

        print("[INFO] Sending email...")
        server.send_message(msg)
        server.quit()

        print(f"[INFO] Email sent successfully → {smtp_conf['to_email']}")
    except Exception as e:
        print(f"[ERROR] Email sending failed: {e}")


# ---------------------------------------------------------------------
# YOLO + COLOR + PLATE DETECTION (same as yours)
# ---------------------------------------------------------------------
def load_yolo(cfg_path=YOLO_CFG, weights_path=YOLO_WEIGHTS, names_path=YOLO_NAMES):
    net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
    ln = net.getLayerNames()
    try:
        out_layers = net.getUnconnectedOutLayers()
        ln = [ln[i - 1] for i in out_layers.flatten()]
    except:
        ln = [ln[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    with open(names_path, "r") as f:
        classes = [c.strip() for c in f.readlines()]
    return net, ln, classes


def yolo_detect(frame, net, ln, classes, conf_threshold=0.4, nms_threshold=0.4):
    (H, W) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416,416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(ln)

    boxes, confidences, classIDs = [], [], []

    for out in outs:
        for det in out:
            scores = det[5:]
            classID = int(np.argmax(scores))
            conf = float(scores[classID])
            if conf > conf_threshold:
                box = det[0:4] * np.array([W,H,W,H])
                (cX, cY, width, height) = box.astype("int")
                x = int(cX - width/2)
                y = int(cY - height/2)
                boxes.append([x,y,int(width),int(height)])
                confidences.append(conf)
                classIDs.append(classID)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

    detections = []
    if len(idxs) > 0:
        for i in idxs.flatten():
            detections.append((boxes[i], confidences[i], classes[classIDs[i]]))
    return detections


def haar_detect(gray_frame, cascade):
    return cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=3, minSize=(60,60))


COLOR_RANGES = {
    "red": [((0,60,30),(10,255,255)), ((160,60,30),(179,255,255))],
    "blue": [((90,60,40),(140,255,255))],
    "green": [((35,40,40),(85,255,255))],
    "yellow": [((15,80,80),(35,255,255))],
    "white": [((0,0,200),(180,30,255))],
    "black": [((0,0,0),(180,255,40))],
    "gray": [((0,0,40),(180,30,200))]
}


def detect_color(bgr_crop):
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h,w = hsv.shape[:2]
    best_color = "unknown"
    best_count = 0
    total = h*w

    for color,ranges in COLOR_RANGES.items():
        count=0
        for (lower, upper) in ranges:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            count += cv2.countNonZero(mask)
        if count>best_count:
            best_count=count
            best_color=color

    if total==0 or best_count/total<0.05:
        return "unknown"
    return best_color


def detect_plate(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(gray, 30, 200)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:60]

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02*peri, True)
        if len(approx)==4:
            x,y,w,h = cv2.boundingRect(approx)
            if w>60 and h>15 and 2<=w/h<=7:
                return image[y:y+h, x:x+w]
    return None


ocr_reader = easyocr.Reader(['en'], gpu=False)

def read_plate_text(plate_img):
    if plate_img is None or plate_img.size==0:
        return ""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    results = ocr_reader.readtext(gray)
    texts = [r[1] for r in results if r[2]>0.4]
    return " ".join(texts).strip()
