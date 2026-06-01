import cv2
import os
import numpy as np
from config import YOLO_CONF_THRESHOLD, YOLO_NMS_THRESHOLD, TARGET_OBJECTS

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_CFG     = os.path.join(BASE_DIR, "models/yolov3.cfg")
MODEL_WEIGHTS = os.path.join(BASE_DIR, "models/yolov3.weights")
COCO_NAMES    = os.path.join(BASE_DIR, "models/coco.names")

if not all(os.path.exists(p) for p in [MODEL_CFG, MODEL_WEIGHTS, COCO_NAMES]):
    raise FileNotFoundError(
        "YOLO model dosyaları bulunamadı!\n"
        f"  {MODEL_CFG}\n  {MODEL_WEIGHTS}\n  {COCO_NAMES}"
    )

net = cv2.dnn.readNetFromDarknet(MODEL_CFG, MODEL_WEIGHTS)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

with open(COCO_NAMES) as f:
    classes = [line.strip() for line in f.readlines()]

layer_names   = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

print(f"✅ YOLO yüklendi — {len(classes)} sınıf")


def yolo_analiz(frame, conf_threshold=YOLO_CONF_THRESHOLD, nms_threshold=YOLO_NMS_THRESHOLD):
    """
    BGR frame alır, nesne tespiti yapar.
    rpicam-still → cv2.imread → BGR zinciri olduğu için swapRB=False.
    """
    height, width = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame, 1 / 255.0, (416, 416),
        swapRB=False,   # BGR geldiği için False — DEĞİŞTİRME
        crop=False
    )

    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores    = detection[5:]
            class_id  = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence > conf_threshold:
                cx = int(detection[0] * width)
                cy = int(detection[1] * height)
                w  = int(detection[2] * width)
                h  = int(detection[3] * height)
                boxes.append([int(cx - w/2), int(cy - h/2), w, h])
                confidences.append(confidence)
                class_ids.append(class_id)

    detections = []
    if not boxes:
        return detections

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

    for i in indexes.flatten():
        x, y, w, h = boxes[i]
        label = classes[class_ids[i]] if class_ids[i] < len(classes) else "unknown"
        detections.append({
            "label":      label,
            "confidence": confidences[i],
            "box":        (x, y, x + w, y + h),
            "is_target":  label in TARGET_OBJECTS
        })

    print(f"🔍 YOLO: {len(detections)} nesne → {[d['label'] for d in detections]}")
    return detections


def yolo_ciz(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        renk = (0, 255, 0) if det.get("is_target") else (0, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
        cv2.putText(
            frame, f"{det['label']} {det['confidence']:.0%}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2
        )
    return frame


def yolo_rapor_olustur(detections):
    if not detections:
        return "YOLO: Herhangi bir nesne algılanmadı."

    lines = [f"🎯 YOLO Raporu ({len(detections)} nesne):"]
    for i, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det["box"]
        w, h = x2 - x1, y2 - y1
        hedef = " ⚠️ HEDEF" if det.get("is_target") else ""
        lines.append(
            f"\nNesne {i}: {det['label'].upper()}{hedef}\n"
            f"  Güven   : %{det['confidence']*100:.1f}\n"
            f"  Pozisyon: x={x1}, y={y1}\n"
            f"  Boyut   : {w}×{h} px"
        )
    return "\n".join(lines)


def hedef_nesne_var_mi(detections):
    return any(d.get("is_target") for d in detections)