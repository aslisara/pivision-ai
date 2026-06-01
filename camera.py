import os
import time
import shutil
import cv2
from dotenv import load_dotenv
load_dotenv()

LAST_IMAGE = '/home/aslisara/pivision-ai/images/last.jpg'


def fotograf_cek(dosya_adi="images/raw.jpg"):
    try:
        os.system("pkill -f rpicam")
        os.system("pkill -f libcamera")
    except Exception:
        pass

    time.sleep(0.5)

    command = (
        f"rpicam-still -o {dosya_adi} "
        "--width 1280 --height 720 "
        "--timeout 1200 "
        "--autofocus-mode auto "
        "--autofocus-on-capture "
        "--awb auto "
        "--ev 0 "
        "--quality 95 "
        "--nopreview"
    )

    ret = os.system(command)

    if ret != 0 or not os.path.exists(dosya_adi):
        print(f"Kamera hatasi: {dosya_adi} olusturulamadi.")
        return None

    frame = cv2.imread(dosya_adi)
    if frame is None:
        return None

    frame = cv2.rotate(frame, cv2.ROTATE_180)
    cv2.imwrite(dosya_adi, frame)

    try:
        shutil.copy(dosya_adi, LAST_IMAGE)
    except Exception:
        pass

    print(f"Fotograf cekildi → {dosya_adi}")
    return frame


def hedef_ciz(frame, text="CENTER TARGET"):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    box_w, box_h = 260, 260
    x1 = cx - box_w // 2
    y1 = cy - box_h // 2
    x2 = cx + box_w // 2
    y2 = cy + box_h // 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(frame, text, (x1, max(20, y1 - 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return frame