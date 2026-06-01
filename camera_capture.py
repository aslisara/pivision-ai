import sys
import os
import requests

sys.path.insert(0, '/home/aslisara/pivision-ai')
os.chdir('/home/aslisara/pivision-ai')

from dotenv import load_dotenv
load_dotenv()

from camera import fotograf_cek, hedef_ciz
from yolo_detector import yolo_analiz, yolo_ciz, yolo_rapor_olustur
import cv2

RAW_IMAGE      = '/home/aslisara/pivision-ai/images/raw.jpg'
DETECTED_IMAGE = '/home/aslisara/pivision-ai/images/detected.jpg'
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN')
CHAT_ID        = '1275954088'

def telegram_foto_gonder(image_path, caption):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(image_path, 'rb') as photo:
        requests.post(url, data={
            'chat_id': CHAT_ID,
            'caption': caption
        }, files={'photo': photo}, timeout=15)

def main():
    frame = fotograf_cek(RAW_IMAGE)
    if frame is None:
        print("HATA: Kamera goruntusu alinamadi.")
        return

    detections = yolo_analiz(frame)

    if detections:
        frame = yolo_ciz(frame, detections)
    else:
        frame = hedef_ciz(frame, "NO OBJECT DETECTED")

    cv2.imwrite(DETECTED_IMAGE, frame)

    rapor = yolo_rapor_olustur(detections)
    print(rapor)

    telegram_foto_gonder(DETECTED_IMAGE, rapor[:1024])
    print("Telegram'a gonderildi!")

if __name__ == '__main__':
    main()
