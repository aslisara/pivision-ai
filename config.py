import os
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_TOKEN", "")
GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY", "")

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
RAW_IMAGE      = os.path.join(BASE_DIR, "images/raw.jpg")
DETECTED_IMAGE = os.path.join(BASE_DIR, "images/detected.jpg")
LAST_IMAGE     = os.path.join(BASE_DIR, "images/last.jpg")
DB_NAME        = os.path.join(BASE_DIR, "pivision.db")

os.makedirs(os.path.join(BASE_DIR, "images"), exist_ok=True)

YOLO_CONF_THRESHOLD = 0.3
YOLO_NMS_THRESHOLD  = 0.4

TARGET_OBJECTS = [
    "person", "car", "motorcycle", "bus", "truck",
    "bicycle", "cat", "dog", "bird", "backpack",
    "handbag", "bottle", "cell phone", "laptop"
]