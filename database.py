import sqlite3
from datetime import datetime
from config import DB_NAME


def db_init():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at  TEXT,
            yolo_rapor  TEXT,
            gemini_rapor TEXT,
            image_path  TEXT,
            risk_level  TEXT
        )
    """)
    conn.commit()
    conn.close()
    print(f"✅ Veritabanı hazır → {DB_NAME}")


def risk_bul(rapor):
    """Gemini veya YOLO raporundan risk seviyesi çıkarır."""
    rapor_upper = rapor.upper()
    if "HIGH" in rapor_upper:
        return "HIGH"
    elif "MEDIUM" in rapor_upper:
        return "MEDIUM"
    elif "LOW" in rapor_upper:
        return "LOW"
    return "UNKNOWN"


def log_kaydet(yolo_rapor, image_path, gemini_rapor=""):
    """YOLO + Gemini raporlarını birlikte kaydeder."""
    # Risk seviyesini önce Gemini'den, yoksa YOLO'dan çıkar
    risk = risk_bul(gemini_rapor) if gemini_rapor else risk_bul(yolo_rapor)

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO logs (created_at, yolo_rapor, gemini_rapor, image_path, risk_level)
        VALUES (?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        yolo_rapor,
        gemini_rapor,
        image_path,
        risk
    ))
    conn.commit()
    conn.close()
    return risk


def son_kayitlari_getir(limit=5):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT created_at, risk_level, yolo_rapor, gemini_rapor
        FROM logs
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows