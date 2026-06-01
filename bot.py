import os
import cv2
import asyncio
from datetime import datetime

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

from config import TELEGRAM_TOKEN, RAW_IMAGE, DETECTED_IMAGE, LAST_IMAGE
from camera import fotograf_cek, hedef_ciz
from database import db_init, log_kaydet, son_kayitlari_getir
from yolo_detector import yolo_analiz, yolo_ciz, yolo_rapor_olustur
from ai_analyzer import gemini_analiz   # ← EKLENDİ

ALARM_ACTIVE = True


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "✅ *PiVision-AI aktif*\n\n"
        "/capture — Fotoğraf çek, YOLO + Gemini analizi yap\n"
        "/last    — Son görüntüyü gönder\n"
        "/logs    — Son 5 kaydı göster\n"
        "/status  — Sistem durumu\n"
        "/alarm\\_on  — Alarmı aç\n"
        "/alarm\\_off — Alarmı kapat",
        parse_mode="Markdown"
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    durum = "🟢 Aktif" if ALARM_ACTIVE else "🔴 Kapalı"
    await update.message.reply_text(
        f"✅ *Sistem çalışıyor*\n"
        f"📷 Kamera : Pi Camera (rpicam-still)\n"
        f"🧠 YOLO   : YOLOv3-tiny\n"
        f"🤖 AI     : Gemini 2.0 Flash Lite\n"
        f"🚨 Alarm  : {durum}",
        parse_mode="Markdown"
    )


async def capture_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("📸 Fotoğraf çekiliyor...")

    loop = asyncio.get_running_loop()

    # 1. Fotoğraf çek
    frame = await loop.run_in_executor(None, fotograf_cek, RAW_IMAGE)
    if frame is None:
        await update.message.reply_text("⚠️ Kamera görüntüsü alınamadı.")
        return

    # 2. YOLO analizi
    await update.message.reply_text("🔍 YOLO nesne tespiti yapılıyor...")
    detections = await loop.run_in_executor(None, yolo_analiz, frame)

    # 3. Kutuları çiz
    if detections:
        frame = yolo_ciz(frame, detections)
    else:
        frame = hedef_ciz(frame, "NO OBJECT DETECTED")

    cv2.imwrite(DETECTED_IMAGE, frame)
    yolo_rapor = yolo_rapor_olustur(detections)

    # 4. Gemini analizi
    await update.message.reply_text("🤖 Gemini görüntü analiz ediyor...")
    gemini_rapor = await loop.run_in_executor(
        None, gemini_analiz, DETECTED_IMAGE, detections
    )

    # 5. Veritabanına kaydet
    risk = log_kaydet(yolo_rapor, DETECTED_IMAGE, gemini_rapor)

    # 6. Telegram mesajı
    risk_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(risk, "⚪")
    mesaj = (
        f"📦 *PiVision-AI Raporu*\n\n"
        f"{yolo_rapor}\n\n"
        f"🤖 *Gemini Analizi:*\n{gemini_rapor}\n\n"
        f"{risk_emoji} *Risk:* {risk}\n"
        f"🕒 {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
    )

    # Telegram 4096 karakter sınırı
    if len(mesaj) > 4096:
        mesaj = mesaj[:4090] + "..."

    await update.message.reply_text(mesaj, parse_mode="Markdown")

    with open(DETECTED_IMAGE, "rb") as photo:
        await update.message.reply_photo(photo=photo)


async def last_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not os.path.exists(LAST_IMAGE):
        await update.message.reply_text("⚠️ Henüz görüntü yok.")
        return
    with open(LAST_IMAGE, "rb") as photo:
        await update.message.reply_photo(photo=photo)


async def logs_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    rows = son_kayitlari_getir(5)
    if not rows:
        await update.message.reply_text("Henüz kayıt yok.")
        return

    risk_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
    mesaj = "📋 *Son Kayıtlar:*\n\n"

    for created_at, risk, yolo_rapor, gemini_rapor in rows:
        emoji = risk_emoji.get(risk, "⚪")
        ozet = (gemini_rapor or yolo_rapor or "")[:120]
        mesaj += f"{emoji} `{created_at}` — {risk}\n_{ozet}..._\n\n"

    await update.message.reply_text(mesaj, parse_mode="Markdown")


async def alarm_on_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global ALARM_ACTIVE
    ALARM_ACTIVE = True
    await update.message.reply_text("🚨 Alarm açıldı.")


async def alarm_off_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global ALARM_ACTIVE
    ALARM_ACTIVE = False
    await update.message.reply_text("🔕 Alarm kapatıldı.")


if __name__ == "__main__":
    if not TELEGRAM_TOKEN:
        raise ValueError("TELEGRAM_TOKEN bulunamadı — .env dosyasını kontrol et.")

    db_init()
    print("🤖 PiVision-AI başlatılıyor...")

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start",     start_command))
    app.add_handler(CommandHandler("capture",   capture_command))
    app.add_handler(CommandHandler("last",      last_command))
    app.add_handler(CommandHandler("logs",      logs_command))
    app.add_handler(CommandHandler("status",    status_command))
    app.add_handler(CommandHandler("alarm_on",  alarm_on_command))
    app.add_handler(CommandHandler("alarm_off", alarm_off_command))

    app.run_polling()