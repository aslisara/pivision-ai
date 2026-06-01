import os
from google import genai
from google.genai import types
from config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)


def gemini_analiz(filepath, yolo_detections=None):
    """
    Fotoğrafı Gemini'ye gönderir, güvenlik analizi döner.
    yolo_detections: opsiyonel — YOLO bulgularını prompt'a ekler.
    """
    try:
        if not os.path.exists(filepath):
            return f"❌ Dosya bulunamadı: {filepath}"
        if os.path.getsize(filepath) == 0:
            return f"❌ Dosya boş: {filepath}"

        with open(filepath, "rb") as f:
            image_bytes = f.read()

        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/jpeg"
        )

        # YOLO bulguları varsa prompt'a ekle
        yolo_not = ""
        if yolo_detections:
            etiketler = [d["label"] for d in yolo_detections]
            yolo_not = f"\nYOLO modeli şu nesneleri tespit etti: {', '.join(etiketler)}.\n"

        prompt = f"""Bu görüntüyü akıllı güvenlik kamerası gibi analiz et.{yolo_not}
Kısa Türkçe rapor ver:
1. Ana nesne veya kişi
2. Ne oluyor?
3. Arka plan nasıl?
4. Şüpheli bir durum var mı?
5. Risk seviyesi: LOW / MEDIUM / HIGH

Cevap kısa ve net olsun."""

        response = client.models.generate_content(
            model="models/gemini-2.0-flash",
            contents=[prompt, image_part]
        )

        return response.text.strip()

    except Exception as e:
        return f"⚠️ Gemini analiz hatası: {e}"