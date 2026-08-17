import base64
import io
import os

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from groq import Groq
from PIL import Image, ImageOps

load_dotenv()

app = Flask(__name__)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)
MODEL = "qwen/qwen3.6-27b"  # يدعم نص وصور بنفس الموديل، ما في داعي لمزوّد ثاني

MAX_IMAGE_DIMENSION = 1024
JPEG_QUALITY = 80


def resize_image(image_bytes: bytes) -> bytes:
    """يصغّر الصورة ويصحح دورانها (EXIF) ويحولها JPEG مضغوط قبل الإرسال للموديل."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buffer.getvalue()


@app.route("/", methods=["GET"])
def health_check():
    # Render يستخدم هذا الرابط للتأكد إن السيرفر حي
    return jsonify({"status": "ok"})


@app.route("/v1/coach/advice", methods=["POST"])
def coach_advice():
    data = request.get_json(silent=True) or {}

    try:
        steps = int(data.get("steps", 0))
        goal = int(data.get("goal", 10000))
        calories = float(data.get("calories", 0))
        distance_km = float(data.get("distanceKm", 0))
        active_minutes = int(data.get("activeMinutes", 0))
    except (ValueError, TypeError) as err:
        print("Data parsing error:", err)
        return jsonify({"error": "Invalid numeric data in request"}), 400

    prompt = (
        f"أنت مدرب لياقة ودود. المستخدم مشى {steps} خطوة من هدف {goal} اليوم، "
        f"حرق {calories:.0f} سعرة، قطع {distance_km:.2f} كم، ونشط لمدة {active_minutes} دقيقة. "
        f"اكتب نصيحة قصيرة ومشجعة بجملة أو جملتين بالعربية، بدون مقدمات."
    )

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        advice = completion.choices[0].message.content.strip()
        return jsonify({"advice": advice})
    except Exception as e:
        print("\n--- GROQ API ERROR (advice) ---")
        print(e)
        print("--------------------------------\n")
        return jsonify({"error": str(e)}), 500


@app.route("/v1/meals/analyze", methods=["POST"])
def analyze_meal():
    if "photo" not in request.files:
        return jsonify({"error": "no photo field in request"}), 400

    photo = request.files["photo"]
    original_bytes = photo.read()

    try:
        resized_bytes = resize_image(original_bytes)
    except Exception as e:
        print("\n--- IMAGE RESIZE ERROR ---")
        print(e)
        print("---------------------------\n")
        return jsonify({"error": "Could not process the uploaded image"}), 400

    print(f"Original image: {len(original_bytes)} bytes -> Resized: {len(resized_bytes)} bytes")

    b64_image = base64.b64encode(resized_bytes).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{b64_image}"

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "صف هذه الوجبة بإيجاز بالعربية (المكونات الرئيسية فقط)، بجملة أو جملتين، بدون مقدمات.",
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
        description = completion.choices[0].message.content.strip()
        return jsonify({"description": description, "estimatedCalories": None})
    except Exception as e:
        print("\n--- GROQ API ERROR (analyze) ---")
        print(e)
        print("----------------------------------\n")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
