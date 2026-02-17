# playground/calorie_estimator/calorie_estimator_routes.py

import os
from flask import Blueprint, render_template, request, current_app

# ─── Blueprint Registration ────────────────────────────────────────────────
calorie_estimator_bp = Blueprint(
    'calorie_estimator_bp', __name__, template_folder='templates'
)

# ─── Environment Flags ─────────────────────────────────────────────────────
USE_BLIP = os.getenv("USE_BLIP", "0") == "1"
FOOD_DETECT_THRESHOLD = float(os.getenv("FOOD_DETECT_THRESHOLD", "0.45"))
USE_GROQ_IDENTIFY = os.getenv("USE_GROQ_IDENTIFY", "1") == "1"
GROQ_IDENTIFY_MODEL = os.getenv("GROQ_IDENTIFY_MODEL", "balanced")


def _groq_identify_food(query_groq, pred_text: str, cuisine_hint: str = ""):
    hint = cuisine_hint.strip() or "general"
    prompt = (
        "Infer the most likely food dish from visual classifier hints.\n"
        "Focus on practical dish names users expect (e.g., biryani, butter chicken, dosa, pasta).\n"
        "If uncertain, still return the best single dish guess.\n"
        f"Cuisine/context hint: {hint}\n"
        f"Visual labels: {pred_text}\n\n"
        "Return only the dish name, nothing else."
    )
    raw = (query_groq(
        prompt,
        model_choice=GROQ_IDENTIFY_MODEL,
        max_tokens=20,
        temperature=0.2,
        timeout=15,
    ) or "").strip()
    if not raw or raw.startswith("❌"):
        return ""
    return raw.split("\n")[0].strip(" -•*")

@calorie_estimator_bp.route("/playground/food-calorie-estimator", methods=["GET", "POST"])
def calorie_estimator():
    result = {}
    uploaded_file = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        manual_food_name = request.form.get("manual_food_name", "").strip()
        cuisine_hint = request.form.get("cuisine_hint", "").strip()

        current_app.logger.info("📥 Received POST to calorie estimator")

        # Lazy import to avoid loading heavy deps at app startup.
        try:
            from PIL import Image
            from playground.calorie_estimator.utils.genai_client import query_groq
            from playground.calorie_estimator.utils.imagenet_model import is_food_image, classify_food_candidates
            from playground.calorie_estimator.utils.prompts_auto import (
                get_calorie_estimation_prompt,
                get_health_evaluation_prompt,
            )
        except Exception as exc:
            result["error"] = (
                "Calorie estimator dependencies are not installed. "
                f"Import error: {exc}"
            )
            return render_template(
                "playground/calorie_estimator.html",
                result=result,
                uploaded_filename=uploaded_file.filename if uploaded_file else None,
            )

        food_name = ""
        try:
            if manual_food_name:
                food_name = manual_food_name
                result["detection"] = f"✍️ Using provided food name: {manual_food_name}"
            elif uploaded_file:
                image = Image.open(uploaded_file).convert("RGB")
                is_food, label, confidence = is_food_image(image, threshold=FOOD_DETECT_THRESHOLD)

                if is_food:
                    food_name = label
                    result["detection"] = f"✅ Detected as: {label} ({confidence:.2%} confidence)"
                else:
                    preds = classify_food_candidates(image, top_k=8)
                    pred_text = ", ".join([f"{lbl} ({prob:.0%})" for _, lbl, prob in preds])
                    result["imagenet_top_labels"] = pred_text

                    if USE_GROQ_IDENTIFY:
                        inferred = _groq_identify_food(
                            query_groq=query_groq,
                            pred_text=pred_text,
                            cuisine_hint=cuisine_hint,
                        )
                        if inferred and inferred.lower() != "non-food":
                            food_name = inferred
                            result["detection"] = f"🧠 GenAI identified: {inferred}"
                    if not food_name and USE_BLIP:
                        from playground.calorie_estimator.utils.food_name_infer import infer_food_from_caption
                        inferred_name, caption = infer_food_from_caption(image)
                        if inferred_name and inferred_name.lower() != "unknown":
                            food_name = inferred_name
                            result["caption"] = caption
                            result["detection"] = f"🧠 GenAI identified: {inferred_name}"

            if not food_name:
                result["error"] = (
                    "Couldn't identify this food confidently. Please type the food name and submit again."
                )
            else:
                result["food_name"] = food_name
                result["calories"] = query_groq(get_calorie_estimation_prompt(food_name))
                result["health_eval"] = query_groq(get_health_evaluation_prompt(food_name), max_tokens=250)
        except Exception as e:
            current_app.logger.error(f"❌ Image processing error: {e}")
            result["error"] = "Unable to process the uploaded image."

    return render_template(
        "playground/calorie_estimator.html",
        result=result,
        uploaded_filename=uploaded_file.filename if uploaded_file else None,
    )
