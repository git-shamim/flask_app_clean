# model/imagenet_model.py

import numpy as np
import os
import logging
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.preprocessing import image

# Food-related keywords (extended with Indian foods too)
FOOD_KEYWORDS = {
    "pizza", "sandwich", "burger", "hotdog", "burrito", "taco",
    "salad", "soup", "noodles", "spaghetti", "cake", "dessert",
    "meat", "steak", "rice", "bread", "food", "dish", "plate",
    "fries", "coffee", "biryani", "idli", "dosa", "samosa", "paneer",
    "chapati", "tikka", "dal", "saag", "kheer", "halwa", "poha", "ladoo"
}

# Lazy loader for the model
_mobilenet_model = None
_clip_model = None
_clip_processor = None
_torch = None

CLIP_FOOD_THRESHOLD = float(os.getenv("CLIP_FOOD_THRESHOLD", "0.18"))

FOOD_CANDIDATE_LABELS = [
    "chicken biryani", "vegetable biryani", "mutton biryani", "pulao",
    "hakka noodles", "chow mein", "ramen", "spaghetti", "pasta carbonara",
    "fried rice", "butter chicken", "paneer butter masala", "dal tadka",
    "samosa", "dosa", "idli", "pizza", "burger", "sandwich", "taco",
    "burrito", "salad", "soup", "fries", "cake", "ice cream", "coffee"
]

def get_mobilenet_model():
    global _mobilenet_model
    if _mobilenet_model is None:
        logging.info("🔄 Loading MobileNetV2 model with ImageNet weights...")
        _mobilenet_model = mobilenet_v2.MobileNetV2(weights="imagenet")
    return _mobilenet_model

def classify_with_imagenet(pil_image, top_k=3):
    """
    Run classification using MobileNetV2 on an input PIL image.
    Returns top-k decoded predictions.
    """
    img = pil_image.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = mobilenet_v2.preprocess_input(x)

    model = get_mobilenet_model()
    preds = model.predict(x, verbose=0)
    decoded = mobilenet_v2.decode_predictions(preds, top=top_k)[0]
    return decoded


def _load_clip_model():
    global _clip_model, _clip_processor, _torch
    if _clip_model is None or _clip_processor is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        logging.info("🔄 Loading CLIP food classifier...")
        _torch = torch
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _clip_model, _clip_processor, _torch


def classify_with_food_clip(pil_image, top_k=5, labels=None):
    """
    Classify image against a curated list of food dish labels using CLIP.
    Returns list of tuples: (id, label, prob)
    """
    if labels is None:
        labels = FOOD_CANDIDATE_LABELS

    model, processor, torch = _load_clip_model()
    text_inputs = [f"a photo of {label}" for label in labels]
    inputs = processor(text=text_inputs, images=pil_image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = outputs.logits_per_image[0].softmax(dim=0)
    k = min(top_k, len(labels))
    top_vals, top_idx = torch.topk(probs, k=k)

    result = []
    for i in range(k):
        idx = int(top_idx[i].item())
        result.append(("clip", labels[idx], float(top_vals[i].item())))
    return result


def classify_food_candidates(pil_image, top_k=8):
    """
    Return merged candidate labels from CLIP food-label model and ImageNet model.
    """
    candidates = []

    # 1) CLIP candidates (preferred for dish-level labels)
    try:
        clip_preds = classify_with_food_clip(pil_image, top_k=min(5, top_k))
        candidates.extend(clip_preds)
    except Exception:
        logging.debug("CLIP food classification unavailable; falling back to ImageNet only.", exc_info=True)

    # 2) ImageNet candidates
    try:
        im_preds = classify_with_imagenet(pil_image, top_k=min(8, top_k))
        for ident, lbl, prob in im_preds:
            candidates.append((ident, lbl.replace("_", " "), float(prob)))
    except Exception:
        logging.debug("ImageNet candidate extraction failed.", exc_info=True)

    # dedupe by label, keep highest prob
    best = {}
    for ident, lbl, prob in candidates:
        key = lbl.lower().strip()
        prev = best.get(key)
        if prev is None or prob > prev[2]:
            best[key] = (ident, lbl, prob)

    merged = sorted(best.values(), key=lambda x: x[2], reverse=True)
    return merged[:top_k]

def is_food_image(pil_image, threshold=0.7, top_k=3):
    """
    Determine if the image contains food based on top-k predictions.
    Returns: (is_food: bool, label: str, confidence: float)
    """
    # Try CLIP dish-level classifier first for better cuisine coverage.
    try:
        clip_preds = classify_with_food_clip(pil_image, top_k=3)
        best_id, best_label, best_prob = clip_preds[0]
        if best_prob >= CLIP_FOOD_THRESHOLD:
            return True, best_label, best_prob
    except Exception:
        logging.debug("CLIP primary food detection failed; using ImageNet fallback.", exc_info=True)

    predictions = classify_with_imagenet(pil_image, top_k=top_k)
    for _, label, prob in predictions:
        if any(keyword in label.lower() for keyword in FOOD_KEYWORDS) and prob >= threshold:
            return True, label, prob
    return False, predictions[0][1], predictions[0][2]
