import os
from PIL import Image

USE_BLIP = os.getenv("USE_BLIP", "0") == "1"
device = None

# Lazy globals
_blip_processor = None
_blip_model = None
_torch = None

def _load_blip_model():
    """
    Load BLIP processor and model only once.
    """
    global _blip_processor, _blip_model, _torch, device
    if _blip_processor is None or _blip_model is None:
        import torch
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _torch = torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model.to(device)

def generate_caption(pil_image: Image.Image) -> str:
    """
    Generate a caption using BLIP, or return fallback if in minimal mode.
    """
    try:
        if not USE_BLIP:
            return "[BLIP disabled in Cloud Run – skipping caption generation]"

        _load_blip_model()
        inputs = _blip_processor(images=pil_image, return_tensors="pt").to(device)

        with _torch.no_grad():
            out = _blip_model.generate(**inputs)

        caption = _blip_processor.decode(out[0], skip_special_tokens=True)
        return caption

    except Exception as e:
        return f"Error generating caption: {e}"
