import os
import requests
import logging
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env for local development
load_dotenv()

# Constants / config
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Named model options (map friendly names to actual model ids)
SUPPORTED_MODELS = {
    "fast": os.getenv("GROQ_MODEL_FAST", "llama-3.1-8b-instant"),
    "balanced": os.getenv("GROQ_MODEL_BALANCED", "llama-3.3-70b-versatile"),
    "high_quality": os.getenv("GROQ_MODEL_HIGH_QUALITY", "llama-3.3-70b-versatile"),
}

# Default model choice (friendly name or explicit model id)
DEFAULT_MODEL_CHOICE = os.getenv("GROQ_MODEL_DEFAULT", "fast")
_UNAVAILABLE_MODELS = set()

# Only load if not already configured (helps in Cloud Run)
if not GROQ_API_KEY:
    logger.warning("⚠️ GROQ_API_KEY not set. GenAI functionality will be disabled.")


def list_supported_models():
    """Return a dict of supported friendly names -> model ids (for UI)."""
    return SUPPORTED_MODELS.copy()


def _resolve_model_candidates(model_choice):
    """
    Given `model_choice` (either friendly key like 'fast' or explicit model id),
    return an ordered list of model ids to try.
    """
    if not model_choice:
        model_choice = DEFAULT_MODEL_CHOICE

    # If user passed a friendly name
    if model_choice in SUPPORTED_MODELS:
        primary = SUPPORTED_MODELS[model_choice]
    else:
        # treat as explicit model name
        primary = model_choice

    # Build candidate fallback order:
    # 1) primary (explicit or resolved friendly)
    # 2) if primary != balanced -> try 'balanced'
    # 3) finally try 'fast'
    candidates = [primary]
    balanced = SUPPORTED_MODELS.get("balanced")
    fast = SUPPORTED_MODELS.get("fast")

    if balanced and balanced not in candidates:
        candidates.append(balanced)
    if fast and fast not in candidates:
        candidates.append(fast)

    # Remove duplicates while preserving order
    seen = set()
    uniq = []
    for m in candidates:
        if m not in seen:
            uniq.append(m)
            seen.add(m)
    # Skip models known to be unavailable/decommissioned in this process.
    return [m for m in uniq if m not in _UNAVAILABLE_MODELS]


def query_groq(prompt, model_choice=None, max_tokens=500, temperature=0.7, timeout=20):
    """
    Query the Groq LLM API with a prompt, supporting multiple model options and automatic fail-over.

    Args:
        prompt (str): The user query.
        model_choice (str): Friendly name ('fast','balanced','high_quality') or explicit model id.
        max_tokens (int): Token cap for output.
        temperature (float): Creativity control.
        timeout (int): HTTP request timeout in seconds.

    Returns:
        str: Model response or error message.
    """
    if not GROQ_API_KEY:
        return "❌ Missing GROQ_API_KEY. Please configure it in Secret Manager or .env"

    if not prompt or not prompt.strip():
        logger.warning("⚠️ Skipped empty prompt.")
        return "⚠️ Empty prompt received."

    candidates = _resolve_model_candidates(model_choice)
    if not candidates:
        return "❌ No available Groq models are configured."

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload_base = {
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant specialized in food, nutrition, and healthy eating."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature
    }

    last_http_error_text = None

    for model in candidates:
        payload = {"model": model, **payload_base}
        try:
            logger.debug("Trying Groq model: %s", model)
            response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=timeout)
            # Raise for status to catch 4xx/5xx
            response.raise_for_status()
            data = response.json()

            # defensive checks for expected json shape
            if ("choices" in data and data["choices"]
                    and "message" in data["choices"][0]
                    and "content" in data["choices"][0]["message"]):
                return data["choices"][0]["message"]["content"].strip()
            else:
                logger.error("❌ Unexpected response structure from Groq.")
                return "❌ Unexpected response structure from Groq."

        except requests.exceptions.Timeout:
            logger.error("❌ Timeout while querying Groq (model=%s).", model)
            return "❌ Request to Groq timed out."

        except requests.exceptions.HTTPError as http_err:
            status = http_err.response.status_code
            text = http_err.response.text
            lower_text = text.lower()
            last_http_error_text = f"HTTPError {status}: {text}"

            # Detect decommissioned / invalid-model errors and try next candidate
            if status == 400 and ("decommissioned" in lower_text or "model_decommissioned" in lower_text):
                _UNAVAILABLE_MODELS.add(model)
                logger.warning("⚠️ Model '%s' is unavailable; skipping it for this session.", model)
                continue
            logger.error("❌ Groq request failed (model=%s, status=%s).", model, status)
            if status == 400 and "invalid_request_error" in lower_text:
                _UNAVAILABLE_MODELS.add(model)
                continue
            else:
                # For other HTTP errors, return the message
                return f"❌ HTTPError {status}: {text}"

        except Exception as e:
            logger.exception("❌ General error while querying Groq (model=%s).", model)
            return f"❌ General Error: {e}"

    # If we exhausted all candidates
    logger.error("❌ All model candidates failed. Last error: %s", last_http_error_text)
    return f"❌ All models failed. Last error: {last_http_error_text or 'unknown error'}"
