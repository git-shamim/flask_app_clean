import os
import logging
import requests
from typing import Optional, List
from functools import lru_cache

# load .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
    _DOTENV_LOADED = True
except Exception:
    _DOTENV_LOADED = False

# optional Secret Manager
try:
    from google.cloud import secretmanager
    _SECRETMANAGER_AVAILABLE = True
except Exception:
    _SECRETMANAGER_AVAILABLE = False

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s: %(message)s")
logger = logging.getLogger("groq_llm")

# constants / endpoints
SECRET_NAME = "projects/moonlit-mesh-387316/secrets/GROQ_API_KEY/versions/latest"
GROQ_API_BASE = os.getenv("GROQ_API_URL_BASE", "https://api.groq.com")
GROQ_MODELS_ENDPOINT = f"{GROQ_API_BASE}/openai/v1/models"
GROQ_CHAT_ENDPOINT = os.getenv("GROQ_API_URL", f"{GROQ_API_BASE}/openai/v1/chat/completions")
DEFAULT_TIMEOUT = int(os.getenv("GROQ_TIMEOUT_S", "25"))

# preferred models (ordered). Can be overridden via MODEL_PREFERENCE (comma-separated).
PREFERRED_MODELS = [m.strip() for m in os.getenv(
    "MODEL_PREFERENCE",
    "llama-3.30-70b-versatile,llama-3.1-8b-instant,groq/compound,mixtral-8x7b-32768,gemma-7b-it"
).split(",") if m.strip()]


# HTTP session for connection reuse
_SESSION = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json"})


def _mask_key(key: Optional[str]) -> str:
    if not key:
        return "<empty>"
    return (key[:6] + "...") if len(key) > 8 else (key[:2] + "...")


def get_groq_api_key() -> Optional[str]:
    """Env-first, then Secret Manager fallback."""
    env_key = os.getenv("GROQ_API_KEY")
    if env_key:
        logger.info("Using GROQ_API_KEY from environment.")
        logger.debug("GROQ_API_KEY masked=%s", _mask_key(env_key))
        return env_key

    if _SECRETMANAGER_AVAILABLE:
        try:
            logger.info("Fetching GROQ_API_KEY from Secret Manager...")
            client = secretmanager.SecretManagerServiceClient()
            resp = client.access_secret_version(request={"name": SECRET_NAME})
            key = resp.payload.data.decode("utf-8")
            if key:
                logger.info("Retrieved GROQ_API_KEY from Secret Manager.")
                logger.debug("GROQ_API_KEY masked=%s", _mask_key(key))
                return key
            logger.warning("Secret Manager returned empty key.")
        except Exception as e:
            logger.warning("Secret Manager access failed: %s", e)

    logger.error("GROQ_API_KEY not found (env or Secret Manager).")
    return None


@lru_cache(maxsize=1)
def list_remote_models(api_key: str) -> List[str]:
    """Cached best-effort listing of remote models (returns empty list on failure)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        resp = _SESSION.get(GROQ_MODELS_ENDPOINT, headers=headers, timeout=10)
        if resp.status_code != 200:
            logger.debug("Models endpoint HTTP %d: %s", resp.status_code, resp.text[:300])
            return []
        data = resp.json()
        # permissive parsing: accept {"data":[{id:...}, ...]} or list([...]) or dicts
        if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
            return [item.get("id") if isinstance(item, dict) else str(item) for item in data["data"]]
        if isinstance(data, list):
            return [item.get("id") if isinstance(item, dict) else str(item) for item in data]
        return []
    except requests.RequestException as e:
        logger.debug("Failed to fetch remote models: %s", e)
        return []


def _extract_error_message(resp: requests.Response) -> str:
    """Extract a readable error message from Groq response body."""
    try:
        j = resp.json()
        if isinstance(j, dict) and "error" in j:
            err = j["error"]
            if isinstance(err, dict):
                return err.get("message") or str(err)
            return str(err)
        return resp.text or ""
    except Exception:
        return resp.text or ""


def _extract_response_text(j: dict) -> str:
    """Robustly extract assistant text from a typical Groq response body."""
    if not isinstance(j, dict):
        return str(j)
    # common OpenAI/Groq shapes
    choices = j.get("choices")
    if choices and isinstance(choices, list) and len(choices) > 0:
        first = choices[0]
        # try nested message.content, then text
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and "content" in msg:
                return msg["content"]
            if "text" in first:
                return first["text"]
    return j.get("generated_text") or j.get("text") or str(j)


def choose_model(api_key: str, context: str, model_hint: str = "auto") -> str:
    """Return chosen model id given hint or auto heuristic."""
    if model_hint != "auto":
        return model_hint

    remote = list_remote_models(api_key)
    if remote:
        for m in PREFERRED_MODELS:
            if m in remote:
                logger.info("Auto-selected remote-available model: %s", m)
                return m
        logger.info("No preferred models found remotely; falling back to preferred first: %s", PREFERRED_MODELS[0])
        return PREFERRED_MODELS[0]

    # remote unavailable -> heuristic by context size mapping into preference indices
    token_est = len(context.split())
    if token_est <= 3000:
        return PREFERRED_MODELS[min(1, len(PREFERRED_MODELS)-1)]
    if token_est <= 10000:
        return PREFERRED_MODELS[min(3, len(PREFERRED_MODELS)-1)]
    return PREFERRED_MODELS[0]


def ask_groq_llm(question: str, context: str, model: str = "auto") -> str:
    """
    Call Groq chat API with model selection and fallback on decommissioned models.
    Raises RuntimeError on unrecoverable failures.
    """
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY missing. Set env or enable Secret Manager.")

    chosen = choose_model(api_key, context, model)
    try_models = [chosen] + [m for m in PREFERRED_MODELS if m != chosen]
    headers = {"Authorization": f"Bearer {api_key}"}

    base_payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that answers questions based on the given document."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
        ]
    }

    last_exc = None
    for candidate in try_models:
        payload = dict(base_payload)
        payload["model"] = candidate
        logger.info("Trying model: %s", candidate)
        try:
            resp = _SESSION.post(GROQ_CHAT_ENDPOINT, headers=headers, json=payload, timeout=DEFAULT_TIMEOUT)
        except requests.RequestException as e:
            logger.warning("Network error for model %s: %s", candidate, e)
            last_exc = e
            continue

        logger.debug("Response HTTP %d for model %s", resp.status_code, candidate)
        if resp.status_code == 200:
            try:
                j = resp.json()
                text = _extract_response_text(j)
                logger.info("Success from model %s (preview): %s", candidate, text[:200])
                return text
            except ValueError:
                last_exc = RuntimeError("Invalid JSON from Groq")
                logger.warning("Invalid JSON body for model %s: %s", candidate, resp.text[:300])
                continue

        # non-200: parse error and decide if retryable (decommissioned) or fatal
        err_msg = _extract_error_message(resp)
        logger.warning("Groq error for model %s: %s", candidate, err_msg[:400])

        if "decommission" in err_msg.lower() or "model_decommissioned" in err_msg.lower():
            logger.info("Model %s decommissioned — trying next candidate.", candidate)
            last_exc = RuntimeError(f"Model decommissioned: {candidate} -> {err_msg}")
            continue

        # non-decommission -> likely auth/limit/other; fail fast
        last_exc = RuntimeError(f"Groq API error {resp.status_code}: {err_msg}")
        break

    logger.error("All model attempts failed. Last error: %s", last_exc)
    raise last_exc or RuntimeError("Unknown error calling Groq API.")


# local diagnostic when run directly
if __name__ == "__main__":
    logger.info("Dotenv loaded: %s", _DOTENV_LOADED)
    logger.info("Secret Manager available: %s", _SECRETMANAGER_AVAILABLE)
    if os.getenv("GROQ_API_KEY") or _SECRETMANAGER_AVAILABLE:
        try:
            out = ask_groq_llm("Who wrote 'Pride and Prejudice'?",
                               "A short text: Pride and Prejudice is a novel by an English author.",
                               model="auto")
            logger.info("Sample output (preview): %s", out[:240])
        except Exception as e:
            logger.error("Sample call failed: %s", e)
    else:
        logger.warning("Skipping test: GROQ_API_KEY not available.")
