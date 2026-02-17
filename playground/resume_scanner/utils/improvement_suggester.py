import os
import logging
from typing import Optional

from dotenv import load_dotenv, find_dotenv

# third-party libs (assumed installed)
from google.cloud import secretmanager
from groq import Groq

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Load local .env only when not on Cloud Run (Cloud Run sets K_SERVICE)
if not os.getenv("K_SERVICE"):
    # find_dotenv will search upwards from cwd to locate the .env file
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(dotenv_path=env_path)
        logger.debug(".env loaded from %s", env_path)
    else:
        logger.debug("No .env file found by find_dotenv()")

# Cached API key to avoid repeated Secret Manager calls per process
_cached_api_key: Optional[str] = None


def _get_secret_from_secretmanager(secret_id: str, project: Optional[str]) -> str:
    """
    Retrieve secret payload from GCP Secret Manager.
    secret_id: name of the secret (e.g., "GROQ_API_KEY")
    project: GCP project id (required)
    """
    if not project:
        raise RuntimeError("GCP project ID not provided (GCP_PROJECT env var missing)")

    client = secretmanager.SecretManagerServiceClient()
    name = f"projects/{project}/secrets/{secret_id}/versions/latest"
    try:
        response = client.access_secret_version(name=name)
        payload = response.payload.data.decode("utf-8")
        logger.debug("SecretManager: successfully read secret %s from project %s", secret_id, project)
        return payload
    except Exception as e:
        logger.exception("Secret Manager access failed for %s: %s", name, e)
        raise RuntimeError(f"Secret Manager access failed for {name}: {e}") from e


def get_api_key() -> str:
    """
    Resolve the GROQ API key from:
      1. environment variable GROQ_API_KEY
      2. (Cloud) Secret Manager secret named 'GROQ_API_KEY' in project GCP_PROJECT

    Caches the resolved key for the lifetime of the process.
    """
    global _cached_api_key
    if _cached_api_key:
        return _cached_api_key

    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        _cached_api_key = api_key.strip()
        logger.debug("Using GROQ_API_KEY from environment")
        return _cached_api_key

    # If running in Cloud Run (or other GCP environment), try Secret Manager
    project = os.getenv("GCP_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    try:
        _cached_api_key = _get_secret_from_secretmanager("GROQ_API_KEY", project)
        return _cached_api_key
    except Exception:
        # Re-raise with a friendly message
        raise RuntimeError(
            "Could not load GROQ_API_KEY from environment or Secret Manager. "
            "Set GROQ_API_KEY in the environment for local dev or configure Secret Manager in GCP."
        )


def _build_prompt(resume_text: str, jd_text: str) -> str:
    """
    Build and sanitize the prompt. Limit the combined length to avoid sending huge payloads.
    """
    # Basic sanitization
    resume_text = (resume_text or "").strip()
    jd_text = (jd_text or "").strip()

    # If extremely long, truncate reasonably (e.g., keep first 16k chars total)
    MAX_TOTAL = 16_000
    combined = f"Resume:\n{resume_text}\n\nJob Description:\n{jd_text}\n\n"
    if len(combined) > MAX_TOTAL:
        logger.debug("Prompt too long (%d chars). Truncating to %d chars", len(combined), MAX_TOTAL)
        combined = combined[:MAX_TOTAL] + "\n\n[TRUNCATED]\n\n"

    prompt = (
        combined
        + "You are an expert resume consultant.\n"
        + "Provide 4–6 clear, actionable bullet points (one per line) on what the candidate should add or "
        + "improve in the resume to better align with the job description. Keep each bullet concise (<= 30 words)."
    )
    return prompt


def suggest_improvements(resume_text: str, jd_text: str) -> str:
    """
    Return a string containing 4-6 bullet points suggested by the LLM.
    Raises RuntimeError on unrecoverable failures.
    Returns a short fallback message on non-fatal errors.
    """
    prompt = _build_prompt(resume_text, jd_text)
    model_name = os.getenv("GROQ_MODEL", "llama3-70b-8192").strip()

    try:
        api_key = get_api_key()
    except Exception as e:
        logger.exception("API key resolution failed: %s", e)
        raise RuntimeError(f"Could not resolve GROQ API key: {e}") from e

    try:
        client = Groq(api_key=api_key)
    except Exception as e:
        logger.exception("Failed to create Groq client: %s", e)
        raise RuntimeError(f"Failed to create Groq client: {e}") from e

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are an expert resume consultant."},
                {"role": "user", "content": prompt}
            ],
            model=model_name,
            # You can add timeout or other params here if the SDK supports them
        )
    except Exception as e:
        logger.exception("Groq API call failed: %s", e)
        # Non-fatal fallback message saved to logs + returned
        return "⚠️ Could not generate improvement suggestions at this time. Please try again later."

    # Safely extract text from response structure
    try:
        # SDKs differ in shape — be defensive
        if hasattr(chat_completion, "choices") and chat_completion.choices:
            first = chat_completion.choices[0]
            # support both v1-style `message.content` and direct `text` fields
            if getattr(first, "message", None) and getattr(first.message, "content", None):
                return first.message.content
            elif getattr(first, "message", None) and isinstance(first.message, dict) and first.message.get("content"):
                return first.message["content"]
            elif hasattr(first, "text") and first.text:
                return first.text
            elif isinstance(first, dict) and first.get("text"):
                return first["text"]

        # If we reach here, unexpected shape — log and fallback
        logger.debug("Unexpected Groq response shape: %s", repr(chat_completion))
        return "⚠️ Received unexpected response from language model. Please try again."
    except Exception as e:
        logger.exception("Failed to parse Groq response: %s", e)
        return "⚠️ Could not parse language model response. Please try again."
