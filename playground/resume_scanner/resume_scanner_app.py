# resume_scanner_app.py — improved fallbacks & diagnostics (drop-in replacement)

from __future__ import annotations

import os
import re
import logging
import importlib.util
from typing import Optional, Any, Dict, List

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
STRICT_MODEL_MODE = os.getenv("RESUME_SCANNER_STRICT_MODEL", "1").lower() in ("1", "true", "yes", "on")

from dotenv import load_dotenv, find_dotenv
if not os.getenv("K_SERVICE"):
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(dotenv_path=env_path)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Base extractor import (required)
try:
    from .utils.file_handler import extract_text_from_file
except Exception:
    from utils.file_handler import extract_text_from_file  # type: ignore

# Optional ML fitment import
try:
    from .utils.fitment_evaluator import evaluate_fitment, extract_skills  # type: ignore
except Exception:
    try:
        from utils.fitment_evaluator import evaluate_fitment, extract_skills  # type: ignore
    except Exception:
        evaluate_fitment = None  # type: ignore
        extract_skills = None  # type: ignore

# Optional GenAI suggestion import
try:
    from .utils.improvement_suggester import suggest_improvements
except Exception:
    try:
        from utils.improvement_suggester import suggest_improvements  # type: ignore
    except Exception:
        suggest_improvements = None  # type: ignore


def _simple_keyword_set(text: str, min_len: int = 3) -> List[str]:
    import re
    if not text:
        return []
    toks = re.findall(r"[A-Za-z0-9\+\#\.\-]{%d,}" % min_len, text)
    stop = {"with", "and", "the", "for", "that", "this", "from", "your", "you", "are", "a", "an", "in", "on"}
    cleaned = [t.lower().strip(".,") for t in toks if t.lower() not in stop]
    seen = set()
    out = []
    for t in cleaned:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _summarize_for_diagnostics(text: str, max_words: int = 200, max_sentences: int = 6) -> str:
    """
    Build a short, human-readable summary for diagnostics.
    Avoids raw mid-word cuts and skips contact-heavy lines.
    """
    if not text or not text.strip():
        return ""

    compact = re.sub(r"\s+", " ", text).strip()
    if not compact:
        return ""

    # Remove common JD header noise so summaries focus on role requirements.
    compact = re.sub(r"(?i)\bjob description\b[:\-\s]*", "", compact)
    compact = re.sub(
        r"(?i)\b(location|experience|department)\b\s*:\s*.*?(?=\b(location|experience|department|role overview)\b|$)",
        " ",
        compact,
    )
    compact = re.sub(r"(?i)\brole overview\b[:\-\s]*", "", compact)
    compact = re.sub(r"\s+", " ", compact).strip(" ;|.-")

    # Force clear section boundaries so headers don't blend into sentence flow.
    section_headers = (
        "Core Skills",
        "Professional Experience",
        "Key Responsibilities",
        "Key Success Metrics",
        "Why Join Us",
    )
    for h in section_headers:
        compact = re.sub(rf"(?i)\b{re.escape(h)}\b\s*:?", f". {h}: ", compact)
    compact = re.sub(r"\.\s*\.", ".", compact)
    compact = re.sub(r":(?=\S)", ": ", compact)
    compact = re.sub(r"\s+", " ", compact).strip(" ;|.-")

    sentence_candidates = re.split(r"(?<=[\.\!\?])\s+|(?<=:)\s+", compact)
    if len(sentence_candidates) == 1:
        sentence_candidates = re.split(r"\s*[\;\•\u2022]\s*", compact)

    filtered: List[tuple[int, int, str]] = []
    for idx, s in enumerate(sentence_candidates):
        s = s.strip(" -•\t\r\n;|")
        if not s:
            continue
        low = s.lower()
        # Skip section label/list blocks that read poorly in summary form.
        if re.search(r"\b(core skills|key success metrics|why join us)\b", low):
            continue
        if re.search(r"\b(opportunity to|competitive compensation|innovation-focused culture|collaborative .* culture|exposure to leadership)\b", low):
            continue
        if re.search(r"\b(product adoption|feature release velocity|customer satisfaction|cost-efficiency|key success metrics)\b", low):
            continue
        # Skip contact/header noise.
        if re.search(r"@|linkedin\.com|github\.com|\+?\d[\d\s\-\(\)]{7,}", low):
            continue
        if len(s.split()) < 5:
            continue
        # Skip list-like fragments that aren't sentence-quality diagnostics.
        has_action_verb = bool(
            re.search(
                r"\b(led|managed|built|developed|define|defined|launch|launched|improved|delivered|coordinated|seeking|looking|responsible|own|lead|build|develop|deliver|manage)\b",
                low,
            )
        )
        if (low.count("&") >= 2 or low.count(",") >= 4) and not has_action_verb:
            continue

        # Prefer requirement/outcome-rich sentences.
        score = 0
        if re.search(r"\b(seeking|looking for|responsible|own|lead|build|develop|deliver|manage)\b", low):
            score += 2
        if re.search(r"\b(product|platform|data|ai|analytics|strategy|roadmap|stakeholder|execution)\b", low):
            score += 2
        if re.search(r"\b\d+(?:\.\d+)?\s*%\b", low):
            score += 1
        filtered.append((score, idx, s))

    if filtered:
        # Keep strongest lines, then restore original order for readability.
        filtered.sort(key=lambda x: x[0], reverse=True)
        top = filtered[:max_sentences]
        top.sort(key=lambda x: x[1])
        picked = [s for _, _, s in top]
    else:
        picked = [" ".join(compact.split()[:26])]

    # Ensure each picked segment ends with punctuation for readability.
    normalized = []
    for s in picked:
        s = s.strip()
        if not s:
            continue
        if not s.endswith((".", "!", "?", ":")):
            s += "."
        normalized.append(s)

    summary = " ".join(normalized if normalized else picked)
    summary = re.sub(r"\s+", " ", summary).strip(" ;|")
    summary = re.sub(r"^[—\-:\s]+", "", summary)
    words = summary.split()
    if len(words) > max_words:
        summary = " ".join(words[:max_words]).rstrip(" ,;:")
        # Ensure punctuation if we clipped.
        if not summary.endswith((".", "!", "?")):
            summary += "..."
    return summary


_CANONICAL_SKILL_PATTERNS = {
    "python": [r"\bpython\b"],
    "sql": [r"\bsql\b", r"\bpostgres(?:ql)?\b", r"\bmysql\b", r"\bsqlite\b"],
    "flask": [r"\bflask\b"],
    "django": [r"\bdjango\b"],
    "fastapi": [r"\bfastapi\b"],
    "javascript": [r"\bjavascript\b", r"\bjs\b", r"\btypescript\b", r"\bts\b"],
    "react": [r"\breact(?:js)?\b"],
    "node.js": [r"\bnode(?:\.js)?\b", r"\bexpress(?:\.js)?\b"],
    "java": [r"\bjava\b", r"\bspring(?:\s*boot)?\b"],
    "c++": [r"\bc\+\+\b"],
    "c#": [r"\bc#\b", r"\b\.net\b", r"\bdotnet\b"],
    "aws": [r"\baws\b", r"\bamazon web services\b"],
    "gcp": [r"\bgcp\b", r"\bgoogle cloud\b"],
    "azure": [r"\bazure\b"],
    "docker": [r"\bdocker\b"],
    "kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "ci/cd": [r"\bci\/cd\b", r"\bci cd\b", r"\bjenkins\b", r"\bgithub actions\b"],
    "pandas": [r"\bpandas\b"],
    "numpy": [r"\bnumpy\b"],
    "machine learning": [r"\bmachine learning\b", r"\bml\b"],
    "deep learning": [r"\bdeep learning\b", r"\bneural network"],
    "tensorflow": [r"\btensorflow\b"],
    "pytorch": [r"\bpytorch\b", r"\btorch\b"],
    "nlp": [r"\bnlp\b", r"\bnatural language processing\b"],
    "llm": [r"\bllm\b", r"\blarge language model", r"\bopenai\b", r"\bgroq\b"],
    "rest api": [r"\brest(?:ful)?\b", r"\bapi\b"],
    "graphql": [r"\bgraphql\b"],
    "excel": [r"\bexcel\b"],
    "tableau": [r"\btableau\b"],
    "power bi": [r"\bpower\s*bi\b"],
    "spark": [r"\bspark\b", r"\bpyspark\b"],
    "airflow": [r"\bairflow\b"],
    "kafka": [r"\bkafka\b"],
    "redis": [r"\bredis\b"],
    "linux": [r"\blinux\b", r"\bunix\b"],
    "bash": [r"\bbash\b", r"\bshell scripting\b"],
    "terraform": [r"\bterraform\b"],
    "mongodb": [r"\bmongodb\b"],
    "snowflake": [r"\bsnowflake\b"],
    "bigquery": [r"\bbigquery\b"],
    "databricks": [r"\bdatabricks\b"],
    "etl": [r"\betl\b", r"\bdata pipeline\b"],
    "microservices": [r"\bmicroservices?\b"],
}


def _extract_canonical_skills(text: str) -> List[str]:
    if not text:
        return []
    hay = text.lower()
    found = []
    for skill, patterns in _CANONICAL_SKILL_PATTERNS.items():
        for p in patterns:
            if re.search(p, hay):
                found.append(skill)
                break
    return sorted(found)


_NON_SKILL_TERMS = {
    "experience", "location", "bangalore", "india", "product", "product manager",
    "user engagement", "cross-functional", "cross functional", "managed cross-functional team",
    "managed team", "team management", "computer science", "ai-powered products",
    "data-driven platforms", "databridge solutions", "platform", "platforms",
    "experimentation", "dashboard", "dashboards",
}


def _normalize_skill_label(label: Any) -> str:
    if not isinstance(label, str):
        return ""
    s = label.strip().lower()
    s = re.sub(r"^[\-\*\u2022]+\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    s = s.strip(".,;:()[]{}")
    return s


def _map_to_canonical_skill(label: str) -> Optional[str]:
    if not label:
        return None
    if label in _CANONICAL_SKILL_PATTERNS:
        return label
    for skill, patterns in _CANONICAL_SKILL_PATTERNS.items():
        for p in patterns:
            if re.search(p, label):
                return skill
    return None


def _sanitize_common_skills(common_skills: Any, resume_text: str, jd_text: str) -> List[str]:
    """
    Keep only technical skill names.
    Priority:
      1) canonicalized model/evaluator skills
      2) canonical intersection from JD and resume text
    """
    allowed = set(_extract_canonical_skills(resume_text)).intersection(set(_extract_canonical_skills(jd_text)))
    ordered: List[str] = []
    seen = set()

    raw_items = common_skills if isinstance(common_skills, list) else list(common_skills or [])
    for raw in raw_items:
        label = _normalize_skill_label(raw)
        if not label or label in _NON_SKILL_TERMS:
            continue
        if any(term in label for term in _NON_SKILL_TERMS):
            continue
        canonical = _map_to_canonical_skill(label)
        if not canonical:
            continue
        if canonical not in seen:
            ordered.append(canonical)
            seen.add(canonical)

    # Guarantee sensible output even if evaluator returns noisy phrases.
    if not ordered:
        for s in sorted(allowed):
            if s not in seen:
                ordered.append(s)
                seen.add(s)

    return ordered


def _has_metrics(text: str) -> bool:
    return bool(re.search(r"\b\d+(?:\.\d+)?\s*%|\b\d+\+?\s*(?:users|clients|projects|hours|days|months|years|ms|sec|seconds)\b", text.lower()))


def _fallback_analysis(resume_text: str, jd_text: str) -> Dict[str, Any]:
    jd_skills = _extract_canonical_skills(jd_text)
    resume_skills = set(_extract_canonical_skills(resume_text))
    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]

    jd_keys = set(_simple_keyword_set(jd_text))
    res_keys = set(_simple_keyword_set(resume_text))
    keyword_overlap = len(jd_keys.intersection(res_keys)) / max(1, len(jd_keys))

    # ATS-style weighted rubric
    if jd_skills:
        skill_coverage = len(matched) / len(jd_skills)
        score = (skill_coverage * 80.0) + (keyword_overlap * 15.0)
    else:
        score = keyword_overlap * 85.0

    if _has_metrics(resume_text):
        score += 5.0

    score = max(5.0, min(98.0, round(score, 2)))
    return {
        "score": score,
        "matched_skills": matched,
        "missing_skills": missing,
    }


def _rule_based_insights(resume_text: str, jd_text: str, top_n: int = 6) -> str:
    analysis = _fallback_analysis(resume_text, jd_text)
    missing_skills = analysis["missing_skills"][:top_n]

    if not missing_skills:
        has_metrics = _has_metrics(resume_text)
        bullets = [
            "- Strong skill overlap with the job requirements; keep the top matching skills in the first section of your resume.",
            "- Convert strong claims into evidence bullets using `Action + Tech + Outcome` format for each major role/project.",
            "- Tailor 3-5 bullets directly to the JD priorities (same wording for tools, frameworks, and domain terms).",
        ]
        if not has_metrics:
            bullets.append("- Add quantified impact to core bullets (for example: reduced processing time by X%, improved conversion by Y%).")
        else:
            bullets.append("- Keep quantified outcomes consistent across all major bullets to improve recruiter scanability.")
        bullets.append("- Add one short 'Relevant Projects' section that maps each project to the target role responsibilities.")
        return "\n".join(bullets)

    has_metrics = _has_metrics(resume_text)
    has_projects = bool(re.search(r"\b(project|experience|work history|professional experience)\b", resume_text.lower()))

    bullets = []
    for k in missing_skills:
        bullets.append(f"- Add a bullet showing hands-on use of **{k}** with context and outcome (not just listing the keyword).")
    if not has_metrics:
        bullets.append("- Add quantified impact in each experience bullet (e.g., reduced latency by X%, improved accuracy by Y%).")
    else:
        bullets.append("- Strengthen existing impact bullets by adding baseline -> change -> business result.")
    if not has_projects:
        bullets.append("- Add a clear Experience/Projects section with role, stack, and results.")
    else:
        bullets.append("- For each relevant project, add one line that maps directly to a JD requirement.")
    bullets.append("- Add a tailored summary section (3-4 lines) using the exact JD terminology for key skills.")
    bullets.append("- Reorder resume so JD-relevant skills appear in the first half of the page.")
    return "\n".join(bullets)


def _get_filename(obj: Any) -> str:
    try:
        return (getattr(obj, "filename", "") or "").strip()
    except Exception:
        return ""


def _fallback_fitment(resume_text: str, jd_text: str) -> tuple[float, List[str]]:
    """
    Lightweight fitment fallback when ML dependencies are unavailable.
    Returns percentage score and common skill-like tokens.
    """
    analysis = _fallback_analysis(resume_text, jd_text)
    common_skills = analysis["matched_skills"]
    if common_skills:
        return analysis["score"], common_skills

    jd_keys = set(_simple_keyword_set(jd_text))
    res_keys = set(_simple_keyword_set(resume_text))
    return analysis["score"], sorted(list(jd_keys.intersection(res_keys)))[:12]


def _can_use_ml_fitment() -> bool:
    """
    Decide if heavy fitment evaluator should be used.
    Requires spaCy plus either sentence-transformers or GROQ_API_KEY.
    """
    has_spacy = importlib.util.find_spec("spacy") is not None
    has_st = importlib.util.find_spec("sentence_transformers") is not None
    has_groq_key = bool(os.getenv("GROQ_API_KEY", "").strip())
    return has_spacy and (has_st or has_groq_key)


def analyze_resume(
    resume_file: Any,
    jd_file: Optional[Any] = None,
    jd_text_input: Optional[str] = None,
    use_genai: bool = True,
) -> Dict:
    """
    Returns:
      - score: float
      - common_skills: list
      - suggestions: str (always non-empty)
      - diagnostics: small lengths/snippets to inspect extraction (resume_text_len, jd_text_len)
    """
    if not resume_file:
        return {"error": "Missing resume_file."}
    if not (jd_file or jd_text_input):
        return {"error": "Either jd_file or jd_text_input must be provided."}

    # extract texts
    resume_filename = _get_filename(resume_file)
    jd_filename = _get_filename(jd_file) if jd_file else ""

    try:
        resume_text = extract_text_from_file(resume_file)
    except Exception as e:
        logger.exception("Failed to extract resume text: %s", e)
        return {"error": f"Failed to extract resume text: {e}"}

    try:
        jd_text = extract_text_from_file(jd_file) if jd_file else (jd_text_input or "").strip()
    except Exception as e:
        logger.exception("Failed to extract JD text: %s", e)
        return {"error": f"Failed to extract job description text: {e}"}

    # small diagnostics
    resume_len = len(resume_text or "")
    jd_len = len(jd_text or "")
    resume_snip = _summarize_for_diagnostics(resume_text)
    jd_snip = _summarize_for_diagnostics(jd_text)

    # If resume_text is empty, try to help immediately
    if not resume_text:
        resume_suffix = os.path.splitext(resume_filename)[1].lower()
        if resume_suffix == ".doc":
            error_msg = (
                "Unsupported resume format (.doc). Please upload PDF, DOCX, or TXT."
            )
        else:
            error_msg = (
                "Resume text is empty after extraction. The file may be scanned/image-only "
                "or in an unsupported format."
            )
        return {
            "error": error_msg,
            "diagnostics": {"resume_text_len": resume_len, "resume_snippet": resume_snip, "jd_text_len": jd_len, "jd_snippet": jd_snip}
        }
    if not jd_text:
        jd_suffix = os.path.splitext(jd_filename)[1].lower()
        if jd_suffix == ".doc":
            error_msg = "Unsupported JD format (.doc). Please upload PDF, DOCX, TXT, or paste text."
        else:
            error_msg = "Job description text is empty after extraction."
        return {"error": error_msg, "diagnostics": {"resume_text_len": resume_len, "resume_snippet": resume_snip}}

    # compute fitment
    try:
        if evaluate_fitment is None or not _can_use_ml_fitment():
            raise RuntimeError("ML fitment dependencies unavailable")
        score, common_skills = evaluate_fitment(resume_text, jd_text)
    except Exception as e:
        if STRICT_MODEL_MODE:
            return {
                "error": (
                    "Resume scanner model is unavailable. Install playground dependencies "
                    "(`pip install -r requirements.playground.txt`) and ensure `spacy` model "
                    "`en_core_web_sm` is installed."
                ),
                "diagnostics": {"resume_text_len": resume_len, "jd_text_len": jd_len},
            }
        logger.info("Using lightweight fallback scorer: %s", e)
        score, common_skills = _fallback_fitment(resume_text, jd_text)

    # If common_skills is empty, compute a simple overlap fallback
    common_skills = _sanitize_common_skills(common_skills, resume_text, jd_text)

    # Get suggestions, ensure non-empty result string
    suggestions = None
    if use_genai and suggest_improvements is not None:
        try:
            suggestions = suggest_improvements(resume_text, jd_text)
            if not suggestions or not isinstance(suggestions, str) or len(suggestions.strip()) == 0:
                logger.warning("GenAI returned empty suggestions; using rule-based fallback.")
                suggestions = _rule_based_insights(resume_text, jd_text)
        except Exception as e:
            if STRICT_MODEL_MODE:
                return {
                    "error": (
                        "GenAI suggestion model failed. Confirm `GROQ_API_KEY` is set and "
                        "required dependencies are installed."
                    ),
                    "diagnostics": {"resume_text_len": resume_len, "jd_text_len": jd_len},
                }
            logger.exception("suggest_improvements failed: %s", e)
            suggestions = _rule_based_insights(resume_text, jd_text)
    elif use_genai and suggest_improvements is None:
        if STRICT_MODEL_MODE:
            return {
                "error": (
                    "GenAI suggestion model is unavailable. Install playground dependencies "
                    "(`pip install -r requirements.playground.txt`) and set `GROQ_API_KEY`."
                ),
                "diagnostics": {"resume_text_len": resume_len, "jd_text_len": jd_len},
            }
        suggestions = _rule_based_insights(resume_text, jd_text)
    else:
        suggestions = _rule_based_insights(resume_text, jd_text)

    # Defensive: if suggestions somehow still empty, set a tiny helpful string
    if not suggestions or not isinstance(suggestions, str) or len(suggestions.strip()) == 0:
        suggestions = "No suggestions available. Please try again or enable GenAI."

    result = {
        "score": round(float(score or 0.0), 2),
        "common_skills": common_skills if isinstance(common_skills, list) else list(common_skills),
        "suggestions": suggestions,
        "diagnostics": {
            "resume_text_len": resume_len,
            "resume_snippet": resume_snip,
            "jd_text_len": jd_len,
            "jd_snippet": jd_snip,
        },
    }

    return result
