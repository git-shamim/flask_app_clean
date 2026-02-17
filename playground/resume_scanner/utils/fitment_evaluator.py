"""
fitment_evaluator.py

Improved skill extraction pipeline — match-first + multi-signal scoring + minimal LLM confirmation.

Usage:
    - Set GROQ_API_KEY to use Groq for LLM classification & embeddings (preferred).
    - Otherwise, sentence-transformers will be used for embeddings (local).
    - Tune env vars for thresholds and caps.

Exports:
    - evaluate_fitment(resume_text: str, jd_text: str) -> (score_pct: float, matched_skills: List[str])
    - extract_skills(text: str) -> Set[str]
    - identify_skills_with_scoring(resume_text, jd_text) -> List[str]  (returns accepted skill phrases)
"""

import os
import re
import json
import math
import logging
import difflib
from typing import Tuple, List, Set, Iterable, Optional, Dict
from collections import Counter

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# ---------------- Configuration (env vars) ----------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip() or None
GROQ_API_BASE = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "gpt-4o-mini")
GROQ_EMB_MODEL = os.getenv("GROQ_EMB_MODEL", "nomic-embed-text-v1.5")

_EMB_MODEL_NAME = os.getenv("EMB_MODEL", "all-MiniLM-L6-v2")
_SPACY_MODEL_NAME = os.getenv("SPACY_MODEL", "en_core_web_sm")

# scoring / selection / caching knobs
TOP_N_FOR_LLM = int(os.getenv("TOP_N_FOR_LLM", 8))
FINAL_SCORE_THRESHOLD = float(os.getenv("FINAL_SCORE_THRESHOLD", 0.62))
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", 60))
MAX_CLASSIFY_PHRASES = int(os.getenv("MAX_CLASSIFY_PHRASES", 20))
FUZZY_MATCH_FOR_SELECTION = float(os.getenv("FUZZY_MATCH_FOR_SELECTION", 0.85))

# optional file-backed cache path for LLM classifications (persist across runs)
LLM_CACHE_PATH = os.getenv("LLM_CACHE_PATH", "").strip() or None

# fallback seed list used only when LLM unavailable (not used as main identification)
SKILL_SEEDS = [
    "python", "java", "c++", "c#", "javascript", "node.js", "react", "angular",
    "django", "flask", "sql", "postgresql", "mysql", "mongodb",
    "aws", "gcp", "azure", "docker", "kubernetes",
    "rest api", "graphql", "microservices",
    "machine learning", "deep learning", "nlp", "pytorch", "tensorflow",
    "pandas", "numpy", "spark"
]

# thresholds
SKILL_IDENTIFY_THRESHOLD = float(os.getenv("SKILL_IDENTIFY_THRESHOLD", 0.62))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", 0.72))

# ---------------- Globals & caches ----------------
_sentence_model = None
_spacy_nlp = None
_llm_cache: Dict[str, Dict] = {}  # phrase -> {"is_skill": bool, "reason": str, "raw": obj}

# load persisted cache if path provided
if LLM_CACHE_PATH:
    try:
        if os.path.exists(LLM_CACHE_PATH):
            with open(LLM_CACHE_PATH, "r", encoding="utf-8") as fh:
                _llm_cache.update(json.load(fh))
                logger.info("Loaded LLM cache from %s (%d entries)", LLM_CACHE_PATH, len(_llm_cache))
    except Exception as e:
        logger.warning("Failed to load LLM cache file %s: %s", LLM_CACHE_PATH, e)


# ---------------- Helper imports (lazy) ----------------
def _try_imports():
    imports = {}
    try:
        import numpy as np
        imports["np"] = np
    except Exception:
        imports["np"] = None
    try:
        import requests
        imports["requests"] = requests
    except Exception:
        imports["requests"] = None
    try:
        from sentence_transformers import SentenceTransformer
        imports["SentenceTransformer"] = SentenceTransformer
    except Exception:
        imports["SentenceTransformer"] = None
    return imports


# ---------------- SpaCy & sentence-transformers loaders ----------------
def _load_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            _spacy_nlp = spacy.load(_SPACY_MODEL_NAME)
        except Exception as e:
            logger.exception("Failed to load spaCy model '%s': %s", _SPACY_MODEL_NAME, e)
            raise
    return _spacy_nlp


def _load_sentence_model():
    global _sentence_model
    if _sentence_model is None:
        imports = _try_imports()
        ST = imports.get("SentenceTransformer")
        if ST is None:
            raise RuntimeError("sentence-transformers not installed; set GROQ_API_KEY or install sentence-transformers.")
        try:
            _sentence_model = ST(_EMB_MODEL_NAME)
        except Exception as e:
            logger.exception("Failed to load SentenceTransformer model '%s': %s", _EMB_MODEL_NAME, e)
            raise
    return _sentence_model


# ---------------- Embedding helpers (Groq preferred, fallback local) ----------------
def _embed_with_groq(texts: List[str]):
    imports = _try_imports()
    requests = imports.get("requests")
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    if requests is None:
        raise RuntimeError("requests library not installed; needed to call Groq API")
    endpoint = f"{GROQ_API_BASE}/embeddings"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"input": texts, "model": GROQ_EMB_MODEL}
    resp = requests.post(endpoint, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        embeddings = [item.get("embedding") for item in data["data"]]
        return embeddings
    raise RuntimeError(f"Unexpected embeddings response shape from Groq: {data}")


def _embed_texts(texts: List[str]):
    imports = _try_imports()
    np = imports.get("np")
    # Try Groq first
    if GROQ_API_KEY:
        try:
            embeds = _embed_with_groq(texts)
            if np is not None:
                return np.array(embeds, dtype=float)
            return embeds
        except Exception as e:
            logger.warning("Groq embedding failed, falling back to local embed: %s", e)
    # Fallback to local sentence-transformers
    model = _load_sentence_model()
    arr = model.encode(list(texts), convert_to_numpy=True)
    return arr


def _cosine_similarity_vec(a, b):
    imports = _try_imports()
    np = imports.get("np")
    if np is None:
        la, lb = list(a), list(b)
        dot = sum(x * y for x, y in zip(la, lb))
        norma = sum(x * x for x in la) ** 0.5
        normb = sum(y * y for y in lb) ** 0.5
        if norma == 0 or normb == 0:
            return 0.0
        return dot / (norma * normb)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------- Candidate extraction ----------------
def _clean_phrase(s: str) -> str:
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"[\/\\\|,]+", " ", s)
    s = re.sub(r"[^\w\+\#\.\- ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if re.fullmatch(r"[\d\.\-]+", s):
        return ""
    return s


def _simple_token_list(text: str, min_len: int = 2) -> List[str]:
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9\+\#\.\-]{2,}", text)]
    return [t for t in toks if len(t) >= min_len]


def extract_candidate_phrases(text: str, max_phrase_len: int = 5) -> List[str]:
    """
    Use spaCy to extract named entities, noun_chunks, and noun/proper tokens.
    """
    if not text or not text.strip():
        return []
    nlp = _load_spacy()
    doc = nlp(text)
    candidates = []
    for ent in doc.ents:
        c = _clean_phrase(ent.text)
        if c:
            candidates.append(c)
    for chunk in doc.noun_chunks:
        c = _clean_phrase(chunk.text)
        if c:
            candidates.append(c)
    for token in doc:
        if token.is_stop or not token.is_alpha:
            continue
        if token.pos_ in {"NOUN", "PROPN"}:
            lemma = token.lemma_.lower().strip()
            lemma = _clean_phrase(lemma)
            if lemma:
                candidates.append(lemma)
    # filter lengths and dedupe while preserving order
    seen = set()
    out = []
    for c in candidates:
        words = c.split()
        if len(words) == 0 or len(words) > max_phrase_len:
            continue
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


# ---------------- LLM batching + caching (Groq) ----------------
def _persist_llm_cache():
    if not LLM_CACHE_PATH:
        return
    try:
        with open(LLM_CACHE_PATH, "w", encoding="utf-8") as fh:
            json.dump(_llm_cache, fh, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("Failed to persist LLM cache to %s: %s", LLM_CACHE_PATH, e)


def _ask_groq_batch(phrases: List[str], timeout: int = 30) -> Dict[str, Dict]:
    """
    Send a single batched LLM request to classify phrases.
    Returns mapping phrase -> {"is_skill": bool, "reason": str, "raw": obj}
    Uses in-memory cache to avoid repeat calls.
    """
    results: Dict[str, Dict] = {}
    to_query = []
    for p in phrases:
        if p in _llm_cache:
            results[p] = _llm_cache[p]
        else:
            to_query.append(p)

    if not to_query:
        return results

    imports = _try_imports()
    requests = imports.get("requests")
    if not GROQ_API_KEY or requests is None:
        logger.debug("Groq LLM not available or requests missing; skipping LLM classification")
        return results

    endpoint = f"{GROQ_API_BASE}/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    system_msg = (
        "You are a concise JSON classifier. Given a list of short phrases, "
        "return ONLY a JSON array of objects. Each object must have: "
        "phrase (original), is_skill (true/false), reason (1-2 sentence explanation). "
        "Definition: A 'skill' is a technology, programming language, tool, library, framework, platform, "
        "methodology or domain-specific technique someone would list on a resume."
    )
    user_msg = "Classify the following phrases as skills or not. Return a JSON array of objects.\n\nPhrases:\n" + "\n".join(f"- {p}" for p in to_query)

    payload = {
        "model": GROQ_CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        "max_tokens": 800,
        "temperature": 0.0,
        "n": 1
    }

    try:
        resp = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        # extract assistant content robustly
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            msg = first.get("message") or first.get("text") or first
            content = msg.get("content") if isinstance(msg, dict) else msg
            if content is None:
                content = first.get("text", "")
        else:
            content = json.dumps(data)

        # find JSON array substring
        start = content.find("[")
        end = content.rfind("]")
        parsed_list = []
        if start != -1 and end != -1 and end > start:
            sub = content[start:end+1]
            try:
                parsed_list = json.loads(sub)
            except Exception as e:
                logger.warning("Failed to parse LLM JSON array substring: %s", e)
                parsed_list = []
        else:
            try:
                parsed_list = json.loads(content)
            except Exception as e:
                logger.warning("Failed to parse LLM content as JSON array: %s", e)
                parsed_list = []

        for obj in parsed_list:
            try:
                phrase = str(obj.get("phrase", "")).strip()
                is_skill = bool(obj.get("is_skill", False))
                reason = str(obj.get("reason", "")).strip()
                if phrase:
                    entry = {"is_skill": is_skill, "reason": reason, "raw": obj}
                    results[phrase] = entry
                    _llm_cache[phrase] = entry
            except Exception:
                continue
    except Exception as e:
        logger.exception("Batch LLM classification failed: %s", e)
    finally:
        # persist cache if configured
        _persist_llm_cache()
    return results


# ---------------- Fallback seed-embedding behavior ----------------
def _ensure_seed_embeddings():
    try:
        embeds = _embed_texts(SKILL_SEEDS)
        return (SKILL_SEEDS, embeds)
    except Exception as e:
        logger.exception("Failed to embed SKILL_SEEDS: %s", e)
        return (SKILL_SEEDS, None)


def _max_seed_similarity(candidate: str) -> float:
    seeds, embeds = _ensure_seed_embeddings()
    if embeds is None:
        return 0.0
    try:
        cand_emb = _embed_texts([candidate])
        max_sim = 0.0
        for s_emb in embeds:
            sim = _cosine_similarity_vec(cand_emb[0], s_emb)
            if sim > max_sim:
                max_sim = sim
        return max_sim
    except Exception as e:
        logger.debug("Seed similarity failed for '%s': %s", candidate, e)
        return 0.0


# ---------------- Scoring signals (no hard-coded tech seeds) ----------------
_CONTEXT_CUES = {
    "experience", "proficient", "familiar", "expert", "knowledge", "skill", "skills",
    "technologies", "tools", "stack", "worked", "developed", "implementation", "experience with",
    "hands-on", "exposure", "proficiency"
}


def _in_skills_section(phrase: str, text: str) -> bool:
    if not text or not phrase:
        return False
    lowered = text.lower()
    phrase_l = phrase.lower()
    headings = ["skills", "technical skills", "technical competency", "skills & tools", "tools and technologies", "skillset"]
    for h in headings:
        idx = lowered.find(h)
        if idx == -1:
            continue
        window = lowered[idx: idx + 400]
        if phrase_l in window:
            return True
    pos = lowered.find(phrase_l)
    if pos == -1:
        return False
    start = lowered.rfind("\n", 0, pos)
    end = lowered.find("\n", pos)
    line = lowered[(start + 1 if start != -1 else 0):(end if end != -1 else len(lowered))]
    if ("," in line) or ("•" in line) or (" - " in line) or (";" in line):
        return True
    return False


def _nearby_context_cues(phrase: str, text: str) -> float:
    if not text or not phrase:
        return 0.0
    lowered = text.lower()
    phrase_l = phrase.lower()
    pos = 0
    counts = 0
    occurrences = 0
    while True:
        pos = lowered.find(phrase_l, pos)
        if pos == -1:
            break
        occurrences += 1
        start = max(0, pos - CONTEXT_WINDOW)
        end = min(len(lowered), pos + len(phrase_l) + CONTEXT_WINDOW)
        window = lowered[start:end]
        for cue in _CONTEXT_CUES:
            if cue in window:
                counts += 1
                break
        pos += len(phrase_l)
    if occurrences == 0:
        return 0.0
    return min(1.0, counts / occurrences)


def _format_list_signal(phrase: str, text: str) -> float:
    if not text or not phrase:
        return 0.0
    lowered = text.lower()
    phrase_l = phrase.lower()
    pos = lowered.find(phrase_l)
    if pos == -1:
        return 0.0
    start = lowered.rfind("\n", 0, pos)
    end = lowered.find("\n", pos)
    line = lowered[(start + 1 if start != -1 else 0):(end if end != -1 else len(lowered))]
    score = 0.0
    if "," in line:
        score = 1.0
    elif "•" in line or " - " in line or "\t" in line:
        score = 0.9
    if "/" in line or "(" in line:
        score = max(score, 0.6)
    return score


def _pos_and_pattern_signal(phrase: str, spacy_nlp=None) -> float:
    if not phrase:
        return 0.0
    nlp = spacy_nlp or _load_spacy()
    doc = nlp(phrase)
    if any(ch in phrase for ch in ["+", "#", ".", "/", "-"]) or re.search(r"\bjs\b|\bsql\b|\bapi\b|\bci/cd\b", phrase.lower()):
        return 1.0
    pos_scores = []
    for token in doc:
        if token.is_stop:
            continue
        if token.pos_ in {"PROPN", "NOUN"}:
            pos_scores.append(1.0)
        elif token.pos_ in {"ADJ"}:
            pos_scores.append(0.2)
        else:
            pos_scores.append(0.0)
    if not pos_scores:
        return 0.0
    avg = sum(pos_scores) / len(pos_scores)
    words = phrase.split()
    if len(words) > 5:
        avg *= 0.5
    return float(avg)


def _occurrence_signal(phrase: str, text: str, other_text: Optional[str] = None) -> float:
    if not phrase:
        return 0.0
    base = text.lower().count(phrase.lower())
    if other_text:
        base += other_text.lower().count(phrase.lower())
    score = min(1.0, math.log1p(base) / 3.0)
    return float(score)


def _score_candidate(phrase: str, resume_text: str, jd_text: str, spacy_nlp=None) -> (float, Dict[str, float]):
    s_section = 1.0 if _in_skills_section(phrase, resume_text) or _in_skills_section(phrase, jd_text) else 0.0
    s_format = max(_format_list_signal(phrase, resume_text), _format_list_signal(phrase, jd_text))
    s_pos = _pos_and_pattern_signal(phrase, spacy_nlp)
    s_context = max(_nearby_context_cues(phrase, resume_text), _nearby_context_cues(phrase, jd_text))
    s_occ = _occurrence_signal(phrase, resume_text, jd_text)
    weights = {"section": 0.32, "format": 0.28, "pos": 0.18, "context": 0.14, "occurrence": 0.08}
    score = (
        s_section * weights["section"]
        + s_format * weights["format"]
        + s_pos * weights["pos"]
        + s_context * weights["context"]
        + s_occ * weights["occurrence"]
    )
    score = min(1.0, score)
    breakdown = {"section": s_section, "format": s_format, "pos": s_pos, "context": s_context, "occurrence": s_occ}
    return float(score), breakdown


# ---------------- High-level identify function (scoring + limited LLM) ----------------
def identify_skills_with_scoring(resume_text: str, jd_text: str,
                                 top_n_for_llm: int = TOP_N_FOR_LLM,
                                 final_threshold: float = FINAL_SCORE_THRESHOLD) -> List[str]:
    jd_cands = extract_candidate_phrases(jd_text)
    res_cands = extract_candidate_phrases(resume_text)
    # union dedupe
    all_cands = list(dict.fromkeys(jd_cands + res_cands))
    scored = []
    for c in all_cands:
        sc, breakdown = _score_candidate(c, resume_text, jd_text)
        scored.append((c, sc, breakdown))
    scored.sort(key=lambda x: -x[1])
    # choose top candidates for LLM confirmation (only those with modest score)
    to_confirm = [c for c, s, b in scored if s >= 0.15][:top_n_for_llm]
    confirmed = set()
    if to_confirm and GROQ_API_KEY:
        try:
            classified = _ask_groq_batch(to_confirm)
            for p in to_confirm:
                entry = classified.get(p)
                if entry and entry.get("is_skill"):
                    confirmed.add(p)
        except Exception as e:
            logger.warning("LLM batch confirm failed: %s", e)
    # final selection
    final = []
    for c, s, breakdown in scored:
        if c in confirmed:
            final.append(c)
        elif s >= final_threshold:
            final.append(c)
    return final


# ---------------- fuzzy matching & evaluate ----------------
def _fuzzy_match_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _match_skills(jd_skills: Iterable[str], resume_skills: Iterable[str], threshold: float = MATCH_THRESHOLD, max_results: int = 12) -> List[str]:
    matches = []
    used_resume = set()
    jd_skills_sorted = sorted(jd_skills, key=lambda x: -len(x))
    for jd in jd_skills_sorted:
        best = None
        best_score = 0.0
        for rs in resume_skills:
            if rs in used_resume:
                continue
            score = _fuzzy_match_score(jd, rs)
            if score > best_score:
                best = rs
                best_score = score
        if best and best_score >= threshold:
            matches.append(best)
            used_resume.add(best)
        if len(matches) >= max_results:
            break
    return sorted(matches)


def evaluate_fitment(resume_text: str, jd_text: str) -> Tuple[float, List[str]]:
    resume_text = (resume_text or "").strip()
    jd_text = (jd_text or "").strip()
    resume_tokens = _simple_token_list(resume_text)
    jd_tokens = _simple_token_list(jd_text)
    total_tokens = len(resume_tokens) + len(jd_tokens)
    MIN_TOKENS = 6
    if total_tokens < MIN_TOKENS:
        set_r = set(resume_tokens)
        set_j = set(jd_tokens)
        if not set_r and not set_j:
            return 0.0, []
        inter = set_r.intersection(set_j)
        union = set_r.union(set_j) or {""}
        jaccard = len(inter) / len(union)
        return float(round(jaccard * 100.0, 3)), sorted(inter)

    # overall semantic similarity
    try:
        emb_pair = _embed_texts([resume_text, jd_text])
        sim_val = _cosine_similarity_vec(emb_pair[0], emb_pair[1])
    except Exception as e:
        logger.exception("Embedding similarity failed: %s", e)
        sim_val = 0.0
    sim_val = max(min(sim_val, 1.0), -1.0)
    score_pct = round((sim_val + 1.0) / 2.0 * 100.0, 3)

    # identify skills using scoring + limited LLM
    try:
        jd_and_resume_skills = identify_skills_with_scoring(resume_text, jd_text)
        if not jd_and_resume_skills:
            jd_skills = extract_candidate_phrases(jd_text)[:30]
            resume_skills = extract_candidate_phrases(resume_text)[:80]
        else:
            jd_skills = extract_candidate_phrases(jd_text)[:60]
            resume_skills = extract_candidate_phrases(resume_text)[:120]
        matched = _match_skills(jd_skills, resume_skills)
    except Exception as e:
        logger.exception("Skill identification/matching failed: %s", e)
        matched = []

    return float(score_pct), matched


# ---------------- Backwards-compatible single-text extractor ----------------
def extract_skills(text: str) -> Set[str]:
    try:
        candidates = extract_candidate_phrases(text)[:MAX_CLASSIFY_PHRASES]
        if GROQ_API_KEY and candidates:
            classified = _ask_groq_batch(candidates)
            skills = {p for p, v in classified.items() if v.get("is_skill")}
            if skills:
                return set(skills)
        # fallback seed-based heuristic
        accepted = set()
        for c in candidates:
            if _max_seed_similarity(c) >= SKILL_IDENTIFY_THRESHOLD:
                accepted.add(c)
        return accepted
    except Exception:
        try:
            return set(extract_candidate_phrases(text))
        except Exception:
            return set()


# ---------------- CLI / quick test ----------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample_resume = (
        "Experienced backend engineer. Built REST APIs and microservices. "
        "Tech: Python, Django, Flask, PostgreSQL, MongoDB, AWS (EC2, S3), Docker, Kubernetes. "
        "Worked on ETL and data pipelines."
    )
    sample_jd = (
        "We are hiring a backend engineer. Required: Python, Flask, REST APIs, Postgres, AWS, Docker. "
        "Nice-to-have: Kubernetes, experience with data pipelines and ETL."
    )

    sim_score, matched = evaluate_fitment(sample_resume, sample_jd)
    print("Similarity score (0-100):", sim_score)
    print("Matched skills:", matched)

    # show identified skills via scoring
    identified = identify_skills_with_scoring(sample_resume, sample_jd)
    print("Identified skills (scoring + LLM/fallback):", identified)

    # show single-text extraction
    print("Extracted skills (resume):", sorted(extract_skills(sample_resume)))
