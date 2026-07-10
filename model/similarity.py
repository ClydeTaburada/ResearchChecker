# -*- coding: utf-8 -*-
"""
NLP Similarity Module
Uses BGE (BAAI/bge-small-en-v1.5) and cosine similarity to compare research entries.
"""

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import hashlib
import datetime

# Load model once at module level for performance
_model = None

_CURRENT_YEAR: int = datetime.date.today().year
_EMBEDDING_CACHE_MAX = 50_000          # LRU-style eviction threshold
_embedding_cache: dict[str, np.ndarray] = {}

# STI West Negros University Research Agenda keywords per college abbreviation
AGENDA_KEYWORDS: dict[str, list[str]] = {
    "CICT": [
        "artificial intelligence", "machine learning", "deep learning",
        "iot", "internet of things", "information systems", "ebusiness",
        "networking", "cybersecurity", "software", "web", "mobile",
        "database", "data science", "nlp", "natural language processing",
        "computer vision", "blockchain", "cloud", "automation",
    ],
    "CBMA": [
        "business", "entrepreneurship", "governance", "economics",
        "accounting", "finance", "management", "marketing",
        "supply chain", "human resource", "payroll", "cooperative",
        "microfinance", "retail", "investment",
    ],
    "CCJE": [
        "crime", "law enforcement", "justice", "criminology",
        "community engagement", "police", "forensic", "criminal",
        "security", "investigation", "penology",
    ],
    "CED": [
        "education", "teaching", "learning", "pedagogy", "curriculum",
        "students", "school", "classroom", "e-learning", "lms",
        "assessment", "reading", "literacy", "instruction",
    ],
    "CoE": [
        "engineering", "infrastructure", "energy", "civil",
        "electrical", "electronics", "structural", "construction",
        "renewable", "sensor", "embedded", "automation", "robotics",
    ],
    "CHTM": [
        "hospitality", "tourism", "food", "events", "hotel",
        "travel", "service", "reservation", "culinary", "resort",
        "guest", "accommodation",
    ],
    "CAS": [
        "language", "culture", "psychology", "social",
        "communication", "biology", "literature", "philosophy",
        "sociology", "environmental", "arts",
    ],
}

_REJECTION_RISK_WARNING_PCT = 65.0
_REJECTION_RISK_DANGER_PCT = 80.0
_TITLE_RECOMMENDATION_NOTICE = (
    "No safe title recommendations are available for this title right now. "
    "Revise the core topic, scope, or methodology and run the check again."
)
_NON_SWAPPABLE_TITLE_TERMS = {
    "bsit", "bscs", "bsis", "bsba", "bshm", "bscrim", "bsn", "beed", "bsed",
    "bsce", "bsee", "bsme", "ict", "it", "cs", "is", "hm", "stem", "abm", "humss",
    "cict", "cbma", "ccje", "ced", "coe", "chtm", "cas",
}


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # lazy import
        _model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return _model


def _get_cached_embedding(text: str) -> np.ndarray:
    """Return a cached BGE embedding, computing it only on first call."""
    key = hashlib.md5((text or "").encode("utf-8")).hexdigest()
    if key not in _embedding_cache:
        # Evict oldest 20% when cache exceeds threshold (prevents unbounded growth)
        if len(_embedding_cache) >= _EMBEDDING_CACHE_MAX:
            evict_count = _EMBEDDING_CACHE_MAX // 5
            for old_key in list(_embedding_cache)[:evict_count]:
                del _embedding_cache[old_key]
        _embedding_cache[key] = get_model().encode([text or ""], convert_to_numpy=True)[0]
    return _embedding_cache[key]


def build_text(title: str, objectives: str, scope: str) -> str:
    """Combine title, objectives, and scope into a single text string."""
    parts = [p.strip() for p in [title, objectives, scope] if p and p.strip()]
    return " | ".join(parts)


def compute_similarity(query_text: str, corpus_texts: list[str]) -> list[float]:
    """
    Compute cosine similarity between query_text and each text in corpus_texts.
    Returns a list of similarity scores (0.0 – 1.0).
    Uses batch encoding + vectorised matrix ops for scalability.
    """
    if not corpus_texts:
        return []
    all_texts = [query_text] + corpus_texts
    all_embs = _batch_get_embeddings(all_texts)
    q_emb = all_embs[0:1]
    c_embs = all_embs[1:]
    return cosine_similarity(q_emb, c_embs)[0].tolist()


def compute_weighted_similarity(
    q_title: str,
    q_obj: str,
    q_scope: str,
    entries: list[dict],
) -> list[float]:
    """
    Field-weighted cosine similarity: title 50%, objectives 30%, scope 20%.
    Returns a list of blended similarity scores (0.0 – 1.0).
    Uses batch encoding + vectorised matrix ops for O(1) scaling.
    """
    TITLE_W, OBJ_W, SCOPE_W = 0.50, 0.30, 0.20
    if not entries:
        return []
    # Batch-encode all entry fields at once (3 lists)
    e_titles = [e.get("title") or "" for e in entries]
    e_objs   = [e.get("objectives") or e.get("title") or "" for e in entries]
    e_scopes = [e.get("scope") or e.get("title") or "" for e in entries]
    et_embs = _batch_get_embeddings(e_titles)
    eo_embs = _batch_get_embeddings(e_objs)
    es_embs = _batch_get_embeddings(e_scopes)
    # Single embedding for each query field
    q_t = _get_cached_embedding(q_title or "").reshape(1, -1)
    q_o = _get_cached_embedding(q_obj or q_title or "").reshape(1, -1)
    q_s = _get_cached_embedding(q_scope or q_title or "").reshape(1, -1)
    # Vectorised cosine similarity — one matrix op per field
    t_scores = cosine_similarity(q_t, et_embs)[0]
    o_scores = cosine_similarity(q_o, eo_embs)[0]
    s_scores = cosine_similarity(q_s, es_embs)[0]
    blended = TITLE_W * t_scores + OBJ_W * o_scores + SCOPE_W * s_scores
    return blended.tolist()


def _compute_field_scores(
    q_title: str,
    q_obj: str,
    q_scope: str,
    entries: list[dict],
) -> list[dict]:
    """
    Like compute_weighted_similarity but returns per-field breakdown.
    Each item: {score, title_sim, obj_sim, scope_sim} (all 0.0–1.0).
    Titles are filler-stripped before encoding so generic words
    ("system", "monitoring", etc.) don't inflate cross-topic scores.
    Uses batch encoding + vectorised matrix ops — scales to 10,000+ entries.
    """
    TITLE_W, OBJ_W, SCOPE_W = 0.50, 0.30, 0.20
    if not entries:
        return []
    # Batch-encode all entry fields (filler-stripped titles)
    e_titles = [_strip_title_filler(e.get("title") or "") for e in entries]
    e_objs   = [e.get("objectives") or e.get("title") or "" for e in entries]
    e_scopes = [e.get("scope") or e.get("title") or "" for e in entries]
    et_embs = _batch_get_embeddings(e_titles)
    eo_embs = _batch_get_embeddings(e_objs)
    es_embs = _batch_get_embeddings(e_scopes)
    # Single embedding for each query field
    q_t = _get_cached_embedding(_strip_title_filler(q_title or "")).reshape(1, -1)
    q_o = _get_cached_embedding(q_obj or q_title or "").reshape(1, -1)
    q_s = _get_cached_embedding(q_scope or q_title or "").reshape(1, -1)
    # Vectorised cosine similarity — one matrix op per field
    t_sims = cosine_similarity(q_t, et_embs)[0]
    o_sims = cosine_similarity(q_o, eo_embs)[0]
    s_sims = cosine_similarity(q_s, es_embs)[0]
    blended = TITLE_W * t_sims + OBJ_W * o_sims + SCOPE_W * s_sims
    return [
        {"score": float(blended[i]), "title_sim": float(t_sims[i]),
         "obj_sim": float(o_sims[i]), "scope_sim": float(s_sims[i])}
        for i in range(len(entries))
    ]


def _detect_dept_abbr(dept_name: str) -> str:
    """Extract abbreviation from 'CICT – College of ...' style names."""
    for sep in (" – ", " - "):
        if sep in dept_name:
            return dept_name.split(sep)[0].strip().upper()
    return dept_name.strip().upper()


def agenda_boost_score(score: float, query_text: str, dept_name: str) -> tuple[float, list[str]]:
    """
    Apply a score boost (+1% per matched keyword, capped at +5%) when the
    query aligns with the department's Research Agenda.
    Falls back to semantic BGE matching (threshold >= 0.40) for short queries.
    Returns (boosted_score, matched_keywords).
    """
    if not dept_name:
        return score, []
    abbr = _detect_dept_abbr(dept_name)
    keywords = AGENDA_KEYWORDS.get(abbr, [])
    if not keywords:
        return score, []
    query_lower = query_text.lower()
    matched = [kw for kw in keywords if kw in query_lower]
    # Semantic fallback: catch keywords not literally present in query
    if not matched:
        try:
            q_emb = _get_cached_embedding(query_text)
            for kw in keywords:
                kw_emb = _get_cached_embedding(kw)
                sim = float(cosine_similarity([q_emb], [kw_emb])[0][0])
                if sim >= 0.65:
                    matched.append(kw)
        except Exception:
            pass
    if not matched:
        return score, []
    boost = min(len(matched) * 0.01, 0.05)
    return min(score + boost, 1.0), matched


def _score_interpretation(pct: float) -> str:
    """Return a plain-text confidence explanation for a similarity percentage."""
    if pct >= 90:
        return "Nearly identical — likely a duplicate study."
    if pct >= 80:
        return "Very strong overlap — major revision required."
    if pct >= 75:
        return "Significant similarity — revision recommended."
    if pct >= 55:
        return "Moderate overlap — consider further differentiation."
    if pct >= 35:
        return "Some thematic overlap — generally acceptable."
    return "Minimal overlap — proposal appears novel."


def _classify_rejection_risk(risk_pct: float) -> dict:
    """Classify title-level rejection risk against previously rejected work."""
    if risk_pct >= _REJECTION_RISK_DANGER_PCT:
        return {
            "label": "High Risk",
            "color": "danger",
            "message": (
                f"Very similar to a previously rejected title ({risk_pct}% match). "
                "Panelists are likely to reject this again — significant revision recommended."
            ),
        }
    if risk_pct >= _REJECTION_RISK_WARNING_PCT:
        return {
            "label": "Moderate Risk",
            "color": "warning",
            "message": (
                f"Some resemblance to a rejected proposal ({risk_pct}% match). "
                "Consider revising your title to better differentiate your study."
            ),
        }
    return {
        "label": "Low Risk",
        "color": "success",
        "message": (
            "Your title does not resemble any previously rejected proposal. "
            "You're clear of prior panel rejections."
        ),
    }


def _is_locked_title_term(word: str) -> bool:
    """Return True for title tokens that should never be semantically swapped."""
    clean = (word or "").strip(".,;:!?()'\"[]{}")
    if not clean:
        return True

    lower = clean.lower()
    if lower in _NON_SWAPPABLE_TITLE_TERMS:
        return True
    if any(ch.isdigit() for ch in clean):
        return True

    alpha = "".join(ch for ch in clean if ch.isalpha())
    if not alpha:
        return True
    if clean.isupper() and len(alpha) <= 8:
        return True
    if sum(1 for ch in clean if ch.isupper()) >= 2 and len(clean) <= 10:
        return True

    return False


def _apply_recency_decay(score: float, entry_year: int) -> float:
    """
    Reduce similarity weight for older studies.
    Studies within a 5-year grace window are unaffected.
    Beyond that: -2% per year, capped at -20%.
    """
    age = max(0, _CURRENT_YEAR - entry_year - 5)
    return score * max(0.80, 1.0 - age * 0.02)


def classify_verdict(score: float) -> dict:
    """
    Classify a single similarity score into a verdict.
    Returns dict with label, color, icon, interpretation.
    """
    pct = round(score * 100, 2)
    if pct >= 90:
        return {"score": pct, "label": "Duplicate", "icon": "❌", "color": "danger",
                "interpretation": _score_interpretation(pct)}
    elif pct >= 75:
        return {"score": pct, "label": "Highly Similar", "icon": "⚠️", "color": "warning",
                "interpretation": _score_interpretation(pct)}
    else:
        return {"score": pct, "label": "Acceptable", "icon": "✅", "color": "success",
                "interpretation": _score_interpretation(pct)}


def overall_verdict(scores: list[float]) -> dict:
    """
    Compute overall verdict from a list of similarity scores.
    Returns dict with message, color, icon.
    """
    if not scores:
        return {
            "message": "✅ UNIQUE – No existing records found",
            "color": "success",
            "icon": "✅",
        }
    max_score = max(scores) * 100
    if max_score >= 90:
        return {
            "message": "❌ HIGH SIMILARITY – Likely Duplicate",
            "color": "danger",
            "icon": "❌",
        }
    elif max_score >= 75:
        return {
            "message": "⚠️ MODERATE SIMILARITY – Needs Revision",
            "color": "warning",
            "icon": "⚠️",
        }
    else:
        return {
            "message": "✅ UNIQUE – Acceptable",
            "color": "success",
            "icon": "✅",
        }


def suggest_improvements(proposed_title: str, existing_titles: list[str]) -> list[str]:
    """
    Detect keywords in proposed_title that are absent from existing_titles.
    Returns a list of unique new keywords as improvement suggestions.
    """
    stop_words = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for",
        "to", "with", "using", "based", "system", "study", "research",
        "analysis", "development", "implementation",
    }
    proposed_words = set(proposed_title.lower().split()) - stop_words
    existing_words: set[str] = set()
    for t in existing_titles:
        existing_words.update(t.lower().split())
    existing_words -= stop_words
    new_keywords = proposed_words - existing_words
    suggestions = []
    if new_keywords:
        kw_str = ", ".join(sorted(new_keywords))
        suggestions.append(
            f"Your proposal introduces new keyword(s): {kw_str}. "
            "These concepts appear unique — consider highlighting them to differentiate your work."
        )
    return suggestions


def generate_word_swaps(
    proposed_title: str,
    similar_titles: list[str],
    dept_name: str = "",
) -> list[dict]:
    """
    Suggest specific word/phrase swaps in the proposed title to reduce similarity.
    Returns list of {original, replacement, reason}.
    """
    if not similar_titles:
        return []

    stop = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "using", "based", "its", "this", "are", "is", "be", "as",
        "by", "from", "that", "which", "system", "study", "research",
    }

    # Find words in our title that appear most frequently in similar titles
    similar_text = " ".join(similar_titles).lower()
    similar_words = {}
    for w in similar_text.split():
        w = w.strip(".,;:!?()'\"")
        if w not in stop and len(w) > 3:
            similar_words[w] = similar_words.get(w, 0) + 1

    # Identify overlap words from proposed title that appear in similar titles
    proposed_words = proposed_title.split()
    overlap_phrases = []
    for i, pw in enumerate(proposed_words):
        pw_clean = pw.strip(".,;:!?()'\"").lower()
        if pw_clean in stop or len(pw_clean) <= 3:
            continue
        if pw_clean in similar_words and similar_words[pw_clean] >= 1:
            overlap_phrases.append((i, pw, similar_words[pw_clean]))

    overlap_phrases.sort(key=lambda x: x[2], reverse=True)

    # Synonym/alternative suggestions
    swap_map = {
        "monitoring": ["analytics", "assessment", "evaluation", "tracking intelligence"],
        "tracking": ["analytics", "profiling", "audit trail", "logging"],
        "detection": ["recognition", "classification", "identification", "screening"],
        "management": ["optimization", "orchestration", "governance", "automation"],
        "system": ["framework", "platform", "engine", "solution"],
        "prediction": ["forecasting", "projection", "estimation", "modeling"],
        "classification": ["categorization", "clustering", "segmentation", "profiling"],
        "recognition": ["identification", "verification", "authentication", "detection"],
        "enrollment": ["registration", "onboarding", "admission", "matriculation"],
        "attendance": ["participation", "engagement", "presence", "activity"],
        "scheduling": ["planning", "timetabling", "allocation", "coordination"],
        "inventory": ["asset", "stockroom", "warehouse", "supply chain"],
        "grading": ["assessment", "evaluation", "scoring", "rubric-based"],
        "chatbot": ["virtual assistant", "conversational agent", "dialog system"],
        "mobile": ["cross-platform", "progressive web", "cloud-based", "responsive"],
        "web": ["cloud-based", "progressive", "distributed", "microservice-based"],
        "automated": ["intelligent", "adaptive", "AI-driven", "self-learning"],
        "smart": ["cognitive", "context-aware", "adaptive", "neural"],
        "online": ["cloud-based", "distributed", "web-enabled", "real-time"],
        "face": ["biometric", "visual", "appearance", "multi-modal"],
        "image": ["visual", "pixel-level", "multi-spectral", "deep feature"],
        "sentiment": ["opinion", "affect", "emotion", "stance"],
        "recommendation": ["suggestion", "advisory", "curation", "matchmaking"],
    }

    swaps = []
    seen_originals = set()
    for idx, orig_word, freq in overlap_phrases[:5]:
        orig_lower = orig_word.strip(".,;:!?()'\"").lower()
        if orig_lower in seen_originals:
            continue
        seen_originals.add(orig_lower)

        alternatives = swap_map.get(orig_lower, [])
        if not alternatives:
            # Try partial match
            for key, vals in swap_map.items():
                if key in orig_lower or orig_lower in key:
                    alternatives = vals
                    break

        if alternatives:
            # Pick an alternative not in similar titles
            replacement = None
            for alt in alternatives:
                if alt.lower() not in similar_text:
                    replacement = alt
                    break
            if not replacement:
                replacement = alternatives[0]

            _repl = _smart_title(replacement)
            swaps.append({
                "original": orig_word,
                "replacement": _repl,
                "reason": f"'{orig_word}' appears in {freq} similar title{'s' if freq > 1 else ''} — "
                          f"swap to '{_repl}' to differentiate.",
            })

    return swaps


def generate_title_recommendations(
    proposed_title: str,
    similar_titles: list[str],
    overall_color: str,
    dept_name: str = "",
    proposed_objectives: str = "",
    all_existing_titles: list[str] | None = None,
    rejected_titles: list[str] | None = None,
) -> list[dict]:
    """
    Generate 5 complete ready-to-use title suggestions when similarity is
    Duplicate or Highly Similar, grounded in the department's Research Agenda.
    Returns list[dict] where each dict has {title, reason}.
    Suggestions that already exist or resemble rejected titles are excluded.
    """
    if overall_color not in ("danger", "warning"):
        return []

    existing_normalized = {
        t.strip().lower() for t in (all_existing_titles or similar_titles)
    }

    title_lower = proposed_title.lower()
    obj_lower = (proposed_objectives or "").lower()
    combined_input = title_lower + " " + obj_lower
    combined_similar = " ".join(similar_titles).lower()

    dept_abbr = _detect_dept_abbr(dept_name) if dept_name else ""
    agenda_kws = AGENDA_KEYWORDS.get(dept_abbr, [])

    stop = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "using", "based", "system", "study", "research",
        "analysis", "development", "implementation", "its", "that",
        "this", "are", "is", "be", "as", "by", "from",
    }

    # ── Infer methodology from objectives + title ────────────────────────
    # Uses multi-word / specific keywords to avoid false positives like RPA
    method_map = [
        # More specific domain matches first (avoid false positives from generic words)
        (["enroll", "registr", "admiss"],            "Automated Registration Pipeline",               "Enrollment Management System"),
        (["inventory", " stock ", "warehouse"],      "RFID-Based Inventory Management System",        "Barcode-Enabled Inventory System"),
        (["payroll", " salary ", "compensation"],    "Automated Payroll Processing System",           "Computerized Payroll System"),
        (["chatbot", "virtual assistant"],           "Natural Language Processing (NLP) Chatbot",     "Conversational AI System"),
        # Methodology-specific matches
        (["predict", "forecast", "estimat"],         "Long Short-Term Memory (LSTM) Prediction",      "Predictive Modeling"),
        (["classif", "categoriz"],                   "Support Vector Machine (SVM) Classification",   "Classification Algorithm"),
        (["detect", "recognit", "identif"],          "YOLO Object Detection Model",                   "Pattern Recognition"),
        (["sentiment", "opinion mining", "emotion"], "Transformer-Based Sentiment Analysis",          "Lexicon-Based Sentiment Analysis"),
        (["recomm", "suggest", "personali"],         "Collaborative Filtering Algorithm",             "Rule-Based Recommendation Engine"),
        (["monitor", "real-time", "realtime"],       "Real-Time IoT Sensor Network",                  "Continuous Monitoring Framework"),
        (["robotic process", " rpa "],               "Robotic Process Automation (RPA)",              "Workflow Automation"),
        (["timetabl", "class schedul", "exam schedul"], "Genetic Algorithm Scheduling",               "Constraint-Based Scheduling"),
        (["diagno", "progno", "medical image"],      "Deep Learning Diagnostic Model",                "Expert System Diagnosis"),
        ([" rfid", "asset track", "gps track"],      "RFID-Based Asset Tracking",                     "GPS Tracking System"),
        (["image classif", "visual detect", "camera"], "Convolutional Neural Network (CNN)",          "Computer Vision Analysis"),
        (["mobile app", " android", " ios "],        "Cross-Platform Mobile Application",             "Mobile-Based Information System"),
        (["web app", "online portal", " portal "],   "Progressive Web Application (PWA)",             "Web-Based Information System"),
    ]
    dept_method_defaults = {
        "CICT": "Neural Network",
        "CBMA": "Data-Driven Business Analytics Framework",
        "CCJE": "Crime Pattern Analysis Model",
        "CED":  "Adaptive Learning Management System",
        "CoE":  "Finite Element Analysis (FEA)",
        "CHTM": "SERVQUAL Service Quality Framework",
        "CAS":  "Mixed-Methods Research Design",
    }
    inferred_method = dept_method_defaults.get(dept_abbr, "Predictive Analytics Model")
    for keywords, cict_method, general_method in method_map:
        if any(kw in combined_input for kw in keywords):
            inferred_method = cict_method if dept_abbr == "CICT" else general_method
            break

    # ── Guard: if method echoes the title's own domain words, substitute a novel tech ─
    # e.g. "Automated Student Information System" for an enrollment title is circular.
    _novel_tech = {
        "CICT": "Deep Learning",
        "CBMA": "Machine Learning Analytics",
        "CCJE": "Big Data Analytics",
        "CED":  "AI-Driven Adaptive Learning",
        "CoE":  "Machine Learning Optimization",
        "CHTM": "Data-Driven Service Analytics",
        "CAS":  "Computational Social Analysis",
    }
    _m_words = set(inferred_method.lower().split()) - stop - {"system", "model", "based"}
    _t_words  = set(title_lower.split()) - stop
    if _m_words & _t_words:  # shared word → method is just the title renamed
        inferred_method = _novel_tech.get(dept_abbr, "Deep Learning and Predictive Analytics")

    # ── Infer target scope from objectives + title ───────────────────────
    # ── Academic modifier from objectives ────────────────────────────────
    modifier = "Integrated"
    if any(w in obj_lower for w in ["compare", "comparative", "versus", "contrast"]):
        modifier = "Comparative"
    elif any(w in obj_lower for w in ["improve", "enhance", "optimiz"]):
        modifier = "Enhanced"
    elif any(w in obj_lower for w in ["adapt", "personaliz", "dynamic"]):
        modifier = "Adaptive"
    elif any(w in obj_lower for w in ["intellig", "smart", "ai", "machine learn"]):
        modifier = "Intelligent"
    elif dept_abbr in ("CCJE", "CAS"):
        modifier = "Community-Based"
    elif dept_abbr == "CHTM":
        modifier = "Technology-Assisted"

    # ── Strip generic nouns to get the pure semantic topic ───────────────
    generic_nouns = {
        # System/output nouns
        "system", "application", "platform", "tool", "framework", "model",
        "dashboard", "database", "prototype", "solution", "service",
        # System-type descriptors (these describe the KIND of system, not the domain)
        "decision", "support", "intelligent", "enhanced", "predictive",
        "automated", "smart", "integrated", "computerized", "electronic",
        "advanced", "digital", "mobile", "online", "web", "based",
        # Process/activity words
        "management", "monitoring", "tracking", "information",
        "detection", "recognition", "classification", "verification",
        "prediction", "assessment", "evaluation", "optimization",
        "processing", "generation", "registration", "identification",
        "approach", "study", "analysis", "design", "development", "using",
        # Generic output types
        "device", "sensor", "apparatus", "equipment",
        "level", "data", "real-time", "realtime",
        # Method / technology words (describe HOW, not WHAT)
        "computer", "vision", "machine", "artificial", "intelligence",
        "deep", "neural", "network", "algorithm", "learning",
        # Technology / methodology prefixes (synced with _TITLE_FILLER)
        "blockchain", "cloud", "iot", "powered", "driven", "enabled",
        "arduino", "raspberry", "attendance", "scheduling",
        "wearable", "portable",
        # ML architecture descriptors
        "convolutional", "recurrent", "reinforcement", "generative",
        "adversarial", "transformer", "natural",
        # ML model abbreviations + technology abbreviations (lowercase)
        "cnn", "rnn", "lstm", "gan", "svm", "bert", "gpt", "yolo",
        "yolov5", "yolov7", "yolov8", "xgboost",
        "nlp", "gis", "rfid", "nfc", "gps", "api", "rpa", "pwa",
        # Popular ML/CV framework names (describe HOW, not WHAT)
        "tensorflow", "pytorch", "opencv", "mediapipe", "keras",
        "scikit-learn", "lite",
        # Quality / descriptor adjectives
        "adaptive", "comparative", "comprehensive", "efficient",
        "effective", "innovative", "reliable", "scalable",
        "interactive", "dynamic", "responsive", "modular",
        "difficulty", "accuracy", "performance", "quality",
    }

    def _is_generic_word(w):
        wl = w.lower().strip(".,;:!?()'\"")
        if wl in generic_nouns or wl in stop:
            return True
        # Plural handling: "Networks" → "network", "Sensors" → "sensor"
        if wl.endswith("s") and len(wl) > 2 and (wl[:-1] in generic_nouns or wl[:-1] in stop):
            return True
        # Also catch anything already in _TITLE_FILLER (keeps both sets in sync)
        if _is_filler_word(wl):
            return True
        # Decompose hyphenated compounds like "Web-Based", "Cloud-Based",
        # "IoT-Enabled", "Learning-Based":
        # filter if ALL parts are generic/filler/short
        parts = wl.split('-')
        if len(parts) > 1:
            return all(
                _is_filler_word(p) or p in generic_nouns or p in stop
                or len(p) <= 2
                or (p.endswith("s") and len(p) > 2 and (p[:-1] in generic_nouns or p[:-1] in stop))
                for p in parts
            )
        return False

    # Words that refer to audiences, beneficiaries, respondent populations,
    # or generic context settings — must NEVER appear in a generated title.
    _audience_words = {
        # Health / medical
        "healthcare", "health", "care", "allied", "medical",
        "hospital", "clinic", "nurse", "nurses", "doctor", "doctors",
        "patient", "patients",
        # Business / corporate
        "business", "enterprise", "enterprises", "corporate", "corporation",
        "company", "companies", "firm", "firms", "establishment", "establishments",
        "industry", "industries", "sector", "sectors",
        "organization", "organizations", "organisation", "organisations",
        "setting", "settings", "environment", "environments",
        # Government / political / geographic context
        "government", "governmental", "public", "private", "national",
        "federal", "local", "regional", "global", "international",
        "political", "civic", "state", "provincial",
        # People / roles
        "student", "students", "client", "clients",
        "community", "communities", "beneficiary", "beneficiaries",
        "respondent", "respondents", "participant", "participants",
        "employee", "employees", "personnel", "staff", "worker", "workers",
        "teacher", "teachers", "faculty", "officer", "officers",
        "user", "users", "people", "resident", "residents",
        # Places / institutions
        "barangay", "municipal", "municipality", "city", "province",
        "school", "university", "college",
        # Geographic / directional
        "north", "south", "east", "west", "central",
        "negros", "occidental", "oriental",
        # Institution names
        "campus", "branch", "sti", "wnu",
        # Education levels / grading
        "senior", "junior", "high", "elementary", "grade", "grades",
        "section", "sections", "class", "classes", "course",
        "science", "math", "stem", "humss", "abm", "tvl", "ict",
        # Beneficiaries / roles not yet covered
        "farmer", "farmers", "customer", "customers",
        "consumer", "consumers", "tourist", "tourists",
        "guest", "guests", "prospective",
        # Disability / accessibility descriptors
        "visually", "impaired", "disabled", "blind", "deaf", "mute",
        "handicapped", "hearing",
        # Location / geography descriptors
        "urban", "rural", "coastal", "upland", "lowland", "remote",
        "small-scale", "large-scale",
    }

    content_words = []
    for w in proposed_title.split():
        # Strip trailing punctuation so "(CNN)" → "CNN", "System." → "System"
        clean = w.strip(".,;:!?()'\"")
        cl = clean.lower()
        if cl in stop or cl in _audience_words:
            continue
        # Decompose hyphenated words for audience check:
        # "School-Based" → "school" is in _audience_words → skip
        if '-' in cl and any(p in _audience_words for p in cl.split('-')):
            continue
        # Keep short words if they have ANY uppercase char (catches IoT, pH, App)
        if len(clean) <= 3:
            if len(clean) >= 2 and any(c.isupper() for c in clean):
                content_words.append(clean)
            continue
        content_words.append(clean)

    topic_words = [
        w for w in content_words
        if not _is_generic_word(w) and w.lower() not in _audience_words
    ]
    topic = " ".join(topic_words[:4]) if topic_words else " ".join(content_words[:3])
    if not topic:
        topic = proposed_title

    # ── Pivot agenda keyword not yet used ────────────────────────────────
    unused_novel = [
        k for k in agenda_kws
        if k not in combined_input and k not in combined_similar
    ]
    pivot_kw = unused_novel[0] if unused_novel else ""

    # ── System noun variety per dept ─────────────────────────────────────
    sys_nouns = {
        "CICT": ["System",    "Framework",  "Model",    "Platform",   "Application"],
        "CBMA": ["Framework", "Model",      "System",   "Tool",       "Dashboard"],
        "CCJE": ["Model",     "System",     "Framework","Tool",       "Database"],
        "CED":  ["System",    "Framework",  "Platform", "Tool",       "Environment"],
        "CoE":  ["System",    "Model",      "Framework","Design",     "Prototype"],
        "CHTM": ["System",    "Framework",  "Platform", "Service",    "Tool"],
        "CAS":  ["Study",     "Framework",  "Analysis", "Model",      "Assessment"],
    }
    sn = sys_nouns.get(dept_abbr, ["System", "Framework", "Model", "Platform", "Tool"])

    def _art(word):
        """Return 'An' before vowel-starting words, 'A' otherwise."""
        return "An" if word and word[0].lower() in "aeiou" else "A"

    # ── 5 structurally distinct title patterns ──────────────────────────
    # Each uses the student's actual topic words to stay relevant.
    # _smart_title() preserves acronyms (IoT, RFID, BERT, etc.)
    _topic = _smart_title(topic)
    candidates = [
        {
            "title": f"{_art(inferred_method)} {inferred_method} Approach to {_topic}",
            "reason": (
                f"Leads with the methodology ({inferred_method}) instead of the subject "
                "matter — structurally distinct from existing titles in the database."
            ),
        },
        {
            "title": f"{_topic} Analytics and Insights Using {inferred_method}",
            "reason": (
                "Reframes as a data analytics study focused on insights rather than "
                "system development — a different research category."
            ),
        },
        {
            "title": (
                f"{_smart_title(pivot_kw)}-Enhanced {_topic} {sn[2]}"
                if pivot_kw else
                f"{modifier} {_topic} {sn[2]} via {inferred_method}"
            ),
            "reason": (
                (
                    f"Introduces '{pivot_kw}' — a {dept_abbr} Research Agenda keyword "
                    "not present in any similar entry — adding a novel technical angle "
                    "while keeping your original topic."
                )
                if pivot_kw else
                (
                    f"Adds the '{modifier}' qualifier with a different structural noun "
                    f"({sn[2]}), positioning this as an advancement over existing work."
                )
            ),
        },
        {
            "title": f"{_topic} Decision Support {sn[3]} with {inferred_method}",
            "reason": (
                "Repositions as a decision-support tool — a distinct academic category "
                "that doesn't overlap with existing system-development titles."
            ),
        },
        {
            "title": f"A Comparative Study of {_topic} Methods Using {inferred_method}",
            "reason": (
                "Frames as a comparative research study instead of system development "
                "— evaluated on a different academic rubric."
            ),
        },
    ]

    # ── BGE similarity filter ─────────────────────────────────────────────
    _rejected_norm = {t.strip().lower() for t in (rejected_titles or [])}
    ref_texts = (all_existing_titles or similar_titles)[:10]

    # Proper display names for lowercase acronyms in AGENDA_KEYWORDS
    _KW_DISPLAY: dict[str, str] = {
        "iot": "IoT", "nlp": "NLP", "lms": "LMS",
        "ai": "AI", "ebusiness": "eBusiness",
    }

    if ref_texts:
        try:
            _m         = get_model()
            cand_texts = [c["title"] for c in candidates]
            all_enc    = _m.encode(cand_texts + ref_texts, convert_to_numpy=True)
            cand_enc   = all_enc[:len(cand_texts)]
            exist_enc  = all_enc[len(cand_texts):]
            max_exist  = cosine_similarity(cand_enc, exist_enc).max(axis=1)

            if _rejected_norm:
                rej_list = list(_rejected_norm)[:10]
                # Strip filler from rejected titles so generic words don't
                # inflate rejection risk between unrelated titles.
                rej_stripped = [_strip_title_filler(t) for t in rej_list]
                rej_enc  = _m.encode(rej_stripped, convert_to_numpy=True)
                cand_stripped = [_strip_title_filler(c["title"]) for c in candidates]
                cand_strip_enc = _m.encode(cand_stripped, convert_to_numpy=True)
                max_rej  = cosine_similarity(cand_strip_enc, rej_enc).max(axis=1)
            else:
                max_rej = [0.0] * len(candidates)

            paired   = list(zip(candidates, max_exist, max_rej))
            filtered = [
                (c, me, mr) for c, me, mr in paired
                if round(float(mr) * 100, 1) < _REJECTION_RISK_WARNING_PCT
            ]

            if not filtered:
                candidates = []
            else:
                filtered.sort(key=lambda x: x[1])
                passed = [c for c, me, _ in filtered if me < 0.65]
                fallbacks = [c for c, me, _ in filtered if me >= 0.65]
                all_cands = passed + fallbacks

                def _fill_pivot_reason(c: dict, mr: float) -> None:
                    """Fill in the deferred reason for pivot candidates based on actual risk."""
                    pk = c.pop("_pivot_kw", None)
                    if pk is None:
                        return
                    if mr < 0.45:
                        c["reason"] = (
                            f"Pivots to the agenda keyword '{pk}' as the central concept — "
                            "distinct from all existing and rejected entries. Strong novel angle."
                        )
                    elif mr < 0.70:
                        c["reason"] = (
                            f"Pivots to the agenda keyword '{pk}' as the central concept — "
                            "moderate semantic similarity with existing entries detected. "
                            "Refine with a specific application domain or methodology to strengthen."
                        )
                    else:
                        c["reason"] = (
                            f"Pivots to the agenda keyword '{pk}' — similar titles already exist "
                            "in the database. Add a specific scope, method, or application domain "
                            "to clearly differentiate this from prior work."
                        )

                if _rejected_norm:
                    try:
                        all_cand_stripped = [_strip_title_filler(c["title"]) for c in all_cands]
                        ac_enc  = _m.encode(all_cand_stripped, convert_to_numpy=True)
                        ac_rej  = cosine_similarity(ac_enc, rej_enc).max(axis=1)
                        for c, mr in zip(all_cands, ac_rej):
                            risk_pct = round(float(mr) * 100, 1)
                            risk_meta = _classify_rejection_risk(risk_pct)
                            c["est_risk_pct"] = risk_pct
                            c["risk_label"] = risk_meta["label"]
                            c["risk_color"] = risk_meta["color"]
                            _fill_pivot_reason(c, mr)
                    except Exception:
                        candidates = []
                    else:
                        candidates = all_cands
                else:
                    for c in all_cands:
                        _fill_pivot_reason(c, 0.0)
                        c["est_risk_pct"] = 0.0
                        c["risk_label"] = "Low Risk"
                        c["risk_color"] = "success"
                    candidates = all_cands
        except Exception:
            candidates = []

    for c in candidates:
        c.setdefault("est_risk_pct", 0.0)
        c.setdefault("risk_label", "Low Risk")
        c.setdefault("risk_color", "success")

    # Remove exact title duplicates already in the database
    recs = [
        c for c in candidates
        if c["title"].strip().lower() not in existing_normalized
        and c.get("est_risk_pct", 0.0) < _REJECTION_RISK_WARNING_PCT
    ]

    return recs[:5]


# ── Known acronyms / special-case words for smart title casing ──────
_KNOWN_ACRONYMS: dict[str, str] = {
    "iot": "IoT", "nlp": "NLP", "ai": "AI", "ar": "AR", "vr": "VR",
    "qr": "QR", "gis": "GIS", "rfid": "RFID", "url": "URL",
    "bert": "BERT", "gpt": "GPT", "lstm": "LSTM", "cnn": "CNN",
    "rnn": "RNN", "gan": "GAN", "svm": "SVM", "yolo": "YOLO",
    "yolov5": "YOLOv5", "yolov7": "YOLOv7", "yolov8": "YOLOv8",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch", "opencv": "OpenCV",
    "xgboost": "XGBoost", "mediapipe": "MediaPipe", "nmap": "Nmap",
    "lms": "LMS", "otp": "OTP", "sms": "SMS", "pdf": "PDF",
    "nfc": "NFC", "gps": "GPS",
    "api": "API", "rpa": "RPA", "pwa": "PWA", "pos": "POS",
    "ebusiness": "eBusiness", "e-learning": "e-Learning",
    "ph": "pH", "phq-9": "PHQ-9", "gad-7": "GAD-7",
    "nsl-kdd": "NSL-KDD", "servqual": "SERVQUAL",
    "ii": "II", "iii": "III", "iv": "IV",
}


def _smart_title(text: str) -> str:
    """Title-case *text* while preserving known acronyms and already-uppercase words.

    Unlike str.title() which turns 'IoT' → 'Iot' and 'RFID' → 'Rfid',
    this looks up each word (and each hyphen-part) against _KNOWN_ACRONYMS
    and keeps already-all-caps tokens intact.
    """
    if not text:
        return text
    parts = []
    for word in text.split():
        # Handle hyphenated compounds part by part
        if '-' in word:
            sub_parts = []
            for p in word.split('-'):
                pl = p.lower()
                if pl in _KNOWN_ACRONYMS:
                    sub_parts.append(_KNOWN_ACRONYMS[pl])
                elif p.isupper() and len(p) >= 2:
                    sub_parts.append(p)          # already uppercase — keep
                else:
                    sub_parts.append(p.capitalize())
            parts.append('-'.join(sub_parts))
        else:
            wl = word.lower()
            if wl in _KNOWN_ACRONYMS:
                parts.append(_KNOWN_ACRONYMS[wl])
            elif word.isupper() and len(word) >= 2:
                parts.append(word)               # e.g. "CCTV" stays
            else:
                parts.append(word.capitalize())
    return ' '.join(parts)


# ── Generic / filler words stripped before quick-similarity encoding ──
_TITLE_FILLER = {
    # articles & prepositions
    "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
    "with", "using", "based", "its", "this", "are", "is", "be", "as",
    "by", "from", "that", "which", "via", "through",
    # generic system / research words (inflate similarity between ANY titles)
    "system", "systems", "study", "research", "analysis", "design",
    "development", "implementation", "approach", "model", "application",
    "platform", "tool", "framework", "solution", "module", "prototype",
    "project", "proposed", "web-based", "web", "mobile", "online",
    "enhanced", "improved", "automated", "smart", "intelligent",
    "integrated", "advanced", "computerized", "digital", "electronic",
    "ai-based", "ai", "machine", "learning",
    # technology / methodology prefixes
    "blockchain", "cloud", "iot", "neural", "deep",
    "powered", "driven", "enabled", "arduino", "raspberry",
    "nlp", "gis", "rfid", "nfc", "gps",
    # popular ML framework names
    "tensorflow", "pytorch", "opencv", "mediapipe", "keras", "lite",
    # generic activity / output words (appear in EVERY domain)
    "monitoring", "management", "tracking", "detection", "recognition",
    "prediction", "classification", "verification", "assessment",
    "evaluation", "optimization", "processing", "generation",
    "identification", "registration", "attendance", "scheduling",
    "device", "apparatus", "equipment", "sensor", "sensors",
    "real-time", "realtime", "portable", "wearable",
    "level", "data", "information",
}


def _is_filler_word(word: str) -> bool:
    """Check if a word is filler, including common plural forms."""
    w = word.lower()
    if w in _TITLE_FILLER or len(w) <= 1:
        return True
    # Handle plurals: "systems" → "system", "sensors" → "sensor"
    if w.endswith("s") and len(w) > 2 and w[:-1] in _TITLE_FILLER:
        return True
    return False


def _strip_title_filler(title: str) -> str:
    """Remove generic filler words so embeddings focus on domain-specific content.
    Handles hyphenated compounds and plural forms."""
    result = []
    for w in title.split():
        clean = w.lower().strip(".,;:!?()\"'-")
        if len(clean) <= 1:
            continue
        if _is_filler_word(clean):
            continue
        # Decompose hyphenated compounds: remove if ALL parts are filler
        if '-' in clean:
            parts = [p for p in clean.split('-') if p]
            if parts and all(_is_filler_word(p) for p in parts):
                continue
        result.append(w)
    # If stripping removed everything, keep original (very short / generic titles)
    return " ".join(result) if result else title


def _batch_get_embeddings(texts: list[str]) -> np.ndarray:
    """Encode a list of texts, using cache where possible, batch-encoding the rest."""
    keys = [hashlib.md5((t or "").encode("utf-8")).hexdigest() for t in texts]
    result = [None] * len(texts)
    to_encode = []   # (index, text) pairs that are NOT cached
    for i, (k, t) in enumerate(zip(keys, texts)):
        if k in _embedding_cache:
            result[i] = _embedding_cache[k]
        else:
            to_encode.append((i, k, t or ""))

    if to_encode:
        # Evict oldest 20% when cache exceeds threshold (prevents unbounded growth)
        if len(_embedding_cache) + len(to_encode) >= _EMBEDDING_CACHE_MAX:
            evict_count = _EMBEDDING_CACHE_MAX // 5
            for old_key in list(_embedding_cache)[:evict_count]:
                del _embedding_cache[old_key]
        batch_texts = [t for _, _, t in to_encode]
        batch_embs = get_model().encode(batch_texts, convert_to_numpy=True)
        for (i, k, _), emb in zip(to_encode, batch_embs):
            _embedding_cache[k] = emb
            result[i] = emb

    return np.array(result)


def quick_title_similarity(proposed_title: str, entries: list[dict]) -> dict:
    """
    Fast title-only similarity check for the live meter.
    Uses stripped (filler-free) titles + batch encoding for speed & accuracy.
    Returns {score, top_match, color, count_similar}.
    """
    if not entries or not proposed_title.strip():
        return {"score": 0.0, "top_match": "", "color": "success", "count_similar": 0}

    stripped_query = _strip_title_filler(proposed_title)
    entry_titles = [e.get("title") or "" for e in entries]
    stripped_entries = [_strip_title_filler(t) for t in entry_titles]

    # Batch encode everything at once
    all_texts = [stripped_query] + stripped_entries
    all_embs = _batch_get_embeddings(all_texts)
    q_emb = all_embs[0:1]
    e_embs = all_embs[1:]

    # Vectorised cosine similarity (single matrix op)
    scores = cosine_similarity(q_emb, e_embs)[0]

    max_idx = int(np.argmax(scores))
    max_pct = round(float(scores[max_idx]) * 100, 1)
    count_similar = int(np.sum(scores >= 0.65))
    if max_pct >= 90:
        color = "danger"
    elif max_pct >= 75:
        color = "warning"
    else:
        color = "success"
    return {
        "score": max_pct,
        "top_match": entries[max_idx].get("title", ""),
        "color": color,
        "count_similar": count_similar,
    }


def get_word_matches(proposed_title: str, entries: list[dict], top_n: int = 5) -> list[dict]:
    """
    For each of the top-N most similar entries (by title), find which words
    in the proposed title semantically overlap.
    Uses batch encoding for speed.
    Returns list of {title, score, matching_words[]}.
    """
    if not entries or not proposed_title.strip():
        return []
    stop = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "using", "based", "its", "this", "are", "is", "be", "as",
        "by", "from", "that", "which", "system", "study", "research",
    }

    # Use stripped titles for ranking, but report matches on original titles
    stripped_query = _strip_title_filler(proposed_title)
    entry_titles = [e.get("title") or "" for e in entries]
    stripped_entries = [_strip_title_filler(t) for t in entry_titles]

    all_texts = [stripped_query] + stripped_entries
    all_embs = _batch_get_embeddings(all_texts)
    q_emb = all_embs[0:1]
    e_embs = all_embs[1:]
    scores = cosine_similarity(q_emb, e_embs)[0]

    # Get top-N indices
    top_indices = np.argsort(scores)[::-1][:top_n]

    proposed_words = [w for w in proposed_title.split() if w.lower() not in stop and len(w) > 2]

    # Batch-encode proposed words for semantic matching
    pw_embs = _batch_get_embeddings(proposed_words) if proposed_words else np.array([])

    results = []
    for idx in top_indices:
        sim = float(scores[idx])
        entry = entries[idx]
        entry_title_lower = (entry.get("title") or "").lower()
        entry_content_words = [w for w in entry_title_lower.split()
                               if w not in stop and len(w) > 3]

        matching = []
        if proposed_words and entry_content_words:
            # Batch-encode entry words
            ew_embs = _batch_get_embeddings(entry_content_words)
            for pi, pw in enumerate(proposed_words):
                if pw.lower() in entry_title_lower:
                    matching.append(pw)
                    continue
                # Semantic: check max similarity of this proposed word vs entry words
                if len(pw_embs) > 0 and len(ew_embs) > 0:
                    word_sims = cosine_similarity(pw_embs[pi:pi+1], ew_embs)[0]
                    if word_sims.max() >= 0.75:
                        matching.append(pw)

        results.append({
            "title": entry.get("title", ""),
            "score": round(sim * 100, 1),
            "matching_words": list(dict.fromkeys(matching)),
        })
    return results


def compute_rejection_risk(
    proposed_title: str,
    proposed_objectives: str,
    proposed_scope: str,
    rejected_entries: list[dict],
) -> dict:
    """
    Compute how likely a proposed title is to be rejected based on
    semantic similarity to historically rejected entries.
    Returns dict with risk_pct, label, color, message, top_match.
    """
    _no_data = {
        "risk_pct": 0.0,
        "label": "No Data",
        "color": "secondary",
        "message": "No rejected proposals in this department yet — risk cannot be estimated.",
        "top_match": None,
    }
    if not rejected_entries:
        return _no_data
    # Title-only comparison: panel risk is about the title's novelty,
    # not the entire proposal. Using weighted obj+scope means ANY title
    # in the same research domain shows High Risk — defeating the purpose.
    # Strip filler words so generic terms like "system", "using", "detection"
    # don't inflate the similarity between unrelated titles.
    q_stripped = _strip_title_filler(proposed_title)
    # Batch encode all rejected titles at once — single matrix op
    rej_texts = [_strip_title_filler(e.get("title") or "") for e in rejected_entries]
    all_texts = [q_stripped] + rej_texts
    all_embs  = _batch_get_embeddings(all_texts)
    q_emb     = all_embs[0:1]
    rej_embs  = all_embs[1:]
    scores    = cosine_similarity(q_emb, rej_embs)[0]
    if len(scores) == 0:
        return _no_data
    max_idx = int(np.argmax(scores))
    risk_pct = round(float(scores[max_idx]) * 100, 1)
    top_match = rejected_entries[max_idx]["title"]
    risk_meta = _classify_rejection_risk(risk_pct)
    return {
        "risk_pct": risk_pct,
        "label": risk_meta["label"],
        "color": risk_meta["color"],
        "message": risk_meta["message"],
        # Only show the matched rejected title when there's a meaningful
        # resemblance (Moderate/High).  At Low Risk the "closest" match is
        # essentially random noise — showing it confuses users.
        "top_match": top_match if risk_pct >= _REJECTION_RISK_WARNING_PCT else None,
    }


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 1 — Cross-field consistency check
# ═══════════════════════════════════════════════════════════════════════

def check_field_consistency(
    title: str, objectives: str, scope: str,
) -> dict | None:
    """
    Detect internal contradictions between the user's own title, objectives,
    and scope.  Returns a dict with warnings, or None if fields are consistent.
    Each pair is compared via cosine similarity; a score < 0.40 flags a mismatch.
    """
    if not title or not objectives:
        return None

    t_emb = _get_cached_embedding(title).reshape(1, -1)
    o_emb = _get_cached_embedding(objectives).reshape(1, -1)
    t_o_sim = float(cosine_similarity(t_emb, o_emb)[0][0])

    warnings = []

    if t_o_sim < 0.40:
        warnings.append({
            "pair": "Title ↔ Objectives",
            "similarity": round(t_o_sim * 100, 1),
            "message": (
                "Your title and objectives appear to describe different topics "
                f"({round(t_o_sim * 100)}% similarity). Panelists may flag this as inconsistent."
            ),
        })

    if scope:
        s_emb = _get_cached_embedding(scope).reshape(1, -1)
        t_s_sim = float(cosine_similarity(t_emb, s_emb)[0][0])
        o_s_sim = float(cosine_similarity(o_emb, s_emb)[0][0])

        if t_s_sim < 0.40:
            warnings.append({
                "pair": "Title ↔ Scope",
                "similarity": round(t_s_sim * 100, 1),
                "message": (
                    "Your title and scope seem misaligned "
                    f"({round(t_s_sim * 100)}% similarity). "
                    "Make sure the scope directly supports the title's topic."
                ),
            })
        if o_s_sim < 0.40:
            warnings.append({
                "pair": "Objectives ↔ Scope",
                "similarity": round(o_s_sim * 100, 1),
                "message": (
                    "Your objectives and scope appear to diverge "
                    f"({round(o_s_sim * 100)}% similarity). "
                    "Consider tightening the scope to match what your objectives aim to achieve."
                ),
            })

    return {"warnings": warnings, "consistent": len(warnings) == 0} if warnings else None


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 2 — Semantic topic clustering (replaces bigram approach)
# ═══════════════════════════════════════════════════════════════════════

def cluster_topics(entries: list[dict], threshold: float = 0.70, max_clusters: int = 30) -> list[dict]:
    """
    Cluster research titles by embedding similarity using agglomerative
    clustering.  Returns a list of topic clusters, each with a representative
    label, count, and sample titles.
    """
    if not entries:
        return []

    titles = [e.get("title") or "" for e in entries]
    stripped = [_strip_title_filler(t) for t in titles]
    embs = _batch_get_embeddings(stripped)

    from sklearn.cluster import AgglomerativeClustering

    # distance_threshold = 1 - similarity_threshold
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1.0 - threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(embs)

    # Group titles by cluster
    from collections import defaultdict
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        groups[label].append(idx)

    # Build output: sort by cluster size descending
    clusters = []
    for label, indices in sorted(groups.items(), key=lambda x: -len(x[1])):
        if len(indices) < 2:
            continue
        # Pick the shortest title as representative label (usually the cleanest)
        rep_idx = min(indices, key=lambda i: len(titles[i]))
        sample = [titles[i] for i in indices[:5]]
        clusters.append({
            "topic": _strip_title_filler(titles[rep_idx]).title() or titles[rep_idx],
            "count": len(indices),
            "titles": sample,
        })
        if len(clusters) >= max_clusters:
            break

    return clusters


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 3 — Scope overlap detection
# ═══════════════════════════════════════════════════════════════════════

_SCOPE_KEYWORDS = {
    "location": [
        "barangay", "municipality", "city", "province", "school",
        "university", "college", "campus", "branch", "hospital",
        "clinic", "office", "company", "department", "region",
    ],
    "population": [
        "student", "students", "teacher", "teachers", "faculty",
        "employee", "employees", "staff", "resident", "residents",
        "farmer", "farmers", "patient", "patients", "customer",
        "customers", "tourist", "tourists", "respondent", "respondents",
        "grade", "senior", "junior", "elementary",
    ],
}


def detect_scope_overlaps(
    proposed_scope: str,
    entries: list[dict],
    sim_threshold: float = 0.80,
) -> list[dict]:
    """
    Find existing entries whose scope targets the same location/population
    as the proposed scope using a combination of keyword extraction and
    embedding similarity on the scope field alone.
    Returns list of {title, scope, scope_sim, shared_keywords[]}.
    """
    if not proposed_scope or not entries:
        return []

    entry_scopes = [e.get("scope") or "" for e in entries]
    non_empty = [(i, s) for i, s in enumerate(entry_scopes) if s.strip()]
    if not non_empty:
        return []

    # Embedding similarity on scope field
    q_emb = _get_cached_embedding(proposed_scope).reshape(1, -1)
    scope_texts = [s for _, s in non_empty]
    s_embs = _batch_get_embeddings(scope_texts)
    sims = cosine_similarity(q_emb, s_embs)[0]

    # Extract scope keywords from proposed scope
    proposed_lower = proposed_scope.lower()
    proposed_kws = set()
    for category, kws in _SCOPE_KEYWORDS.items():
        for kw in kws:
            if kw in proposed_lower:
                proposed_kws.add(kw)

    overlaps = []
    for j, (orig_idx, scope_text) in enumerate(non_empty):
        sim = float(sims[j])
        if sim < sim_threshold:
            continue

        # Find shared scope keywords
        entry_lower = scope_text.lower()
        shared = [kw for kw in proposed_kws if kw in entry_lower]

        overlaps.append({
            "title": entries[orig_idx].get("title", ""),
            "scope": scope_text[:200],
            "scope_sim": round(sim * 100, 1),
            "shared_keywords": shared,
        })

    overlaps.sort(key=lambda x: x["scope_sim"], reverse=True)
    return overlaps[:5]


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 4 — Dynamic word swaps via embeddings
# ═══════════════════════════════════════════════════════════════════════

def generate_dynamic_word_swaps(
    proposed_title: str,
    similar_titles: list[str],
    all_titles: list[str] | None = None,
    top_n: int = 5,
) -> list[dict]:
    """
    For each overlapping content word in the proposed title, find the nearest
    semantically similar word from the broader corpus that does NOT appear in
    similar titles.  No hardcoded dictionary needed.
    Returns list of {original, replacement, reason}.
    """
    if not similar_titles:
        return []

    stop = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "using", "based", "its", "this", "are", "is", "be", "as",
        "by", "from", "that", "which",
    }

    similar_text = " ".join(similar_titles).lower()
    similar_word_set = set(similar_text.split())

    # Extract content words from proposed title
    proposed_words = []
    for w in proposed_title.split():
        clean = w.strip(".,;:!?()'\"").lower()
        if clean in stop or len(clean) <= 3 or _is_filler_word(clean):
            continue
        if _is_locked_title_term(w):
            continue
        if clean in similar_text:
            proposed_words.append(w)

    if not proposed_words:
        return []

    # Build candidate replacement pool from all titles
    corpus_titles = all_titles or similar_titles
    corpus_words = set()
    for t in corpus_titles:
        for w in t.lower().split():
            w = w.strip(".,;:!?()'\"")
            if (
                w not in stop
                and len(w) > 3
                and not _is_filler_word(w)
                and w not in similar_word_set
                and not _is_locked_title_term(w)
            ):
                corpus_words.add(w)

    if not corpus_words:
        return []

    corpus_list = list(corpus_words)
    corpus_embs = _batch_get_embeddings(corpus_list)

    swaps = []
    seen = set()
    for pw in proposed_words[:top_n]:
        pw_clean = pw.strip(".,;:!?()'\"").lower()
        if pw_clean in seen:
            continue
        seen.add(pw_clean)

        pw_emb = _get_cached_embedding(pw_clean).reshape(1, -1)
        sims = cosine_similarity(pw_emb, corpus_embs)[0]

        # Find best replacement: similar meaning but not in similar titles
        best_idx = None
        best_sim = 0.0
        for idx in np.argsort(sims)[::-1]:
            candidate = corpus_list[idx]
            if candidate == pw_clean:
                continue
            if candidate in similar_word_set:
                continue
            if _is_locked_title_term(candidate):
                continue
            if sims[idx] < 0.45:
                break
            best_idx = idx
            best_sim = sims[idx]
            break

        if best_idx is not None:
            replacement = _smart_title(corpus_list[best_idx])
            swaps.append({
                "original": pw,
                "replacement": replacement,
                "reason": (
                    f"'{pw}' appears in similar titles — '{replacement}' is semantically close "
                    f"({round(best_sim * 100)}% match) but absent from existing entries."
                ),
            })

    return swaps


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 5 — Confidence calibration per department
# ═══════════════════════════════════════════════════════════════════════

def calibrate_thresholds(entries: list[dict]) -> dict:
    """
    Compute department-specific similarity statistics so thresholds can be
    interpreted relative to the baseline.
    Returns {mean, std, warning_threshold, danger_threshold, n_entries, note}.
    """
    if len(entries) < 5:
        return {
            "mean": None, "std": None,
            "warning_threshold": 75.0,
            "danger_threshold": 90.0,
            "n_entries": len(entries),
            "note": "Too few entries to calibrate — using default thresholds.",
        }

    titles = [_strip_title_filler(e.get("title") or "") for e in entries]
    embs = _batch_get_embeddings(titles)

    # Compute pairwise similarity for a sample (cap at 200 for speed)
    sample_size = min(len(embs), 200)
    sample_embs = embs[:sample_size]
    pairwise = cosine_similarity(sample_embs)

    # Extract upper triangle (exclude self-comparisons)
    n = pairwise.shape[0]
    upper_vals = []
    for i in range(n):
        for j in range(i + 1, n):
            upper_vals.append(pairwise[i][j])

    if not upper_vals:
        return {
            "mean": None, "std": None,
            "warning_threshold": 75.0,
            "danger_threshold": 90.0,
            "n_entries": len(entries),
            "note": "Insufficient data for calibration.",
        }

    arr = np.array(upper_vals) * 100
    mean_sim = float(np.mean(arr))
    std_sim = float(np.std(arr))

    # Dynamic thresholds: mean + 1.5*std for warning, mean + 2.5*std for danger
    # But never lower than the defaults
    cal_warning = max(75.0, round(mean_sim + 1.5 * std_sim, 1))
    cal_danger = max(90.0, round(mean_sim + 2.5 * std_sim, 1))

    note = None
    if mean_sim > 55:
        note = (
            f"This department has naturally high baseline similarity "
            f"(mean {mean_sim:.0f}%). Titles in {entries[0].get('department_name', 'this dept').split(' – ')[0] if entries else 'this dept'} "
            f"share more vocabulary than average."
        )

    return {
        "mean": round(mean_sim, 1),
        "std": round(std_sim, 1),
        "warning_threshold": cal_warning,
        "danger_threshold": cal_danger,
        "n_entries": len(entries),
        "note": note,
    }


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 6 — Objective-level duplicate detection
# ═══════════════════════════════════════════════════════════════════════

def detect_objective_duplicates(
    proposed_objectives: str,
    results: list[dict],
    obj_threshold: float = 0.85,
    title_ceiling: float = 0.75,
) -> list[dict]:
    """
    Find entries where the title looks different but the objectives are
    nearly identical — potential reframings of the same research question.
    Only flags entries whose title similarity is BELOW title_ceiling but
    whose objective similarity is ABOVE obj_threshold.
    Returns list of {title, obj_sim, title_sim, message}.
    """
    if not proposed_objectives or not results:
        return []

    # Filter to entries that have objective similarity data
    candidates = [
        r for r in results
        if r.get("obj_sim") is not None
        and r.get("title_sim") is not None
        and r["title_sim"] < title_ceiling * 100
        and r["obj_sim"] >= obj_threshold * 100
    ]

    duplicates = []
    for r in candidates:
        duplicates.append({
            "title": r["title"],
            "obj_sim": r["obj_sim"],
            "title_sim": r["title_sim"],
            "message": (
                f"Different title ({r['title_sim']:.0f}% match) but nearly identical "
                f"objectives ({r['obj_sim']:.0f}% match). This may be a reframing of "
                "the same research question — panelists could flag it."
            ),
        })

    duplicates.sort(key=lambda x: x["obj_sim"], reverse=True)
    return duplicates[:5]


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE 7 — Rejection reason pattern mining
# ═══════════════════════════════════════════════════════════════════════

def mine_rejection_reasons(rejected_entries: list[dict], top_n: int = 5) -> list[dict]:
    """
    Extract the most common rejection reason phrases from stored comments/reasons.
    Uses simple n-gram frequency for transparency (not a black box).
    Returns list of {reason, count, example_titles[]}.
    """
    if not rejected_entries:
        return []

    # Common rejection reason phrases to look for
    REASON_PATTERNS = [
        ("too broad", ["broad", "too broad", "vague", "not specific"]),
        ("lack of novelty", ["novelty", "already done", "already exists", "not new", "not novel", "duplicate"]),
        ("weak methodology", ["methodology", "method", "technique", "approach is weak"]),
        ("scope too narrow", ["too narrow", "limited scope", "narrow"]),
        ("not feasible", ["feasible", "not feasible", "infeasible", "unrealistic"]),
        ("similar to existing", ["similar", "same as", "overlap", "existing"]),
        ("incomplete proposal", ["incomplete", "missing", "not complete", "lacking"]),
        ("not aligned with agenda", ["agenda", "not aligned", "alignment", "relevance"]),
        ("poor title construction", ["title", "rephrase", "reword", "rename"]),
        ("ethical concerns", ["ethical", "ethics", "privacy", "consent"]),
    ]

    reason_counts: dict[str, dict] = {}

    for entry in rejected_entries:
        comments = (entry.get("comments") or entry.get("rejection_reason") or "").lower()
        if not comments:
            continue
        title = entry.get("title", "")

        for label, triggers in REASON_PATTERNS:
            if any(t in comments for t in triggers):
                if label not in reason_counts:
                    reason_counts[label] = {"count": 0, "titles": []}
                reason_counts[label]["count"] += 1
                if len(reason_counts[label]["titles"]) < 3:
                    reason_counts[label]["titles"].append(title)

    # Sort by frequency
    results = [
        {
            "reason": label.title(),
            "count": data["count"],
            "example_titles": data["titles"],
        }
        for label, data in sorted(reason_counts.items(), key=lambda x: -x[1]["count"])
    ]

    return results[:top_n]


def analyze(
    proposed_title: str,
    proposed_objectives: str,
    proposed_scope: str,
    entries: list[dict],
    dept_name: str = "",
    prog_name: str = "",
) -> dict:
    """
    Full analysis pipeline.

    Parameters
    ----------
    proposed_title / objectives / scope : str
        The user's proposed research text.
    entries : list[dict]
        List of dicts from the database, each with keys:
        id, title, objectives, scope, year, status, department_name, program_name.
    dept_name : str
        Department name for research agenda alignment check.
    prog_name : str
        Program name (informational only).

    Returns
    -------
    dict with keys: results, overall, suggestions, query, agenda_alignment
    """
    query_text = build_text(proposed_title, proposed_objectives, proposed_scope)

    # Field-weighted similarity with per-field breakdown (title 50%, obj 30%, scope 20%)
    detailed = _compute_field_scores(
        proposed_title, proposed_objectives, proposed_scope, entries
    )
    if detailed:
        scores = [d["score"] for d in detailed]
    else:
        corpus_texts = [build_text(e["title"], e["objectives"], e["scope"]) for e in entries]
        scores = compute_similarity(query_text, corpus_texts)
        detailed = [{"score": s, "title_sim": None, "obj_sim": None, "scope_sim": None}
                    for s in scores]

    def _pct(v):
        return round(v * 100, 1) if v is not None else None

    results = []
    for entry, detail in zip(entries, detailed):
        score = detail["score"]
        # Reduce weight for rejected titles — they still contribute, but less
        if entry.get("status") == "Rejected":
            score *= 0.70
        # Apply recency decay for older studies
        score = _apply_recency_decay(score, entry.get("year") or _CURRENT_YEAR)
        verdict = classify_verdict(score)

        results.append({
            "id": entry["id"],
            "title": entry["title"],
            "objectives": entry.get("objectives", ""),
            "scope": entry.get("scope", ""),
            "year": entry["year"],
            "status": entry["status"],
            "department_name": entry.get("department_name") or entry.get("department", ""),
            "program_name": entry.get("program_name") or "",
            "title_sim": _pct(detail.get("title_sim")),
            "obj_sim":   _pct(detail.get("obj_sim")),
            "scope_sim": _pct(detail.get("scope_sim")),
            **verdict,
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    raw_scores = [r["score"] / 100 for r in results]
    verdict = overall_verdict(raw_scores)

    existing_titles = [e["title"] for e in entries]
    suggestions = suggest_improvements(proposed_title, existing_titles)

    # Research agenda alignment check
    agenda_alignment = None
    if dept_name:
        _, matched_kws = agenda_boost_score(0.0, query_text, dept_name)
        if matched_kws:
            abbr = _detect_dept_abbr(dept_name)
            agenda_alignment = {
                "dept_abbr": abbr,
                "dept_name": dept_name,
                "matched_keywords": matched_kws,
                "message": (
                    f"Your research aligns with the {abbr} Research Agenda. "
                    f"Matched keywords: {', '.join(matched_kws)}."
                ),
            }
            suggestions.append(
                f"✅ Research Agenda Alignment ({abbr}): Your proposal matches agenda "
                f"keywords: {', '.join(matched_kws)}. This is a strong indicator of "
                "relevance to your college's research priorities."
            )

    # Title revision recommendations (only generated for Duplicate / Highly Similar)
    top_similar_titles = [
        r["title"] for r in results[:5]
        if r["color"] in ("danger", "warning")
    ]
    all_existing_titles = [r["title"] for r in results]
    rejected_titles     = [r["title"] for r in results if r.get("status") == "Rejected"]
    title_recommendations = generate_title_recommendations(
        proposed_title, top_similar_titles, verdict["color"], dept_name,
        proposed_objectives, all_existing_titles, rejected_titles,
    )
    title_recommendation_notice = None
    if verdict["color"] in ("danger", "warning") and not title_recommendations:
        title_recommendation_notice = _TITLE_RECOMMENDATION_NOTICE
        suggestions.append(
            _TITLE_RECOMMENDATION_NOTICE
        )

    # Word swaps — try dynamic embedding-based swaps first, fall back to dictionary
    word_swaps = generate_dynamic_word_swaps(
        proposed_title, top_similar_titles, all_existing_titles,
    )
    if not word_swaps:
        word_swaps = generate_word_swaps(
            proposed_title, top_similar_titles, dept_name,
        )

    # ── NEW: Feature 1 — Cross-field consistency check ───────────────
    consistency = check_field_consistency(
        proposed_title, proposed_objectives, proposed_scope,
    )

    # ── NEW: Feature 3 — Scope overlap detection ────────────────────
    scope_overlaps = detect_scope_overlaps(proposed_scope, entries)

    # ── NEW: Feature 5 — Confidence calibration per dept ─────────────
    calibration = calibrate_thresholds(entries)

    # ── NEW: Feature 6 — Objective-level duplicate detection ─────────
    obj_duplicates = detect_objective_duplicates(proposed_objectives, results)

    return {
        "query": {
            "title": proposed_title,
            "objectives": proposed_objectives,
            "scope": proposed_scope,
        },
        "results": results,
        "overall": verdict,
        "suggestions": suggestions,
        "agenda_alignment": agenda_alignment,
        "title_recommendation_notice": title_recommendation_notice,
        "title_recommendations": title_recommendations,
        "word_swaps": word_swaps,
        "consistency": consistency,
        "scope_overlaps": scope_overlaps,
        "calibration": calibration,
        "obj_duplicates": obj_duplicates,
    }
