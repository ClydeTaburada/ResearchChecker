# -*- coding: utf-8 -*-
"""
NLP Similarity Module
Uses Sentence-BERT (all-MiniLM-L6-v2) and cosine similarity to compare research entries.
"""

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import hashlib
import datetime

# Load model once at module level for performance
_model = None

_CURRENT_YEAR: int = datetime.date.today().year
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


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # lazy import
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _get_cached_embedding(text: str) -> np.ndarray:
    """Return a cached SBERT embedding, computing it only on first call."""
    key = hashlib.md5((text or "").encode("utf-8")).hexdigest()
    if key not in _embedding_cache:
        _embedding_cache[key] = get_model().encode([text or ""], convert_to_numpy=True)[0]
    return _embedding_cache[key]


def build_text(title: str, objectives: str, scope: str) -> str:
    """Combine title, objectives, and scope into a single text string."""
    parts = [p.strip() for p in [title, objectives, scope] if p and p.strip()]
    return " | ".join(parts)


def compute_similarity(query_text: str, corpus_texts: list[str]) -> list[float]:
    """
    Compute cosine similarity between query_text and each text in corpus_texts.
    Returns a list of similarity scores (0.0 – 1.0). Uses embedding cache.
    """
    if not corpus_texts:
        return []
    q_emb = _get_cached_embedding(query_text)
    return [
        float(cosine_similarity([q_emb], [_get_cached_embedding(t)])[0][0])
        for t in corpus_texts
    ]


def compute_weighted_similarity(
    q_title: str,
    q_obj: str,
    q_scope: str,
    entries: list[dict],
) -> list[float]:
    """
    Field-weighted cosine similarity: title 50%, objectives 30%, scope 20%.
    Returns a list of blended similarity scores (0.0 – 1.0).
    """
    TITLE_W, OBJ_W, SCOPE_W = 0.50, 0.30, 0.20
    if not entries:
        return []
    q_t = _get_cached_embedding(q_title or "")
    q_o = _get_cached_embedding(q_obj or q_title or "")
    q_s = _get_cached_embedding(q_scope or q_title or "")
    scores = []
    for e in entries:
        e_t = _get_cached_embedding(e.get("title") or "")
        e_o = _get_cached_embedding(e.get("objectives") or e.get("title") or "")
        e_s = _get_cached_embedding(e.get("scope") or e.get("title") or "")
        scores.append(
            TITLE_W * float(cosine_similarity([q_t], [e_t])[0][0])
            + OBJ_W  * float(cosine_similarity([q_o], [e_o])[0][0])
            + SCOPE_W * float(cosine_similarity([q_s], [e_s])[0][0])
        )
    return scores


def _compute_field_scores(
    q_title: str,
    q_obj: str,
    q_scope: str,
    entries: list[dict],
) -> list[dict]:
    """
    Like compute_weighted_similarity but returns per-field breakdown.
    Each item: {score, title_sim, obj_sim, scope_sim} (all 0.0–1.0).
    """
    TITLE_W, OBJ_W, SCOPE_W = 0.50, 0.30, 0.20
    if not entries:
        return []
    q_t = _get_cached_embedding(q_title or "")
    q_o = _get_cached_embedding(q_obj or q_title or "")
    q_s = _get_cached_embedding(q_scope or q_title or "")
    results = []
    for e in entries:
        e_t = _get_cached_embedding(e.get("title") or "")
        e_o = _get_cached_embedding(e.get("objectives") or e.get("title") or "")
        e_s = _get_cached_embedding(e.get("scope") or e.get("title") or "")
        t_sim = float(cosine_similarity([q_t], [e_t])[0][0])
        o_sim = float(cosine_similarity([q_o], [e_o])[0][0])
        s_sim = float(cosine_similarity([q_s], [e_s])[0][0])
        results.append({
            "score":     TITLE_W * t_sim + OBJ_W * o_sim + SCOPE_W * s_sim,
            "title_sim": t_sim,
            "obj_sim":   o_sim,
            "scope_sim": s_sim,
        })
    return results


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
    Falls back to semantic SBERT matching (threshold >= 0.40) for short queries.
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
                if sim >= 0.40:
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
    if pct >= 70:
        return "Significant similarity — revision recommended."
    if pct >= 50:
        return "Moderate overlap — consider further differentiation."
    if pct >= 30:
        return "Some thematic overlap — generally acceptable."
    return "Minimal overlap — proposal appears novel."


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
    elif pct >= 70:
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
    elif max_score >= 70:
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


def generate_title_recommendations(
    proposed_title: str,
    similar_titles: list[str],
    overall_color: str,
    dept_name: str = "",
    proposed_objectives: str = "",
    all_existing_titles: list[str] | None = None,
) -> list[dict]:
    """
    Generate 5 complete ready-to-use title suggestions when similarity is
    Duplicate or Highly Similar, grounded in the department's Research Agenda.
    Returns list[dict] where each dict has {title, reason}.
    Suggestions that already exist in the database are automatically excluded.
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
        (["predict", "forecast", "estimat"],         "Long Short-Term Memory (LSTM) Prediction",      "Predictive Modeling"),
        (["classif", "categoriz"],                   "Support Vector Machine (SVM) Classification",   "Classification Algorithm"),
        (["detect", "recognit", "identif"],          "YOLO Object Detection Model",                   "Pattern Recognition"),
        (["sentiment", "opinion mining", "emotion"], "Transformer-Based Sentiment Analysis",          "Lexicon-Based Sentiment Analysis"),
        (["recomm", "suggest", "personali"],         "Collaborative Filtering Algorithm",             "Rule-Based Recommendation Engine"),
        (["monitor", "real-time", "realtime"],       "Real-Time IoT Sensor Network",                  "Continuous Monitoring Framework"),
        (["robotic process", " rpa "],               "Robotic Process Automation (RPA)",              "Workflow Automation"),
        (["schedul", "timetabl"],                    "Genetic Algorithm Scheduling",                  "Constraint-Based Scheduling"),
        (["diagno", "progno", "medical image"],      "Deep Learning Diagnostic Model",                "Expert System Diagnosis"),
        ([" rfid", "asset track", "gps track"],      "RFID-Based Asset Tracking",                     "GPS Tracking System"),
        (["chatbot", "virtual assistant"],           "Natural Language Processing (NLP) Chatbot",     "Conversational AI System"),
        (["image classif", "visual detect", "camera"], "Convolutional Neural Network (CNN)",          "Computer Vision Analysis"),
        (["mobile app", " android", " ios "],        "Cross-Platform Mobile Application",             "Mobile-Based Information System"),
        (["web app", "online portal", " portal "],   "Progressive Web Application (PWA)",             "Web-Based Information System"),
        (["enroll", "registr", "admiss"],            "Automated Student Information System",          "Enrollment Management System"),
        (["inventory", " stock ", "warehouse"],      "RFID-Based Inventory Management System",        "Barcode-Enabled Inventory System"),
        (["payroll", " salary ", "compensation"],    "Automated Payroll Processing System",           "Computerized Payroll System"),
    ]
    dept_method_defaults = {
        "CICT": "Machine Learning with Neural Networks",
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
    scope_map = [
        ("student",      "for Undergraduate Students"),
        ("teacher",      "for Public School Teachers"),
        ("employee",     "for Government Employees"),
        ("patient",      "for Outpatient Clinics"),
        ("farmer",       "for Smallholder Farmers in Negros Occidental"),
        ("hospital",     "in Hospital Settings"),
        ("elementary",   "in Public Elementary Schools"),
        ("barangay",     "in Barangay-Level Communities"),
        ("sme",          "for Small and Medium Enterprises"),
        ("business",     "for Micro-Enterprises in Negros Occidental"),
        ("hotel",        "in Boutique Hotels"),
        ("tourist",      "in Heritage Tourism Sites of Negros Occidental"),
        ("crime",        "in Urban Communities of Bacolod City"),
        ("police",       "in Municipal Police Stations"),
        ("graduate",     "for Graduate Students"),
        ("senior high",  "for Senior High School Students"),
    ]
    # ── Detect primary scope from input, then fan out to 4 different sectors ─
    # Each of the 5 candidates must target a DIFFERENT population/industry.
    # Candidate 0 uses the detected scope; candidates 1-4 pull from a diverse
    # cross-sector pool that is guaranteed to differ from each other and from
    # the detected scope.
    _cross_sector_pool = [
        "in Higher Education Institutions",
        "for Government and Public Sector Organizations",
        "in the Healthcare and Allied Medical Industry",
        "for Business Enterprises and Corporate Settings",
        "in Community-Based and Non-Profit Organizations",
        "for Small and Medium Enterprises",
        "in K-12 and Basic Education Institutions",
        "in Local Government Units",
        "for Information Technology and Software Practitioners",
        "in Manufacturing and Industrial Settings",
        "in the Retail and Service Industry",
        "for Law Enforcement and Public Safety Agencies",
        "in Agricultural and Rural Development Settings",
        "for Hospitality and Tourism Establishments",
        "in Transportation and Logistics Organizations",
    ]
    scope_suffix = None
    for hint, suffix in scope_map:
        if hint in combined_input:
            scope_suffix = suffix
            break
    if not scope_suffix:
        scope_suffix = {
            "CICT": "in Higher Education Institutions",
            "CBMA": "for Small and Medium Enterprises",
            "CCJE": "in Local Government and Law Enforcement Settings",
            "CED":  "in K-12 and Basic Education Institutions",
            "CoE":  "in Engineering and Infrastructure Settings",
            "CHTM": "for Hospitality and Tourism Establishments",
            "CAS":  "in Community-Based Settings",
        }.get(dept_abbr, "in Higher Education Institutions")
    # Build scope_variants: slot 0 = detected/default scope, slots 1-4 = distinct sectors
    _other_scopes = [s for s in _cross_sector_pool if s.lower() != scope_suffix.lower()]
    scope_variants = [scope_suffix] + _other_scopes[:4]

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
        "system", "application", "platform", "tool", "framework", "model",
        "management", "monitoring", "tracking", "information", "automated",
        "smart", "online", "web", "mobile", "digital", "integrated",
        "computerized", "electronic", "advanced", "based", "using",
        "approach", "study", "analysis", "design", "development",
    }

    def _is_generic_word(w):
        wl = w.lower()
        if wl in generic_nouns or wl in stop:
            return True
        # Decompose hyphenated compounds like "Web-Based", "Cloud-Based":
        # filter only if ALL parts are generic/short (e.g. web+based → both generic)
        parts = wl.split('-')
        if len(parts) > 1:
            return all(p in generic_nouns or p in stop or len(p) <= 2 for p in parts)
        return False

    content_words = [
        w for w in proposed_title.split()
        if w.lower() not in stop and len(w) > 3
    ]
    topic_words = [w for w in content_words if not _is_generic_word(w)]
    topic = " ".join(topic_words[:3]) if topic_words else " ".join(content_words[:3])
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

    # ── 5 structurally distinct titles — each a different research angle ─
    # scope_variants[0..4] ensures every suggestion targets a different audience
    candidates = [
        {
            "title": f"{_art(inferred_method)} {inferred_method} Approach to {topic.title()} {scope_variants[0]}",
            "reason": (
                f"Leads with the method ({inferred_method}) rather than the system name — "
                "reframes from 'building a system' to 'applying a technique', which "
                "examiners treat as a distinct and separate study."
            ),
        },
        {
            "title": f"Predictive {topic.title()} Analytics Using {inferred_method} {scope_variants[1]}",
            "reason": (
                "Shifts the angle from operational (monitoring/tracking) to analytical "
                "(discovering patterns and predicting outcomes) — clearly different from "
                "any existing management or tracking system in the database."
            ),
        },
        {
            "title": (
                f"{pivot_kw.title()}-Enhanced {topic.title()} {sn[2]} {scope_variants[2]}"
                if pivot_kw else
                f"{_art(modifier)} {modifier} {topic.title()} {sn[2]} Using {inferred_method} {scope_variants[2]}"
            ),
            "reason": (
                (
                    f"Introduces '{pivot_kw}' — a {dept_abbr} Research Agenda topic "
                    "not yet covered by any similar entry — making the study genuinely "
                    "novel while staying within the same subject domain."
                )
                if pivot_kw else
                (
                    f"Applies the '{modifier}' academic lens to the core topic with an "
                    "explicit method, positioning the work as an advancement over existing studies."
                )
            ),
        },
        {
            "title": (
                f"An Intelligent Decision Support {sn[0]} for "
                f"{topic.title()} Management {scope_variants[3]}"
            ),
            "reason": (
                "Reframes the research as a decision-support tool — broadening academic "
                "impact while keeping the same domain. Structurally distinct from any "
                "monitoring, enrollment, or tracking system in the database."
            ),
        },
        {
            "title": f"{_art(modifier)} {modifier} {inferred_method}-Based {topic.title()} {sn[4]} {scope_variants[4]}",
            "reason": (
                f"Uses '{modifier}' as an academic qualifier with the methodology as a "
                "compound adjective — signals both novelty and technical depth in a "
                "title structure not present in any existing similar entry."
            ),
        },
    ]

    # ── SBERT-guided re-ranking: surface suggestions most distinct from ─
    # existing similar titles. Uses the same semantic model already loaded
    # so there is no extra cost. Candidates with the lowest avg similarity
    # to the top-3 similar titles are ranked first (most novel first).
    if similar_titles:
        try:
            _m        = get_model()
            cand_texts = [c["title"] for c in candidates]
            ref_texts  = similar_titles[:3]
            all_enc    = _m.encode(cand_texts + ref_texts, convert_to_numpy=True)
            cand_enc   = all_enc[:len(cand_texts)]
            ref_enc    = all_enc[len(cand_texts):]
            sims       = cosine_similarity(cand_enc, ref_enc).mean(axis=1)
            # Ascending sort: most semantically distinct candidate goes first
            candidates = [c for c, _ in sorted(
                zip(candidates, sims), key=lambda x: x[1]
            )]
        except Exception:
            pass  # fall back to template order if model unavailable

    # Remove any suggestion that already exists in the database
    recs = [
        c for c in candidates
        if c["title"].strip().lower() not in existing_normalized
    ]

    return recs[:5]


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
    scores = compute_weighted_similarity(
        proposed_title, proposed_objectives, proposed_scope, rejected_entries
    )
    if not scores:
        return _no_data
    max_idx = int(np.argmax(scores))
    risk_pct = round(float(scores[max_idx]) * 100, 1)
    top_match = rejected_entries[max_idx]["title"]
    if risk_pct >= 70:
        label, color = "High Risk", "danger"
        message = (
            f"Very similar to a previously rejected title ({risk_pct}% match). "
            "Panelists are likely to reject this again — significant revision recommended."
        )
    elif risk_pct >= 40:
        label, color = "Moderate Risk", "warning"
        message = (
            f"Some resemblance to a rejected proposal ({risk_pct}% match). "
            "Consider revising your title to better differentiate your study."
        )
    else:
        label, color = "Low Risk", "success"
        message = (
            f"Doesn't strongly resemble any rejected title ({risk_pct}% max match). "
            "Your title appears clear of prior panel rejections."
        )
    return {
        "risk_pct": risk_pct,
        "label": label,
        "color": color,
        "message": message,
        "top_match": top_match,
    }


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

    results = []
    for entry, detail in zip(entries, detailed):
        score = detail["score"]
        # Reduce weight for rejected titles — they still contribute, but less
        if entry.get("status") == "Rejected":
            score *= 0.70
        # Apply recency decay for older studies
        score = _apply_recency_decay(score, entry.get("year") or _CURRENT_YEAR)
        verdict = classify_verdict(score)

        def _pct(v):
            return round(v * 100, 1) if v is not None else None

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
    title_recommendations = generate_title_recommendations(
        proposed_title, top_similar_titles, verdict["color"], dept_name,
        proposed_objectives, all_existing_titles,
    )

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
        "title_recommendations": title_recommendations,
    }
