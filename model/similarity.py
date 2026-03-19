# -*- coding: utf-8 -*-
"""
NLP Similarity Module
Uses Sentence-BERT (all-MiniLM-L6-v2) and cosine similarity to compare research entries.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load model once at module level for performance
_model = None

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
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def build_text(title: str, objectives: str, scope: str) -> str:
    """Combine title, objectives, and scope into a single text string."""
    parts = [p.strip() for p in [title, objectives, scope] if p and p.strip()]
    return " | ".join(parts)


def compute_similarity(query_text: str, corpus_texts: list[str]) -> list[float]:
    """
    Compute cosine similarity between query_text and each text in corpus_texts.
    Returns a list of similarity scores (0.0 – 1.0).
    """
    model = get_model()
    if not corpus_texts:
        return []
    all_texts = [query_text] + corpus_texts
    embeddings = model.encode(all_texts, convert_to_numpy=True)
    query_embedding = embeddings[0:1]
    corpus_embeddings = embeddings[1:]
    scores = cosine_similarity(query_embedding, corpus_embeddings)[0]
    return scores.tolist()


def _detect_dept_abbr(dept_name: str) -> str:
    """Extract abbreviation from 'CICT – College of ...' style names."""
    for sep in (" – ", " - "):
        if sep in dept_name:
            return dept_name.split(sep)[0].strip().upper()
    return dept_name.strip().upper()


def agenda_boost_score(score: float, query_text: str, dept_name: str) -> tuple[float, list[str]]:
    """
    Apply a score boost (+1% per matched keyword, capped at +5%) when the
    query aligns with the department's STI WNU Research Agenda.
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
    if not matched:
        return score, []
    boost = min(len(matched) * 0.01, 0.05)
    return min(score + boost, 1.0), matched


def classify_verdict(score: float) -> dict:
    """
    Classify a single similarity score into a verdict.
    Returns dict with label, color, icon.
    """
    pct = round(score * 100, 2)
    if pct >= 90:
        return {"score": pct, "label": "Duplicate", "icon": "❌", "color": "danger"}
    elif pct >= 70:
        return {"score": pct, "label": "Highly Similar", "icon": "⚠️", "color": "warning"}
    else:
        return {"score": pct, "label": "Acceptable", "icon": "✅", "color": "success"}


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
    Duplicate or Highly Similar, grounded in the STI WNU Research Agenda.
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
    dept_scope_defaults = {
        "CICT": "for BSCS and BSIT Students at STI West Negros University",
        "CBMA": "for Micro-Finance Institutions in Negros Occidental",
        "CCJE": "in Local Government Units of Bacolod City",
        "CED":  "for K-12 Teachers in DepEd Negros Occidental",
        "CoE":  "for Infrastructure Projects in Western Visayas",
        "CHTM": "for Beach Resort Establishments in Negros Occidental",
        "CAS":  "among Indigenous Communities in Western Visayas",
    }
    scope_suffix = None
    for hint, suffix in scope_map:
        if hint in combined_input:
            scope_suffix = suffix
            break
    if not scope_suffix:
        scope_suffix = dept_scope_defaults.get(dept_abbr, "in Higher Education Institutions")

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

    # ── Pivot agenda keyword not yet used ────────────────────────────────
    unused_novel = [
        k for k in agenda_kws
        if k not in combined_input and k not in combined_similar
    ]
    pivot_kw = unused_novel[0] if unused_novel else (agenda_kws[0] if agenda_kws else "")
    content_words = [
        w for w in proposed_title.split()
        if w.lower() not in stop and len(w) > 3
    ]
    core = " ".join(content_words[:4]) if content_words else proposed_title

    # ── Build 5 complete ready-to-use title suggestions ──────────────────
    candidates = [
        {
            "title": f"{proposed_title} Using {inferred_method}",
            "reason": (
                f"Names the methodology explicitly ({inferred_method}) — "
                "adds academic precision and distinguishes the work from existing generalized studies."
            ),
        },
        {
            "title": f"{proposed_title} {scope_suffix}",
            "reason": (
                "Narrows the target population and setting, reducing topical overlap "
                "with existing research covering the same subject broadly."
            ),
        },
        {
            "title": f"An {modifier} {proposed_title}",
            "reason": (
                f"The prefix '{modifier}' signals a specific academic contribution "
                "and highlights what makes this study different from existing work."
            ),
        },
        {
            "title": f"An {modifier} {proposed_title} Using {inferred_method}",
            "reason": (
                "Combines a differentiating academic modifier with an explicit methodology "
                "— the most direct way to distinguish from closely matching existing research."
            ),
        },
        {
            "title": (
                f"{pivot_kw.title()}-Based {core}"
                if pivot_kw
                else f"An {modifier} {proposed_title} {scope_suffix}"
            ),
            "reason": (
                (
                    f"Pivots the research focus to '{pivot_kw}' — a "
                    f"{dept_abbr} Research Agenda topic not yet covered by any similar "
                    "entry in the database, making this work genuinely novel."
                )
                if pivot_kw
                else (
                    "Combines all three differentiators (modifier, methodology, and scope) "
                    "to create the most uniquely positioned version of your title."
                )
            ),
        },
    ]

    # Remove any suggestion that already exists in the database
    recs = [
        c for c in candidates
        if c["title"].strip().lower() not in existing_normalized
    ]

    return recs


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
    corpus_texts = [build_text(e["title"], e["objectives"], e["scope"]) for e in entries]

    scores = compute_similarity(query_text, corpus_texts)

    results = []
    for entry, score in zip(entries, scores):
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
