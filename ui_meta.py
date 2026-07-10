"""Shared display and workflow metadata for templates and routes."""

PROGRAM_ABBREVIATIONS = {
    "Bachelor of Science in Information Technology": "BSIT",
    "Bachelor of Science in Computer Science": "BSCS",
}

STUDENT_REVISION_NOTES_PREFIX = "[Student revision notes]"

PROPOSAL_SECTION_LABELS = {
    "research_agenda": "Research Agenda",
    "research_gap": "Research Gap",
    "overview": "Overview of the Current State of the Technology",
    "purpose_statement": "Purpose Statement",
    "supporting_theories": "Supporting Theories",
    "supporting_literature": "Supporting Literature",
    "supporting_systems": "Supporting Systems / Studies",
    "references_text": "References",
    "objectives": "Objectives",
    "benefits": "Benefits / Significance of the Study",
    "scope": "Scope",
    "limitations": "Limitations",
    "target_users": "Target Users",
    "sdgs": "UN's Sustainable Development Goals (SDGs)",
    "contribution": "How the Research Contributes to the Field",
}

STATUS_DRAFT = "Draft"
STATUS_UNDER_REVIEW = "Under Review"
STATUS_APPROVED = "Approved"
STATUS_REJECTED = "Rejected"

STATUS_METADATA = {
    STATUS_DRAFT: {
        "label": STATUS_DRAFT,
        "icon": "bi-pencil-fill",
        "badge_class": "bg-secondary",
        "pill_class": "rounded-pill bg-secondary",
        "accent_class": "secondary",
        "summary_color": "#6c757d",
    },
    STATUS_UNDER_REVIEW: {
        "label": STATUS_UNDER_REVIEW,
        "icon": "bi-hourglass-split",
        "badge_class": "bg-warning text-dark",
        "pill_class": "rounded-pill bg-warning text-dark",
        "accent_class": "warning",
        "summary_color": "var(--rc-accent-deep)",
    },
    STATUS_APPROVED: {
        "label": STATUS_APPROVED,
        "icon": "bi-check-circle-fill",
        "badge_class": "bg-success",
        "pill_class": "rounded-pill bg-success",
        "accent_class": "success",
        "summary_color": "#198754",
    },
    STATUS_REJECTED: {
        "label": STATUS_REJECTED,
        "icon": "bi-x-circle-fill",
        "badge_class": "bg-danger",
        "pill_class": "rounded-pill bg-danger",
        "accent_class": "danger",
        "summary_color": "#dc3545",
    },
}


def normalize_program_name(value):
    if not value:
        return ""
    return " ".join(str(value).split())


def abbreviate_program_name(value):
    normalized = normalize_program_name(value)
    return PROGRAM_ABBREVIATIONS.get(normalized, normalized)


def get_program_badge_class(value):
    abbreviated = abbreviate_program_name(value)
    if abbreviated == "BSIT":
        return "program-pill-bsit"
    if abbreviated == "BSCS":
        return "program-pill-bscs"
    return "program-pill-default"


def normalize_status(value):
    if not value:
        return STATUS_DRAFT
    return " ".join(str(value).split())


def normalize_proposal_section_key(value):
    if not value:
        return None
    normalized = "_".join(str(value).strip().lower().split())
    return normalized if normalized in PROPOSAL_SECTION_LABELS else None


def get_proposal_section_label(value):
    normalized = normalize_proposal_section_key(value)
    if not normalized:
        return None
    return PROPOSAL_SECTION_LABELS[normalized]


def split_proposal_comment(value):
    text = (value or "").strip()
    if not text:
        return {
            "label": "Comments",
            "body": "",
            "source": None,
        }

    if text.startswith(STUDENT_REVISION_NOTES_PREFIX):
        body = text[len(STUDENT_REVISION_NOTES_PREFIX):].strip(" :-")
        return {
            "label": "Comments from the Group",
            "body": body or text,
            "source": "group",
        }

    return {
        "label": "Panel Decision Notes",
        "body": text,
        "source": "panel",
    }


def get_status_meta(value):
    normalized = normalize_status(value)
    return {
        "key": normalized,
        **STATUS_METADATA.get(
            normalized,
            {
                "label": normalized,
                "icon": "bi-info-circle-fill",
                "badge_class": "bg-secondary",
                "pill_class": "rounded-pill bg-secondary",
                "accent_class": "secondary",
                "summary_color": "#6c757d",
            },
        ),
    }