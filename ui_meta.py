"""Shared display and workflow metadata for templates and routes."""

PROGRAM_ABBREVIATIONS = {
    "Bachelor of Science in Information Technology": "BSIT",
    "Bachelor of Science in Computer Science": "BSCS",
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