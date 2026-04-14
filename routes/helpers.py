"""
routes/helpers.py — Shared helpers used across all route modules.
"""

import os
from flask import session, flash, redirect, url_for
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def current_user():
    return session.get("user")


def require_login():
    if not session.get("user"):
        flash("Please log in to access this page.", "warning")
        return redirect(url_for("login"))
    return None


def require_role(*roles):
    user = session.get("user")
    if not user:
        flash("Please log in.", "warning")
        return redirect(url_for("login"))
    if user["role"] not in roles:
        flash("Access denied.", "danger")
        return redirect(url_for("index"))
    return None


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
