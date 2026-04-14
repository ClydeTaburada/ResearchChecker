"""
config.py — Centralised application configuration.
Reads from environment variables (or a .env file via python-dotenv).
"""

import os
import secrets
from datetime import timedelta

# Load .env file if python-dotenv is installed (optional dependency)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    PERMANENT_SESSION_LIFETIME = timedelta(
        hours=int(os.environ.get("SESSION_LIFETIME_HOURS", 2))
    )
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    WTF_CSRF_TIME_LIMIT = int(os.environ.get("WTF_CSRF_TIME_LIMIT", 3600))

    # Database
    DATABASE_PATH = os.environ.get(
        "DATABASE_PATH",
        os.path.join(os.path.dirname(__file__), "database", "db.sqlite"),
    )

    # Avatar uploads
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER",
        os.path.join(os.path.dirname(__file__), "static", "uploads", "avatars"),
    )
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 2 * 1024 * 1024))
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

    # Rate-limiting defaults (used in route decorators)
    LOGIN_RATE_LIMIT = os.environ.get("LOGIN_RATE_LIMIT", "10 per minute")
    FORGOT_RATE_LIMIT = os.environ.get("FORGOT_RATE_LIMIT", "5 per hour")
    QUICK_SIM_RATE_LIMIT = os.environ.get("QUICK_SIM_RATE_LIMIT", "30 per minute")
    WORD_MATCH_RATE_LIMIT = os.environ.get("WORD_MATCH_RATE_LIMIT", "20 per minute")
