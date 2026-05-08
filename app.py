"""
app.py — Application factory and entry point.
AI-Driven NLP Framework for Semantic Similarity Detection
"""

import sys
import os
import json as _json

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from config import Config
from database.db import init_db
from ui_meta import (
    abbreviate_program_name,
    get_program_badge_class,
    get_status_meta,
)

# ── Route modules ────────────────────────────────────────────────────
from routes.auth import register_auth_routes
from routes.profile import register_profile_routes
from routes.admin import register_admin_routes
from routes.student import register_student_routes
from routes.coordinator import register_coordinator_routes
from routes.panelist import register_panelist_routes
from routes.api import register_api_routes
from routes.shared import register_shared_routes


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Ensure avatar upload directory exists
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # ── Extensions ───────────────────────────────────────────────────
    csrf = CSRFProtect(app)
    limiter = Limiter(get_remote_address, app=app, default_limits=[])
    # Keep a strong reference so the limiter isn't garbage-collected
    app.limiter = limiter

    # ── Jinja2 custom filters ────────────────────────────────────────
    @app.template_filter("from_json")
    def from_json_filter(value):
        if not value:
            return []
        try:
            return _json.loads(value)
        except Exception:
            return []

    @app.template_filter("program_abbr")
    def program_abbr_filter(value):
        return abbreviate_program_name(value)

    @app.template_filter("program_badge_class")
    def program_badge_class_filter(value):
        return get_program_badge_class(value)

    @app.template_filter("status_meta")
    def status_meta_filter(value):
        return get_status_meta(value)

    # ── Database ─────────────────────────────────────────────────────
    with app.app_context():
        init_db()

    # ── Register all route modules ───────────────────────────────────
    register_auth_routes(app, limiter)
    register_profile_routes(app)
    register_admin_routes(app)
    register_student_routes(app)
    register_coordinator_routes(app)
    register_panelist_routes(app)
    register_api_routes(app, limiter)
    register_shared_routes(app)

    return app


# ── Entry point ──────────────────────────────────────────────────────
# Guard module-level app creation so tests can import create_app
# without triggering a production init_db().
if os.environ.get("FLASK_TESTING") != "1":
    app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=True)
