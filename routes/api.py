"""
routes/api.py — JSON API endpoints.
"""

from flask import request, jsonify

from database.db import (
    get_all_research, get_all_programs,
    get_rejected_research,
)
from model.similarity import (
    analyze, quick_title_similarity, get_word_matches,
    cluster_topics, mine_rejection_reasons,
)
from routes.helpers import current_user, require_login


def register_api_routes(app, limiter):

    @app.route("/api/programs")
    def api_programs():
        guard = require_login()
        if guard:
            return jsonify({"error": "Unauthorized"}), 401
        dept_id_str = request.args.get("dept_id", "")
        if not dept_id_str:
            return jsonify([])
        try:
            dept_id = int(dept_id_str)
        except ValueError:
            return jsonify([])
        programs = get_all_programs(dept_id)
        return jsonify([{"id": p["id"], "name": p["name"]} for p in programs])

    @app.route("/api/analyze", methods=["POST"])
    @limiter.limit("10 per minute")
    def api_analyze():
        guard = require_login()
        if guard:
            return jsonify({"error": "Unauthorized"}), 401

        data = request.get_json(force=True)
        title = data.get("title", "")
        objectives = data.get("objectives", "")
        scope = data.get("scope", "")
        dept_id = data.get("department_id")
        prog_id = data.get("program_id")

        entries = get_all_research(
            dept_id=int(dept_id) if dept_id else None,
            prog_id=int(prog_id) if prog_id else None,
        )
        result = analyze(title, objectives, scope, entries)
        return jsonify(result)

    @app.route("/api/quick-similarity", methods=["POST"])
    @limiter.limit("30 per minute")
    def api_quick_similarity():
        guard = require_login()
        if guard:
            return jsonify({"error": "Unauthorized"}), 401

        data = request.get_json(force=True)
        title = (data.get("title") or "").strip()
        if not title or len(title) < 3:
            return jsonify({"score": 0, "top_match": "", "color": "success", "count_similar": 0})

        user = current_user()
        if user["role"] == "admin":
            dept_id = data.get("department_id")
        else:
            dept_id = user.get("department_id")

        entries = get_all_research(dept_id=int(dept_id) if dept_id else None)
        result = quick_title_similarity(title, entries)
        return jsonify(result)

    @app.route("/api/word-matches", methods=["POST"])
    @limiter.limit("20 per minute")
    def api_word_matches():
        guard = require_login()
        if guard:
            return jsonify({"error": "Unauthorized"}), 401

        data = request.get_json(force=True)
        title = (data.get("title") or "").strip()
        if not title:
            return jsonify([])

        user = current_user()
        if user["role"] == "admin":
            dept_id = data.get("department_id")
        else:
            dept_id = user.get("department_id")

        entries = get_all_research(dept_id=int(dept_id) if dept_id else None)
        matches = get_word_matches(title, entries, top_n=5)
        return jsonify(matches)

    @app.route("/api/taken-topics")
    def api_taken_topics():
        guard = require_login()
        if guard:
            return jsonify({"error": "Unauthorized"}), 401

        user = current_user()
        dept_id_str = request.args.get("dept_id", "")
        if user["role"] == "admin" and dept_id_str:
            dept_id = int(dept_id_str)
        else:
            dept_id = user.get("department_id")

        entries = get_all_research(dept_id=int(dept_id) if dept_id else None)
        if not entries:
            return jsonify({"clusters": [], "total": 0})

        clusters = cluster_topics(entries)
        return jsonify({"clusters": clusters, "total": len(entries)})

    @app.route("/api/rejection-patterns")
    def api_rejection_patterns():
        guard = require_login()
        if guard:
            return jsonify({"error": "Unauthorized"}), 401

        user = current_user()
        dept_id = user.get("department_id")
        rejected = get_rejected_research(dept_id)
        if not rejected:
            return jsonify({"patterns": [], "total": 0})

        patterns = mine_rejection_reasons(rejected)
        return jsonify({"patterns": patterns, "total": len(rejected)})
