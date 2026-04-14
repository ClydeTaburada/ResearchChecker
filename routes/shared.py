"""
routes/shared.py — Cross-role routes: activity log, analytics, history.
"""

from flask import request, redirect, url_for, render_template

from database.db import (
    get_activity_log, get_analytics_summary, get_rejection_archive,
    get_checks_by_user, get_all_checks,
)
from routes.helpers import current_user, require_login, require_role


def register_shared_routes(app):

    @app.route("/activity-log")
    def activity_log():
        guard = require_role("admin", "dept_admin", "coordinator")
        if guard:
            return guard
        user = current_user()
        if user["role"] == "coordinator":
            dept_id = user["department_id"]
        elif user["role"] == "dept_admin":
            dept_id = user["department_id"]
        else:
            dept_id = None
        logs = get_activity_log(dept_id=dept_id, limit=300)
        return render_template("activity_log.html", user=user, logs=logs)

    @app.route("/analytics")
    def analytics():
        guard = require_role("admin", "dept_admin", "coordinator")
        if guard:
            return guard
        user = current_user()
        dept_id = user.get("department_id")
        summary = get_analytics_summary(dept_id=dept_id)
        archive = get_rejection_archive(dept_id=dept_id)
        return render_template("analytics.html", user=user, summary=summary, archive=archive)

    @app.route("/history")
    def history():
        guard = require_login()
        if guard:
            return guard
        user = current_user()
        if user["role"] in ("admin", "dept_admin"):
            checks = get_all_checks(limit=300)
        else:
            checks = get_checks_by_user(user["id"], limit=100)
        return render_template("history.html", user=user, checks=checks)
