"""
routes/auth.py — Authentication routes: login, logout, forgot/reset password.
"""

from flask import request, redirect, url_for, session, flash, render_template
from werkzeug.security import check_password_hash
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature
from datetime import timedelta, datetime, timezone

from database.db import (
    get_user, get_user_by_id, get_user_by_email,
    update_user_password, set_reset_token, clear_reset_token,
    get_all_dept_objects,
)


def _get_serializer(app):
    return URLSafeTimedSerializer(app.secret_key, salt="password-reset")


def register_auth_routes(app, limiter):

    @app.route("/login", methods=["GET", "POST"])
    @limiter.limit("10 per minute")
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "").strip()
            user = get_user(username)
            password_ok = False
            if user:
                stored = user["password"]
                if stored.startswith("pbkdf2:") or stored.startswith("scrypt:"):
                    password_ok = check_password_hash(stored, password)
                else:
                    password_ok = (stored == password)
                    if password_ok:
                        update_user_password(user["id"], password)
            if user and password_ok:
                session.permanent = True
                session["user"] = {
                    "id": user["id"],
                    "username": user["username"],
                    "role": user["role"],
                    "department_id": user["department_id"],
                    "department_name": user.get("department_name") or "",
                    "program_id": user["program_id"],
                    "program_name": user.get("program_name") or "",
                    "group_name": user.get("group_name") or "",
                    "team_leader": user.get("team_leader") or "",
                    "members": user.get("members") or "[]",
                    "adviser": user.get("adviser") or "",
                }
                flash(f"Welcome, {username}! Logged in as {user['role'].title()}.", "success")
                if user["role"] in ("admin", "dept_admin"):
                    return redirect(url_for("admin"))
                if user["role"] == "coordinator":
                    return redirect(url_for("coordinator_dashboard"))
                if user["role"] == "panelist":
                    return redirect(url_for("panelist_dashboard"))
                return redirect(url_for("index"))
            else:
                flash("Invalid username or password.", "danger")
        return render_template("login.html", departments=get_all_dept_objects())

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/forgot-password", methods=["GET", "POST"])
    @limiter.limit("5 per hour")
    def forgot_password():
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            user = get_user_by_email(email) if email else None
            flash(
                "If that email is registered, you will receive a reset link shortly.",
                "info",
            )
            if user:
                s = _get_serializer(app)
                token = s.dumps({"user_id": user["id"], "email": email})
                expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
                set_reset_token(user["id"], token, expires)
                reset_url = url_for("reset_password", token=token, _external=True)
                # TODO: send reset_url via email in production
                app.logger.info("Password reset requested for user %s", user["id"])
            return redirect(url_for("forgot_password"))
        return render_template("forgot_password.html")

    @app.route("/reset-password/<token>", methods=["GET", "POST"])
    def reset_password(token):
        s = _get_serializer(app)
        try:
            data = s.loads(token, max_age=3600)
        except SignatureExpired:
            flash("This reset link has expired. Please request a new one.", "danger")
            return redirect(url_for("forgot_password"))
        except BadSignature:
            flash("Invalid reset link.", "danger")
            return redirect(url_for("forgot_password"))

        user = get_user_by_id(data["user_id"])
        if not user or user.get("reset_token") != token:
            flash("This reset link has already been used or is invalid.", "danger")
            return redirect(url_for("forgot_password"))

        if request.method == "POST":
            new_password = request.form.get("password", "").strip()
            confirm = request.form.get("confirm_password", "").strip()
            if len(new_password) < 8:
                flash("Password must be at least 8 characters.", "danger")
                return render_template("reset_password.html", token=token)
            if new_password != confirm:
                flash("Passwords do not match.", "danger")
                return render_template("reset_password.html", token=token)
            update_user_password(user["id"], new_password)
            clear_reset_token(user["id"])
            flash("Your password has been reset. Please log in.", "success")
            return redirect(url_for("login"))

        return render_template("reset_password.html", token=token)
