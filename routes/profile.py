"""
routes/profile.py — Profile editing, avatar upload.
"""

import os
from flask import request, redirect, url_for, session, flash, render_template
from werkzeug.utils import secure_filename

from database.db import (
    get_user_by_id, get_user_by_email,
    update_user_profile, update_user_password, update_user_avatar,
)
from routes.helpers import current_user, require_login, allowed_file


def register_profile_routes(app):
    upload_folder = app.config["UPLOAD_FOLDER"]

    @app.route("/profile", methods=["GET", "POST"])
    def profile():
        guard = require_login()
        if guard:
            return guard
        user = current_user()
        db_user = get_user_by_id(user["id"])
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            new_password = request.form.get("new_password", "").strip()
            confirm = request.form.get("confirm_password", "").strip()
            if email:
                existing = get_user_by_email(email)
                if existing and existing["id"] != user["id"]:
                    flash("That email is already in use by another account.", "danger")
                    return render_template("profile.html", user=user, db_user=db_user)
            update_user_profile(user["id"], full_name, email)
            if new_password:
                if len(new_password) < 8:
                    flash("Password must be at least 8 characters.", "danger")
                    return render_template("profile.html", user=user, db_user=db_user)
                if new_password != confirm:
                    flash("Passwords do not match.", "danger")
                    return render_template("profile.html", user=user, db_user=db_user)
                update_user_password(user["id"], new_password)
            flash("Profile updated successfully.", "success")
            return redirect(url_for("profile"))
        return render_template("profile.html", user=user, db_user=db_user)

    @app.route("/profile/avatar", methods=["POST"])
    def upload_avatar():
        guard = require_login()
        if guard:
            return guard
        user = current_user()
        file = request.files.get("avatar")
        if not file or file.filename == "":
            flash("No file selected.", "danger")
            return redirect(url_for("profile"))
        if not allowed_file(file.filename):
            flash("Only PNG, JPG, JPEG, and WEBP images are allowed.", "danger")
            return redirect(url_for("profile"))
        ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
        filename = f"{user['id']}.{ext}"
        filepath = os.path.join(upload_folder, filename)
        file.save(filepath)
        update_user_avatar(user["id"], filename)
        if "user" in session:
            session["user"] = dict(session["user"])
            session["user"]["avatar"] = filename
        flash("Profile picture updated.", "success")
        return redirect(url_for("profile"))
