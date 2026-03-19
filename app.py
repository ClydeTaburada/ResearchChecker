"""
app.py — Main Flask application
AI-Driven NLP Framework for Semantic Similarity Detection
"""

import sys
import os

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.dirname(__file__))

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify,
)
from database.db import (
    init_db,
    get_all_research,
    get_research_by_id,
    add_research,
    update_research,
    delete_research,
    get_user,
    get_all_users,
    get_user_by_id,
    add_user,
    delete_user,
    update_user_password,
    get_all_dept_objects,
    get_dept_by_id,
    get_all_programs,
    get_program_by_id,
    add_department,
    update_department,
    delete_department,
    add_program,
    update_program,
    delete_program,
)
from model.similarity import analyze

app = Flask(__name__)
app.secret_key = "nlp_similarity_secret_key_2024"

# Initialise the database when the app starts
with app.app_context():
    init_db()


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def login_required(roles=None):
    """Decorator-free guard — call at the top of each protected view."""
    pass  # Implemented inline for clarity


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


# ------------------------------------------------------------------ #
# Auth routes
# ------------------------------------------------------------------ #

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = get_user(username)
        if user and user["password"] == password:
            session["user"] = {
                "id": user["id"],
                "username": user["username"],
                "role": user["role"],
                "department_id": user["department_id"],
                "department_name": user.get("department_name") or "",
                "program_id": user["program_id"],
                "program_name": user.get("program_name") or "",
            }
            flash(f"Welcome, {username}! Logged in as {user['role'].title()}.", "success")
            if user["role"] in ("admin", "dept_admin"):
                return redirect(url_for("admin"))
            return redirect(url_for("index"))
        else:
            flash("Invalid username or password.", "danger")
    return render_template("login.html", departments=get_all_dept_objects())


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ------------------------------------------------------------------ #
# Main / Student / Panelist routes
# ------------------------------------------------------------------ #

@app.route("/")
def index():
    guard = require_login()
    if guard:
        return guard
    departments = get_all_dept_objects()
    user = current_user()
    programs = get_all_programs(user.get("department_id")) if user and user.get("department_id") else []
    return render_template("index.html", user=user, departments=departments, programs=programs)


@app.route("/analyze", methods=["POST"])
def analyze_route():
    guard = require_login()
    if guard:
        return guard

    user = current_user()
    proposed_title = request.form.get("title", "").strip()
    proposed_objectives = request.form.get("objectives", "").strip()
    proposed_scope = request.form.get("scope", "").strip()
    dept_id_str = request.form.get("department_id", "").strip()
    prog_id_str = request.form.get("program_id", "").strip()

    # Validate inputs
    if not proposed_title:
        flash("Title is required for analysis.", "danger")
        return redirect(url_for("index"))

    # Determine department/program for search
    if user["role"] == "admin":
        dept_id = int(dept_id_str) if dept_id_str else None
        prog_id = int(prog_id_str) if prog_id_str else None
    else:
        dept_id = user.get("department_id")
        prog_id = user.get("program_id")

    entries = get_all_research(dept_id=dept_id)

    dept_name = ""
    prog_name = ""
    if dept_id:
        dept = get_dept_by_id(dept_id)
        dept_name = dept["name"] if dept else ""
    if prog_id:
        prog = get_program_by_id(prog_id)
        prog_name = prog["name"] if prog else ""

    result = analyze(proposed_title, proposed_objectives, proposed_scope, entries,
                     dept_name=dept_name, prog_name=prog_name)

    return render_template(
        "results.html",
        user=user,
        result=result,
        department=dept_name,
        program=prog_name,
        departments=get_all_dept_objects(),
    )


# ------------------------------------------------------------------ #
# Admin routes
# ------------------------------------------------------------------ #

@app.route("/admin")
def admin():
    guard = require_role("admin", "dept_admin")
    if guard:
        return guard

    user = current_user()
    prog_id_str = request.args.get("program_id", "")
    active_tab = request.args.get("active_tab", "research")

    # dept_admin is locked to their own department; ignore URL dept param
    if user["role"] == "dept_admin":
        dept_id = user.get("department_id")
        active_tab = "research"  # dept_admin never sees other tabs
    else:
        dept_id_str = request.args.get("department_id", "")
        dept_id = int(dept_id_str) if dept_id_str else None

    prog_id = int(prog_id_str) if prog_id_str else None

    entries = get_all_research(dept_id=dept_id)
    departments = get_all_dept_objects()
    programs = get_all_programs(dept_id) if dept_id else []
    all_programs = get_all_programs()
    all_users = get_all_users() if user["role"] == "admin" else []

    return render_template(
        "admin.html",
        user=user,
        entries=entries,
        departments=departments,
        programs=programs,
        all_programs=all_programs,
        all_users=all_users,
        current_dept_id=dept_id,
        current_prog_id=prog_id,
        active_tab=active_tab,
    )


@app.route("/add", methods=["POST"])
def add():
    guard = require_role("admin", "dept_admin")
    if guard:
        return guard

    user = current_user()
    title = request.form.get("title", "").strip()
    objectives = request.form.get("objectives", "").strip()
    scope = request.form.get("scope", "").strip()
    year = request.form.get("year", "2025").strip()
    status = request.form.get("status", "Approved").strip()
    dept_id_str = request.form.get("department_id", "").strip()
    prog_id_str = request.form.get("program_id", "").strip()

    if not title or not objectives or not scope:
        flash("Title, Objectives, and Scope are required.", "danger")
        return redirect(url_for("admin"))

    try:
        year = int(year)
    except ValueError:
        flash("Year must be a valid number.", "danger")
        return redirect(url_for("admin"))

    # dept_admin is always locked to their own department
    if user["role"] == "dept_admin":
        dept_id = user.get("department_id")
    else:
        dept_id = int(dept_id_str) if dept_id_str else None
    prog_id = int(prog_id_str) if prog_id_str else None

    add_research(title, objectives, scope, year, status, dept_id, prog_id)
    flash("Research entry added successfully.", "success")
    return redirect(url_for("admin", department_id=dept_id or ""))


@app.route("/edit/<int:entry_id>", methods=["GET", "POST"])
def edit(entry_id):
    guard = require_role("admin", "dept_admin")
    if guard:
        return guard

    entry = get_research_by_id(entry_id)
    if not entry:
        flash("Entry not found.", "danger")
        return redirect(url_for("admin"))

    user = current_user()
    # dept_admin can only edit entries belonging to their department
    if user["role"] == "dept_admin" and entry.get("department_id") != user.get("department_id"):
        flash("Access denied. You can only edit entries in your department.", "danger")
        return redirect(url_for("admin"))

    departments = get_all_dept_objects()
    programs = get_all_programs(entry.get("department_id")) if entry.get("department_id") else []

    if request.method == "POST":
        title = request.form.get("title", "").strip()
        objectives = request.form.get("objectives", "").strip()
        scope = request.form.get("scope", "").strip()
        year = request.form.get("year", str(entry["year"])).strip()
        status = request.form.get("status", entry["status"]).strip()
        dept_id_str = request.form.get("department_id", "").strip()
        prog_id_str = request.form.get("program_id", "").strip()

        if not title or not objectives or not scope:
            flash("Title, Objectives, and Scope are required.", "danger")
            return render_template(
                "edit.html", entry=entry, user=user, departments=departments, programs=programs
            )

        try:
            year = int(year)
        except ValueError:
            flash("Year must be a valid number.", "danger")
            return render_template(
                "edit.html", entry=entry, user=user, departments=departments, programs=programs
            )

        dept_id = int(dept_id_str) if dept_id_str else None
        prog_id = int(prog_id_str) if prog_id_str else None

        update_research(entry_id, title, objectives, scope, year, status, dept_id, prog_id)
        flash("Research entry updated successfully.", "success")
        return redirect(url_for("admin", department_id=dept_id or ""))

    return render_template("edit.html", entry=entry, user=user, departments=departments, programs=programs)


@app.route("/delete/<int:entry_id>", methods=["POST"])
def delete(entry_id):
    guard = require_role("admin", "dept_admin")
    if guard:
        return guard

    entry = get_research_by_id(entry_id)
    if not entry:
        flash("Entry not found.", "danger")
        return redirect(url_for("admin"))

    user = current_user()
    # dept_admin can only delete entries belonging to their department
    if user["role"] == "dept_admin" and entry.get("department_id") != user.get("department_id"):
        flash("Access denied. You can only delete entries in your department.", "danger")
        return redirect(url_for("admin"))

    dept_id = entry.get("department_id")
    delete_research(entry_id)
    flash("Research entry deleted.", "success")
    return redirect(url_for("admin", department_id=dept_id or ""))


# ------------------------------------------------------------------ #
# Admin routes — Departments CRUD
# ------------------------------------------------------------------ #

@app.route("/departments/add", methods=["POST"])
def add_department_route():
    guard = require_role("admin")
    if guard:
        return guard
    name = request.form.get("name", "").strip()
    if not name:
        flash("Department name is required.", "danger")
    else:
        try:
            add_department(name)
            flash(f'Department "{name}" added.', "success")
        except Exception:
            flash("Department name already exists or invalid.", "danger")
    return redirect(url_for("admin", active_tab="departments"))


@app.route("/departments/edit/<int:dept_id>", methods=["POST"])
def edit_department_route(dept_id):
    guard = require_role("admin")
    if guard:
        return guard
    name = request.form.get("name", "").strip()
    if not name:
        flash("Department name is required.", "danger")
    else:
        try:
            update_department(dept_id, name)
            flash("Department updated.", "success")
        except Exception:
            flash("Update failed. Name may already exist.", "danger")
    return redirect(url_for("admin", active_tab="departments"))


@app.route("/departments/delete/<int:dept_id>", methods=["POST"])
def delete_department_route(dept_id):
    guard = require_role("admin")
    if guard:
        return guard
    try:
        delete_department(dept_id)
        flash("Department deleted.", "success")
    except Exception:
        flash("Delete failed.", "danger")
    return redirect(url_for("admin", active_tab="departments"))


# ------------------------------------------------------------------ #
# Admin routes — Programs CRUD
# ------------------------------------------------------------------ #

@app.route("/programs/add", methods=["POST"])
def add_program_route():
    guard = require_role("admin")
    if guard:
        return guard
    name = request.form.get("name", "").strip()
    dept_id_str = request.form.get("department_id", "").strip()
    if not name or not dept_id_str:
        flash("Program name and department are required.", "danger")
    else:
        try:
            add_program(name, int(dept_id_str))
            flash(f'Program "{name}" added.', "success")
        except Exception:
            flash("Program already exists or invalid.", "danger")
    return redirect(url_for("admin", active_tab="programs"))


@app.route("/programs/edit/<int:prog_id>", methods=["POST"])
def edit_program_route(prog_id):
    guard = require_role("admin")
    if guard:
        return guard
    name = request.form.get("name", "").strip()
    dept_id_str = request.form.get("department_id", "").strip()
    if not name or not dept_id_str:
        flash("Program name and department are required.", "danger")
    else:
        try:
            update_program(prog_id, name, int(dept_id_str))
            flash("Program updated.", "success")
        except Exception:
            flash("Update failed.", "danger")
    return redirect(url_for("admin", active_tab="programs"))


@app.route("/programs/delete/<int:prog_id>", methods=["POST"])
def delete_program_route(prog_id):
    guard = require_role("admin")
    if guard:
        return guard
    try:
        delete_program(prog_id)
        flash("Program deleted.", "success")
    except Exception:
        flash("Delete failed.", "danger")
    return redirect(url_for("admin", active_tab="programs"))


# ------------------------------------------------------------------ #
# Admin routes — Users (dept_admin accounts) CRUD
# ------------------------------------------------------------------ #

@app.route("/users/add", methods=["POST"])
def add_user_route():
    guard = require_role("admin")
    if guard:
        return guard
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()
    dept_id_str = request.form.get("department_id", "").strip()
    if not username or not password or not dept_id_str:
        flash("Username, password, and department are all required.", "danger")
        return redirect(url_for("admin", active_tab="users"))
    try:
        add_user(username, password, "dept_admin", int(dept_id_str), None)
        flash(f'Dept Admin "{username}" created successfully.', "success")
    except Exception:
        flash("Username already exists or invalid input.", "danger")
    return redirect(url_for("admin", active_tab="users"))


@app.route("/users/reset-password/<int:user_id>", methods=["POST"])
def reset_user_password(user_id):
    guard = require_role("admin")
    if guard:
        return guard
    new_password = request.form.get("password", "").strip()
    if not new_password:
        flash("New password is required.", "danger")
        return redirect(url_for("admin", active_tab="users"))
    target = get_user_by_id(user_id)
    if not target or target["role"] == "admin":
        flash("Cannot modify this account.", "danger")
        return redirect(url_for("admin", active_tab="users"))
    update_user_password(user_id, new_password)
    flash("Password updated.", "success")
    return redirect(url_for("admin", active_tab="users"))


@app.route("/users/delete/<int:user_id>", methods=["POST"])
def delete_user_route(user_id):
    guard = require_role("admin")
    if guard:
        return guard
    target = get_user_by_id(user_id)
    if not target or target["role"] == "admin":
        flash("Cannot delete this account.", "danger")
        return redirect(url_for("admin", active_tab="users"))
    delete_user(user_id)
    flash("User deleted.", "success")
    return redirect(url_for("admin", active_tab="users"))


# ------------------------------------------------------------------ #
# API — programs for dynamic dropdown
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# API endpoint (JSON output for integrations)
# ------------------------------------------------------------------ #

@app.route("/api/analyze", methods=["POST"])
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


# ------------------------------------------------------------------ #

if __name__ == "__main__":
    app.run(debug=True, port=5000)
