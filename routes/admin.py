"""
routes/admin.py — Admin & dept_admin routes: research/department/program/user CRUD.
"""

from flask import request, redirect, url_for, flash, render_template

from database.db import (
    get_all_research, get_research_by_id, add_research, update_research, delete_research,
    get_all_dept_objects, get_dept_by_id,
    get_all_programs, get_program_by_id,
    add_department, update_department, delete_department,
    add_program, update_program, delete_program,
    get_all_users, get_user_by_id,
    add_user, delete_user, update_user_password,
    get_coordinator_programs, set_coordinator_programs,
    batch_get_coordinator_programs,
)
from routes.helpers import current_user, require_role


def register_admin_routes(app):

    @app.route("/admin")
    def admin():
        guard = require_role("admin", "dept_admin")
        if guard:
            return guard

        user = current_user()
        prog_id_str = request.args.get("program_id", "")
        active_tab = request.args.get("active_tab", "research")

        if user["role"] == "dept_admin":
            dept_id = user.get("department_id")
            if active_tab not in ("research", "users"):
                active_tab = "research"
        else:
            dept_id_str = request.args.get("department_id", "")
            dept_id = int(dept_id_str) if dept_id_str else None

        prog_id = int(prog_id_str) if prog_id_str else None

        entries = get_all_research(dept_id=dept_id)
        departments = get_all_dept_objects()
        programs = get_all_programs(dept_id) if dept_id else []
        all_programs = get_all_programs()
        if user["role"] == "admin":
            all_users = get_all_users()
        elif user["role"] == "dept_admin":
            all_users = [u for u in get_all_users()
                         if u["role"] != "admin" and u["department_id"] == user.get("department_id")]
        else:
            all_users = []

        coord_ids = [u["id"] for u in all_users if u["role"] == "coordinator"]
        coord_programs_map = batch_get_coordinator_programs(coord_ids)

        return render_template(
            "admin.html",
            user=user,
            entries=entries,
            departments=departments,
            programs=programs,
            all_programs=all_programs,
            all_users=all_users,
            coord_programs_map=coord_programs_map,
            current_dept_id=dept_id,
            current_prog_id=prog_id,
            active_tab=active_tab,
        )

    @app.route("/admin/coordinator/<int:coord_id>/set-programs", methods=["POST"])
    def coordinator_set_programs(coord_id):
        guard = require_role("admin", "dept_admin")
        if guard:
            return guard
        user = current_user()
        target = get_user_by_id(coord_id)
        if not target or target["role"] != "coordinator":
            flash("Coordinator not found.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        if user["role"] == "dept_admin" and target["department_id"] != user["department_id"]:
            flash("Access denied.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        raw_ids = request.form.getlist("program_ids")
        program_ids = [int(x) for x in raw_ids if x.isdigit()]
        set_coordinator_programs(coord_id, program_ids)
        flash(f'Programs updated for {target["username"]}.', "success")
        return redirect(url_for("admin", active_tab="users"))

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
        if user["role"] == "dept_admin" and entry.get("department_id") != user.get("department_id"):
            flash("Access denied. You can only edit entries in your department.", "danger")
            return redirect(url_for("admin"))

        if user["role"] == "dept_admin":
            dept_id = user.get("department_id")
            departments = [get_dept_by_id(dept_id)] if dept_id else []
            programs = get_all_programs(dept_id) if dept_id else []
        else:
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

            if user["role"] == "dept_admin":
                dept_id = user.get("department_id")
            else:
                dept_id = int(dept_id_str) if dept_id_str else None
            prog_id = int(prog_id_str) if prog_id_str else None

            if prog_id is not None:
                program = get_program_by_id(prog_id)
                if not program or program["department_id"] != dept_id:
                    flash("Selected program does not belong to the chosen department.", "danger")
                    return render_template(
                        "edit.html", entry=entry, user=user, departments=departments, programs=programs
                    )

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
        if user["role"] == "dept_admin" and entry.get("department_id") != user.get("department_id"):
            flash("Access denied. You can only delete entries in your department.", "danger")
            return redirect(url_for("admin"))

        dept_id = entry.get("department_id")
        delete_research(entry_id)
        flash("Research entry deleted.", "success")
        return redirect(url_for("admin", department_id=dept_id or ""))

    # ── Departments CRUD ─────────────────────────────────────────────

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

    # ── Programs CRUD ────────────────────────────────────────────────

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

    # ── Users CRUD ───────────────────────────────────────────────────

    @app.route("/users/add", methods=["POST"])
    def add_user_route():
        guard = require_role("admin", "dept_admin")
        if guard:
            return guard

        current = current_user()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        dept_id_str = request.form.get("department_id", "").strip()
        role = request.form.get("role", "dept_admin").strip()

        if current["role"] == "dept_admin":
            if role not in ("coordinator", "panelist"):
                role = "coordinator"
            dept_id_str = str(current["department_id"])

        if role not in ("dept_admin", "coordinator", "panelist"):
            flash("Invalid role.", "danger")
            return redirect(url_for("admin", active_tab="users"))

        if not username or not password or not dept_id_str:
            flash("Username, password, and department are all required.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        try:
            add_user(username, password, role, int(dept_id_str), None)
            flash(f'"{username}" created successfully as {role.replace("_", " ").title()}.', "success")
        except Exception:
            flash("Username already exists or invalid input.", "danger")
        return redirect(url_for("admin", active_tab="users"))

    @app.route("/users/reset-password/<int:user_id>", methods=["POST"])
    def reset_user_password(user_id):
        guard = require_role("admin", "dept_admin")
        if guard:
            return guard
        current = current_user()
        new_password = request.form.get("password", "").strip()
        if not new_password:
            flash("New password is required.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        target = get_user_by_id(user_id)
        if not target or target["role"] == "admin":
            flash("Cannot modify this account.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        if current["role"] == "dept_admin" and target["department_id"] != current["department_id"]:
            flash("Access denied.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        update_user_password(user_id, new_password)
        flash("Password updated.", "success")
        return redirect(url_for("admin", active_tab="users"))

    @app.route("/users/delete/<int:user_id>", methods=["POST"])
    def delete_user_route(user_id):
        guard = require_role("admin", "dept_admin")
        if guard:
            return guard
        current = current_user()
        target = get_user_by_id(user_id)
        if not target or target["role"] == "admin":
            flash("Cannot delete this account.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        if current["role"] == "dept_admin" and target["department_id"] != current["department_id"]:
            flash("Access denied.", "danger")
            return redirect(url_for("admin", active_tab="users"))
        delete_user(user_id)
        flash("User deleted.", "success")
        return redirect(url_for("admin", active_tab="users"))
