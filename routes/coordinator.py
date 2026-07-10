"""
routes/coordinator.py — Coordinator routes: dashboard, groups, sections.
"""

import json as _json
from datetime import date as _date

from flask import request, redirect, url_for, flash, render_template

from database.db import (
    get_groups_by_dept, add_group_user, update_group,
    batch_count_submissions, batch_get_group_panelists,
    get_sections_by_dept, add_section, delete_section, get_section_by_id,
    get_all_programs, get_all_research,
    get_research_by_dept_with_submitter,
    get_coordinator_programs,
    get_panelists_by_dept, assign_group_panelists,
    get_user_by_id, delete_user, update_user_password,
    get_dept_by_id, get_program_by_id,
    get_submissions_by_group,
    set_research_status,
    log_activity,
)
from routes.helpers import current_user, require_role


def _attach_group_workflow_stats(groups: list[dict]):
    for group in groups:
        submissions = [
            submission for submission in get_submissions_by_group(group["id"])
            if submission.get("status") != "Draft"
        ]
        review_count = sum(1 for submission in submissions if submission.get("status") == "Under Review")
        approved_count = sum(1 for submission in submissions if submission.get("status") == "Approved")
        rejected_count = sum(1 for submission in submissions if submission.get("status") == "Rejected")
        proposal_count = len(submissions)
        done_count = approved_count + rejected_count

        if review_count > 0:
            workflow_stage = "review"
        elif proposal_count > 0 and done_count == proposal_count:
            workflow_stage = "done"
        else:
            workflow_stage = "waiting"

        group["display_name"] = group.get("group_name") or group.get("username") or "Unnamed Group"
        group["review_count"] = review_count
        group["approved_count"] = approved_count
        group["rejected_count"] = rejected_count
        group["done_count"] = done_count
        group["proposal_count"] = proposal_count
        group["workflow_stage"] = workflow_stage

    groups.sort(
        key=lambda group: (
            group.get("section_id") is None,
            group.get("section_id") or 0,
            0 if group.get("workflow_stage") == "review" else 1 if group.get("workflow_stage") == "waiting" else 2,
            (group.get("display_name") or "").lower(),
        )
    )


def register_coordinator_routes(app):

    @app.route("/coordinator")
    def coordinator_dashboard():
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        dept_id = user["department_id"]
        active_tab = request.args.get("active_tab", "groups")

        coord_progs = get_coordinator_programs(user["id"])
        program_ids = [p["id"] for p in coord_progs] if coord_progs else None

        groups = get_groups_by_dept(dept_id, program_ids)
        sections = get_sections_by_dept(dept_id)
        research = [r for r in get_research_by_dept_with_submitter(dept_id)
                    if r.get("status") != "Draft"]
        programs = get_all_programs(dept_id)
        panelists = get_panelists_by_dept(dept_id)

        group_ids = [g["id"] for g in groups]
        sub_counts = batch_count_submissions(group_ids)
        panel_map = batch_get_group_panelists(group_ids)
        for g in groups:
            g["sub_count"] = sub_counts.get(g["id"], 0)
            g["panelists"] = panel_map.get(g["id"], [])
        _attach_group_workflow_stats(groups)

        return render_template(
            "coordinator.html",
            user=user,
            groups=groups,
            sections=sections,
            research=research,
            programs=programs,
            panelists=panelists,
            active_tab=active_tab,
            coord_programs=coord_progs,
        )

    @app.route("/coordinator/groups/add", methods=["POST"])
    def coordinator_add_group():
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        dept_id = user["department_id"]

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        prog_id_str = request.form.get("program_id", "").strip()
        group_name = request.form.get("group_name", "").strip()
        team_leader = request.form.get("team_leader", "").strip()
        raw_members = request.form.get("members", "").strip()
        members_list = [m.strip() for m in raw_members.split(",") if m.strip()]
        adviser = request.form.get("adviser", "").strip()
        year_str = request.form.get("year", "").strip()
        year = int(year_str) if year_str.isdigit() else None
        sect_str = request.form.get("section_id", "").strip()
        section_id = int(sect_str) if sect_str.isdigit() else None

        if not username or not password or not group_name or not team_leader:
            flash("Username, password, group name, and team leader are required.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))

        try:
            add_group_user(
                username, password, dept_id,
                int(prog_id_str) if prog_id_str else None,
                group_name, team_leader,
                _json.dumps(members_list), adviser, year, section_id,
            )
            flash(f'Group account "{username}" created.', "success")
        except Exception:
            flash("Username already exists or invalid input.", "danger")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/groups/edit/<int:group_id>", methods=["POST"])
    def coordinator_edit_group(group_id):
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        target = get_user_by_id(group_id)
        if not target or target["role"] != "student" or target["department_id"] != user["department_id"]:
            flash("Group not found or access denied.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))

        username = request.form.get("username", "").strip()
        prog_id_str = request.form.get("program_id", "").strip()
        group_name = request.form.get("group_name", "").strip()
        team_leader = request.form.get("team_leader", "").strip()
        raw_members = request.form.get("members", "").strip()
        members_list = [m.strip() for m in raw_members.split(",") if m.strip()]
        adviser = request.form.get("adviser", "").strip()
        sect_str = request.form.get("section_id", "").strip()
        section_id = int(sect_str) if sect_str.isdigit() else None
        if section_id:
            sec = get_section_by_id(section_id)
            year = sec["year"] if sec else target.get("year")
        else:
            year = target.get("year")

        try:
            update_group(
                group_id, username,
                int(prog_id_str) if prog_id_str else None,
                group_name, team_leader,
                _json.dumps(members_list), adviser, year, section_id,
            )
            flash("Group updated.", "success")
        except Exception:
            flash("Update failed. Username may already be taken.", "danger")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/sections/add", methods=["POST"])
    def coordinator_add_section():
        guard = require_role("coordinator")
        if guard:
            return guard
        user = current_user()
        dept_id = user["department_id"]
        name = request.form.get("name", "").strip()
        year_str = request.form.get("year", "").strip()
        year = int(year_str) if year_str.isdigit() else None
        if not name or not year:
            flash("Section name and year are required.", "danger")
        else:
            add_section(name, year, dept_id)
            flash(f'Section "{name}" ({year}) created.', "success")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/sections/delete/<int:section_id>", methods=["POST"])
    def coordinator_delete_section(section_id):
        guard = require_role("coordinator")
        if guard:
            return guard
        user = current_user()
        dept_id = user["department_id"]
        sec = get_section_by_id(section_id)
        if not sec or sec["department_id"] != dept_id:
            flash("Section not found or access denied.", "danger")
        else:
            delete_section(section_id, dept_id)
            flash("Section deleted. Groups in it are now unassigned.", "success")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/groups/delete/<int:group_id>", methods=["POST"])
    def coordinator_delete_group(group_id):
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        target = get_user_by_id(group_id)
        if not target or target["role"] != "student" or target["department_id"] != user["department_id"]:
            flash("Group not found or access denied.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))

        delete_user(group_id)
        flash("Group account deleted.", "success")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/groups/reset-password/<int:group_id>", methods=["POST"])
    def coordinator_reset_group_password(group_id):
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        target = get_user_by_id(group_id)
        if not target or target["role"] != "student" or target["department_id"] != user["department_id"]:
            flash("Group not found or access denied.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))

        new_pw = request.form.get("password", "").strip()
        if not new_pw:
            flash("Password is required.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))
        update_user_password(group_id, new_pw)
        flash("Password reset successfully.", "success")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/groups/assign-panelists/<int:group_id>", methods=["POST"])
    def coordinator_assign_panelists(group_id):
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        target = get_user_by_id(group_id)
        if not target or target["role"] != "student" or target["department_id"] != user["department_id"]:
            flash("Group not found or access denied.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))

        chairman_id_str = request.form.get("chairman_id", "").strip()
        member_ids = [int(v) for v in request.form.getlist("member_ids") if v.strip().isdigit()]
        chairman_id = int(chairman_id_str) if chairman_id_str.isdigit() else None

        assign_group_panelists(group_id, chairman_id, member_ids)
        flash("Panel assigned successfully.", "success")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    @app.route("/coordinator/research/approve/<int:entry_id>", methods=["POST"])
    def coordinator_approve(entry_id):
        guard = require_role("coordinator")
        if guard:
            return guard
        flash("Coordinators cannot approve proposals. Only panelists can approve.", "warning")
        return redirect(url_for("coordinator_dashboard", active_tab="submissions"))

    @app.route("/coordinator/research/reject/<int:entry_id>", methods=["POST"])
    def coordinator_reject(entry_id):
        guard = require_role("coordinator")
        if guard:
            return guard
        flash("Coordinators cannot reject proposals. Only panelists can reject.", "warning")
        return redirect(url_for("coordinator_dashboard", active_tab="submissions"))

    @app.route("/coordinator/groups/view/<int:group_id>")
    def coordinator_group_view(group_id):
        guard = require_role("coordinator")
        if guard:
            return guard

        user = current_user()
        target = get_user_by_id(group_id)
        if not target or target["role"] != "student" or target["department_id"] != user["department_id"]:
            flash("Group not found or access denied.", "danger")
            return redirect(url_for("coordinator_dashboard", active_tab="groups"))

        group = dict(target)
        prog = get_program_by_id(group["program_id"]) if group.get("program_id") else None
        dept = get_dept_by_id(group["department_id"]) if group.get("department_id") else None
        group["program_name"] = prog["name"] if prog else ""
        group["department_name"] = dept["name"] if dept else ""
        submissions = get_submissions_by_group(group_id)

        from model.similarity import analyze as _analyze
        dept_name_str = dept["name"] if dept else ""
        group_sub_ids = {s["id"] for s in submissions}
        analysis_entries = [
            e for e in get_all_research(dept_id=group["department_id"])
            if e["id"] not in group_sub_ids and e.get("status") != "Draft"
        ]
        sim_reports = {}
        for s in submissions:
            sim_reports[s["id"]] = _analyze(
                s["title"],
                s.get("objectives") or "",
                s.get("scope") or "",
                analysis_entries,
                dept_name=dept_name_str,
            )

        return render_template(
            "panelist_group.html",
            user=user,
            group=group,
            submissions=submissions,
            sim_reports=sim_reports,
            read_only=True,
            back_url=url_for("coordinator_dashboard", active_tab="groups"),
            now=_date.today().strftime("%B %d, %Y"),
        )
