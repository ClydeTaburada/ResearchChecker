"""
routes/panelist.py — Panelist routes: dashboard, group view, approve/reject.
"""

import json as _json

from flask import request, redirect, url_for, flash, render_template

from database.db import (
    get_research_by_id, get_research_by_dept_with_submitter,
    get_dept_by_id, get_program_by_id, get_user_by_id,
    get_assigned_groups_for_panelist, get_group_panelists,
    get_submissions_by_group, get_pending_count_by_group,
    get_all_research,
    set_research_status, set_rejection_reason,
    update_proposal_comment, get_proposal_messages,
    get_approved_proposal_by_group,
    log_activity,
)
from routes.helpers import current_user, require_login, require_role


def register_panelist_routes(app):

    @app.route("/panelist")
    def panelist_dashboard():
        guard = require_role("panelist")
        if guard:
            return guard

        user = current_user()
        dept_id = user["department_id"]
        active_tab = request.args.get("active_tab", "groups")

        research = [r for r in get_research_by_dept_with_submitter(dept_id)
                    if r.get("status") != "Draft"]
        dept = get_dept_by_id(dept_id) if dept_id else None
        dept_name = dept["name"] if dept else ""
        assigned_groups = get_assigned_groups_for_panelist(user["id"])

        for g in assigned_groups:
            g["pending_count"] = get_pending_count_by_group(g["id"])

        return render_template(
            "panelist.html",
            user=user,
            research=research,
            dept_name=dept_name,
            active_tab=active_tab,
            assigned_groups=assigned_groups,
        )

    @app.route("/print/approval-sheet/<int:group_id>")
    def print_approval_sheet(group_id):
        guard = require_login()
        if guard:
            return guard

        user = current_user()
        group = get_user_by_id(group_id)
        if not group or group["role"] != "student":
            flash("Group not found.", "danger")
            return redirect(url_for("index"))

        allowed = False
        if user["role"] in ("admin", "dept_admin") and user.get("department_id") == group["department_id"]:
            allowed = True
        elif user["role"] == "coordinator" and user.get("department_id") == group["department_id"]:
            allowed = True
        elif user["role"] == "panelist":
            panel = get_group_panelists(group_id)
            if any(p["panelist_id"] == user["id"] for p in panel):
                allowed = True
        elif user["id"] == group_id:
            allowed = True

        if not allowed:
            flash("Access denied.", "danger")
            return redirect(url_for("index"))

        from datetime import date as _date

        proposals = get_submissions_by_group(group_id)

        member_map = {}
        if group.get("member_positions"):
            try:
                positions_data = _json.loads(group["member_positions"])
                for entry in positions_data:
                    pos_str = entry.get("position", "")
                    name = entry.get("name", "")
                    if name and pos_str:
                        for pos in pos_str.split(", "):
                            pos = pos.strip()
                            if pos:
                                member_map[pos] = name
            except (ValueError, TypeError):
                pass

        paper = request.args.get("paper", "short")

        return render_template(
            "approval_sheet.html",
            group=group,
            proposals=proposals,
            member_map=member_map,
            today=_date.today().strftime("%B %d, %Y"),
            paper=paper,
        )

    @app.route("/panelist/group/<int:group_id>")
    def panelist_group_view(group_id):
        guard = require_role("panelist")
        if guard:
            return guard

        user = current_user()

        group_panel = get_group_panelists(group_id)
        panelist_ids = [p["panelist_id"] for p in group_panel]
        if user["id"] not in panelist_ids:
            flash("You are not assigned to this group.", "danger")
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        group = get_user_by_id(group_id)
        if not group or group.get("role") != "student":
            flash("Group not found.", "danger")
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        prog = get_program_by_id(group["program_id"]) if group.get("program_id") else None
        dept = get_dept_by_id(group["department_id"]) if group.get("department_id") else None
        group = dict(group)
        group["program_name"] = prog["name"] if prog else ""
        group["department_name"] = dept["name"] if dept else ""

        submissions = get_submissions_by_group(group_id)
        for s in submissions:
            s["messages"] = get_proposal_messages(s["id"])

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
            read_only=False,
            back_url=url_for("panelist_dashboard", active_tab="groups"),
        )

    @app.route("/panelist/research/approve/<int:entry_id>", methods=["POST"])
    def panelist_approve(entry_id):
        guard = require_role("panelist")
        if guard:
            return guard

        user = current_user()
        entry = get_research_by_id(entry_id)
        if not entry or entry.get("department_id") != user["department_id"]:
            flash("Research entry not found or access denied.", "danger")
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        group_id = entry.get("submitted_by")

        if group_id and get_approved_proposal_by_group(group_id):
            flash("This group already has an approved title. Only one title can be approved per group.", "warning")
            if group_id:
                return redirect(url_for("panelist_group_view", group_id=group_id))
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        set_research_status(entry_id, "Approved")
        comment = request.form.get("comment", "").strip()
        if comment:
            update_proposal_comment(entry_id, comment)
        log_activity(user["id"], "panelist", "Approved proposal",
                     target=entry.get("title"), dept_id=user.get("department_id"))
        flash("Research proposal approved.", "success")
        if group_id:
            return redirect(url_for("panelist_group_view", group_id=group_id))
        return redirect(url_for("panelist_dashboard", active_tab="groups"))

    @app.route("/panelist/research/reject/<int:entry_id>", methods=["POST"])
    def panelist_reject(entry_id):
        guard = require_role("panelist")
        if guard:
            return guard

        user = current_user()
        entry = get_research_by_id(entry_id)
        if not entry or entry.get("department_id") != user["department_id"]:
            flash("Research entry not found or access denied.", "danger")
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        REASON_LABELS = {
            "already_approved":    "Group already has an approved title",
            "cannot_develop":      "Students declared they cannot develop this title",
            "too_similar":         "Title is too similar to an existing study",
            "out_of_scope":        "Study is out of scope for the department/program",
            "needs_major_revision": "Title/proposal needs major revision before resubmission",
            "resource_limitation": "Resource or hardware requirements exceed available capacity",
            "other":               "Other reason (see comments)",
        }

        group_id = entry.get("submitted_by")
        set_research_status(entry_id, "Rejected")

        rejection_reason = request.form.get("rejection_reason", "other").strip()
        if rejection_reason not in REASON_LABELS:
            rejection_reason = "other"
        set_rejection_reason(entry_id, rejection_reason)

        comment = request.form.get("comment", "").strip()
        if comment:
            update_proposal_comment(entry_id, comment)
        log_activity(user["id"], "panelist", "Rejected proposal",
                     target=entry.get("title"), dept_id=user.get("department_id"))
        flash("Research proposal rejected.", "success")
        if group_id:
            return redirect(url_for("panelist_group_view", group_id=group_id))
        return redirect(url_for("panelist_dashboard", active_tab="groups"))
