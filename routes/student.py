"""
routes/student.py — Student-facing routes: index, analyze, submit, group management.
"""

import json as _json
from datetime import date

from flask import request, redirect, url_for, flash, render_template

from database.db import (
    get_all_dept_objects, get_all_programs, get_all_research,
    get_dept_by_id, get_program_by_id, get_research_by_id,
    get_user_by_id, get_checks_by_user,
    get_submissions_by_group, count_submissions_by_group,
    submit_research, update_proposal_comment, update_proposal_details,
    update_group_profile, get_group_panelists, get_panelists_by_dept,
    submit_group_for_review,
    get_proposal_messages,
    log_check, log_activity, get_rejected_research,
    resubmit_proposal, get_approved_proposal_by_group,
)
from model.similarity import analyze, compute_rejection_risk, mine_rejection_reasons
from routes.helpers import current_user, require_login, require_role
from ui_meta import normalize_proposal_section_key, split_proposal_comment


def _attach_submission_feedback(submissions: list[dict]):
    for submission in submissions:
        messages = get_proposal_messages(submission["id"])
        submission["messages"] = messages
        submission["general_messages"] = [m for m in messages if not m.get("section_key")]
        submission["comment_meta"] = split_proposal_comment(submission.get("comments") or "")


def register_student_routes(app):

    @app.route("/")
    def index():
        guard = require_login()
        if guard:
            return guard
        departments = get_all_dept_objects()
        user = current_user()

        if user:
            fresh = get_user_by_id(user["id"])
            if fresh:
                user = dict(user)
                for field in ("group_name", "team_leader", "members", "adviser"):
                    user[field] = fresh.get(field) or ("[]" if field == "members" else "")

        programs = get_all_programs(user.get("department_id")) if user and user.get("department_id") else []
        recent_checks = get_checks_by_user(user["id"], limit=5) if user else []

        group_submissions = []
        group_members = []
        sub_count = 0
        draft_count = 0
        if user and user["role"] == "student":
            group_submissions = get_submissions_by_group(user["id"])
            sub_count = len(group_submissions)
            draft_count = sum(1 for s in group_submissions if s.get("status") == "Draft")
            try:
                group_members = _json.loads(user.get("members") or "[]")
            except Exception:
                group_members = []

        return render_template("index.html", user=user, departments=departments,
                               programs=programs, recent_checks=recent_checks,
                               group_submissions=group_submissions,
                               group_members=group_members,
                               sub_count=sub_count,
                               draft_count=draft_count)

    @app.route("/analyze", methods=["GET", "POST"])
    def analyze_route():
        if request.method == "GET":
            return redirect(url_for("index"))

        guard = require_login()
        if guard:
            return guard

        user = current_user()
        proposed_title = request.form.get("title", "").strip()
        proposed_objectives = request.form.get("objectives", "").strip()
        proposed_scope = request.form.get("scope", "").strip()
        dept_id_str = request.form.get("department_id", "").strip()
        prog_id_str = request.form.get("program_id", "").strip()

        if not proposed_title:
            flash("Title is required for analysis.", "danger")
            return redirect(url_for("index"))
        if not proposed_objectives:
            flash("Research Objectives are required for analysis.", "danger")
            return redirect(url_for("index"))
        if not proposed_scope:
            flash("Scope is required for analysis.", "danger")
            return redirect(url_for("index"))

        if user["role"] == "admin":
            dept_id = int(dept_id_str) if dept_id_str else None
            prog_id = int(prog_id_str) if prog_id_str else None
        elif user["role"] in ("dept_admin", "coordinator"):
            dept_id = user.get("department_id")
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

        rejection_risk = None
        rejection_reasons = []
        if dept_id:
            rejected_entries = get_rejected_research(dept_id)
            if rejected_entries:
                rejection_risk = compute_rejection_risk(
                    proposed_title, proposed_objectives, proposed_scope, rejected_entries
                )
                rejection_reasons = mine_rejection_reasons(rejected_entries)

        sub_count = 0
        if user["role"] == "student":
            sub_count = count_submissions_by_group(user["id"])

        top_score = max((r["score"] for r in result["results"]), default=0.0)
        log_check(
            user_id=user["id"],
            title=proposed_title,
            objectives=proposed_objectives,
            dept_id=dept_id,
            verdict=result["overall"]["color"],
            top_score=top_score,
        )

        return render_template(
            "results.html",
            user=user,
            result=result,
            department=dept_name,
            program=prog_name,
            departments=get_all_dept_objects(),
            sub_count=sub_count,
            proposed_title=proposed_title,
            proposed_objectives=proposed_objectives,
            proposed_scope=proposed_scope,
            dept_id=dept_id,
            prog_id=prog_id,
            year_now=2026,
            rejection_risk=rejection_risk,
            rejection_reasons=rejection_reasons,
            top_score=round(top_score, 1),
            overall_color=result["overall"]["color"],
        )

    @app.route("/submit-for-review", methods=["POST"])
    def submit_for_review():
        guard = require_role("student")
        if guard:
            return guard
        user = current_user()
        subs = get_submissions_by_group(user["id"])
        draft_count = sum(1 for s in subs if s["status"] == "Draft")
        if len(subs) < 3:
            flash("You need all 3 title proposals saved before submitting for panel review.", "danger")
            return redirect(url_for("index"))
        if draft_count == 0:
            flash("All proposals are already submitted.", "info")
            return redirect(url_for("index"))
        submit_group_for_review(user["id"])
        log_activity(user["id"], "student", "Submitted for review",
                     target=user.get("group_name") or user["username"],
                     dept_id=user.get("department_id"))
        flash("All 3 proposals are now under review!", "success")
        return redirect(url_for("index"))

    @app.route("/proposal/<int:research_id>/resubmit", methods=["GET", "POST"])
    def resubmit_proposal_route(research_id):
        guard = require_role("student")
        if guard:
            return guard
        user = current_user()
        entry = get_research_by_id(research_id)
        if not entry or entry.get("submitted_by") != user["id"] or entry.get("status") != "Rejected":
            flash("Cannot re-submit this proposal.", "danger")
            return redirect(url_for("student_group_dashboard", active_tab="proposals"))
        if request.method == "POST":
            new_title = request.form.get("title", "").strip()
            new_objectives = request.form.get("objectives", "").strip()
            new_scope = request.form.get("scope", "").strip()
            if not new_title or not new_objectives or not new_scope:
                flash("Title, objectives, and scope are all required.", "danger")
                return render_template("resubmit.html", user=user, entry=entry)
            resubmit_proposal(research_id, new_title, new_objectives, new_scope)
            log_activity(user["id"], "student", "Re-submitted rejected proposal",
                         target=new_title, dept_id=user.get("department_id"))
            flash("Proposal revised and saved as Draft. Submit for review when all 3 are ready.", "success")
            return redirect(url_for("student_group_dashboard", active_tab="proposals"))
        return render_template("resubmit.html", user=user, entry=entry)

    @app.route("/proposal/<int:research_id>/message", methods=["POST"])
    def send_proposal_message(research_id):
        guard = require_login()
        if guard:
            return guard
        user = current_user()
        msg = request.form.get("message", "").strip()
        section_key = normalize_proposal_section_key(request.form.get("section_key", ""))
        if not msg:
            flash("Message cannot be empty.", "danger")
        else:
            from database.db import add_proposal_message
            add_proposal_message(
                research_id,
                user["id"],
                user["role"],
                msg,
                section_key=section_key,
            )
        next_url = request.form.get("next") or request.referrer or url_for("index")
        return redirect(next_url)

    @app.route("/submit", methods=["POST"])
    def submit_proposal():
        guard = require_role("student")
        if guard:
            return guard

        user = current_user()
        dept_id = user.get("department_id")
        prog_id = user.get("program_id")

        current_count = count_submissions_by_group(user["id"])
        if current_count >= 3:
            flash("Your group has already reached the 3-proposal limit.", "danger")
            return redirect(url_for("index"))

        title = request.form.get("title", "").strip()
        objectives = request.form.get("objectives", "").strip()
        scope = request.form.get("scope", "").strip()
        revision_notes = request.form.get("revision_notes", "").strip()

        if not title or not objectives or not scope:
            flash("Title, objectives, and scope are required to submit.", "danger")
            return redirect(url_for("index"))

        entries = get_all_research(dept_id=dept_id)
        _result = analyze(title, objectives, scope, entries)
        _color = _result["overall"]["color"]
        _top = max((r["score"] for r in _result["results"]), default=0.0)

        if _color == "danger":
            flash(
                f"Submission blocked: This title is a duplicate or highly similar "
                f"({_top:.0f}% match) to an existing entry. Revise your title significantly before resubmitting.",
                "danger",
            )
            return redirect(url_for("index"))

        if _color == "warning" and not revision_notes:
            flash(
                f"Your title has moderate similarity ({_top:.0f}% match). "
                "Please provide revision notes explaining how your study differs before submitting.",
                "warning",
            )
            return redirect(url_for("index"))

        try:
            year = int(request.form.get("year", "2026"))
        except ValueError:
            year = 2026

        submit_research(title, objectives, scope, year, dept_id, prog_id, user["id"])

        if revision_notes:
            subs = get_submissions_by_group(user["id"])
            if subs:
                latest = subs[-1]
                update_proposal_comment(latest["id"], f"[Student revision notes] {revision_notes}")

        flash(f"Proposal submitted successfully! ({current_count + 1}/3 proposals used)", "success")
        return redirect(url_for("index"))

    @app.route("/group")
    def student_group_dashboard():
        guard = require_role("student")
        if guard:
            return guard

        user = current_user()

        fresh = get_user_by_id(user["id"])
        if fresh:
            user = dict(user)
            for field in ("group_name", "team_leader", "members", "adviser",
                          "member_positions", "program_name", "department_name"):
                user[field] = fresh.get(field) or ("[]" if field in ("members", "member_positions") else "")
            if not user.get("program_name") and fresh.get("program_id"):
                prog = get_program_by_id(fresh["program_id"])
                user["program_name"] = prog["name"] if prog else ""

        submissions = get_submissions_by_group(user["id"])
        _attach_submission_feedback(submissions)
        panel = get_group_panelists(user["id"])
        panelists = get_panelists_by_dept(user["department_id"]) if user.get("department_id") else []

        try:
            member_positions = _json.loads(user.get("member_positions") or "[]")
        except Exception:
            member_positions = []
        if not member_positions:
            try:
                plain = _json.loads(user.get("members") or "[]")
                member_positions = [{"name": m, "position": ""} for m in plain]
            except Exception:
                member_positions = []

        active_tab = request.args.get("active_tab", "proposals")
        return render_template(
            "group.html",
            user=user,
            submissions=submissions,
            panel=panel,
            panelists=panelists,
            member_positions=member_positions,
            active_tab=active_tab,
            now=date.today().strftime("%B %d, %Y"),
        )

    @app.route("/group/update-profile", methods=["POST"])
    def student_update_profile():
        guard = require_role("student")
        if guard:
            return guard

        user = current_user()
        adviser = request.form.get("adviser", "").strip()
        names = request.form.getlist("member_name[]")
        positions = request.form.getlist("member_position[]")
        member_positions = [
            {"name": n.strip(), "position": p.strip()}
            for n, p in zip(names, positions) if n.strip()
        ]
        update_group_profile(user["id"], adviser, _json.dumps(member_positions))
        flash("Group profile updated successfully.", "success")
        return redirect(url_for("student_group_dashboard", active_tab="profile"))

    @app.route("/group/proposal/<int:entry_id>/update-details", methods=["POST"])
    def student_update_proposal_details(entry_id: int):
        guard = require_role("student")
        if guard:
            return guard

        user = current_user()
        subs = get_submissions_by_group(user["id"])
        ids = [s["id"] for s in subs]
        if entry_id not in ids:
            flash("Not authorized to edit this proposal.", "danger")
            return redirect(url_for("student_group_dashboard", active_tab="proposals"))

        update_proposal_details(
            entry_id=entry_id,
            research_agenda=request.form.get("research_agenda", "").strip(),
            research_gap=request.form.get("research_gap", "").strip(),
            overview=request.form.get("overview", "").strip(),
            purpose_statement=request.form.get("purpose_statement", "").strip(),
            supporting_theories=request.form.get("supporting_theories", "").strip(),
            supporting_literature=request.form.get("supporting_literature", "").strip(),
            supporting_systems=request.form.get("supporting_systems", "").strip(),
            references_text=request.form.get("references_text", "").strip(),
            benefits=request.form.get("benefits", "").strip(),
            limitations=request.form.get("limitations", "").strip(),
            target_users=request.form.get("target_users", "").strip(),
            sdgs=request.form.get("sdgs", "").strip(),
            contribution=request.form.get("contribution", "").strip(),
        )
        flash("Proposal details saved successfully.", "success")
        return redirect(url_for("student_group_dashboard", active_tab="proposals"))

    @app.route("/proposal/<int:entry_id>/print")
    def proposal_print(entry_id: int):
        guard = require_login()
        if guard:
            return guard

        user = current_user()

        # Students can only print their own; staff can print any
        if user["role"] == "student":
            subs = get_submissions_by_group(user["id"])
            ids = [s["id"] for s in subs]
            if entry_id not in ids:
                flash("Not authorized to view this proposal.", "danger")
                return redirect(url_for("index"))

        proposal = get_research_by_id(entry_id)
        if not proposal:
            flash("Proposal not found.", "danger")
            return redirect(url_for("index"))

        # Get the group (owner) user record
        owner_id = proposal.get("submitted_by") or user["id"]
        group = get_user_by_id(owner_id)
        if not group:
            group = dict(user)

        # Title number (1, 2, or 3)
        owner_subs = get_submissions_by_group(owner_id)
        owner_ids = [s["id"] for s in owner_subs]
        title_number = (owner_ids.index(entry_id) + 1) if entry_id in owner_ids else 1

        # Build member_map {position: name} — same logic as approval sheet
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

        return render_template(
            "proposal_print.html",
            group=group,
            proposal=proposal,
            title_number=title_number,
            member_map=member_map,
            today=date.today().strftime("%B %d, %Y"),
        )
