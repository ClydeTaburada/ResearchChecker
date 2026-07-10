"""
routes/panelist.py — Panelist routes: dashboard, group view, approve/reject.
"""

import json as _json

from flask import request, redirect, url_for, flash, render_template, jsonify

from database.db import (
    get_research_by_id, get_research_by_dept_with_submitter,
    get_dept_by_id, get_program_by_id, get_user_by_id,
    get_assigned_groups_for_panelist, get_group_panelists, get_group_chairman,
    get_submissions_by_group,
    get_all_research,
    set_research_status, set_rejection_reason,
    update_proposal_comment, get_proposal_messages,
    get_approved_proposal_by_group, save_panel_vote,
    get_panel_vote_counts, get_panel_votes_for_research,
    add_panel_notification, get_unread_panel_notifications,
    mark_panel_notifications_seen,
    log_activity,
)
from routes.helpers import current_user, require_login, require_role
from ui_meta import STATUS_UNDER_REVIEW, split_proposal_comment


def _attach_submission_feedback(submissions: list[dict]):
    for submission in submissions:
        messages = get_proposal_messages(submission["id"])
        submission["messages"] = messages
        submission["general_messages"] = [m for m in messages if not m.get("section_key")]
        submission["comment_meta"] = split_proposal_comment(submission.get("comments") or "")


def _attach_assigned_group_stats(assigned_groups: list[dict]):
    for group in assigned_groups:
        submissions = [
            submission for submission in get_submissions_by_group(group["id"])
            if submission.get("status") != "Draft"
        ]
        review_count = sum(1 for submission in submissions if submission.get("status") == STATUS_UNDER_REVIEW)
        approved_count = sum(1 for submission in submissions if submission.get("status") == "Approved")
        rejected_count = sum(1 for submission in submissions if submission.get("status") == "Rejected")
        proposal_count = len(submissions)

        group["review_count"] = review_count
        group["approved_count"] = approved_count
        group["rejected_count"] = rejected_count
        group["done_count"] = approved_count + rejected_count
        group["proposal_count"] = proposal_count
        group["workflow_stage"] = (
            "review" if review_count > 0 else
            "done" if proposal_count > 0 else
            "waiting"
        )

    assigned_groups.sort(
        key=lambda group: (
            0 if group["workflow_stage"] == "review" else 1 if group["workflow_stage"] == "done" else 2,
            (group.get("group_name") or group.get("username") or "").lower(),
        )
    )


def register_panelist_routes(app):

    def _vote_redirect(group_id: int | None):
        if group_id:
            return redirect(url_for("panelist_group_view", group_id=group_id))
        return redirect(url_for("panelist_dashboard", active_tab="groups"))

    def _attach_panel_vote_state(submissions: list[dict], group_panel: list[dict], current_panelist_id: int):
        for submission in submissions:
            vote_map = {
                vote["panelist_id"]: vote
                for vote in get_panel_votes_for_research(submission["id"])
            }
            panel_votes = []
            approved_count = 0
            rejected_count = 0
            current_vote = "Pending"

            for panelist in group_panel:
                recorded = vote_map.get(panelist["panelist_id"])
                vote_value = recorded["vote"] if recorded else "Pending"
                if vote_value == "Approved":
                    approved_count += 1
                elif vote_value == "Rejected":
                    rejected_count += 1
                if panelist["panelist_id"] == current_panelist_id:
                    current_vote = vote_value

                panel_votes.append({
                    **panelist,
                    "vote": vote_value,
                    "comment": recorded.get("comment") if recorded else "",
                    "rejection_reason": recorded.get("rejection_reason") if recorded else None,
                    "voted_at": (recorded.get("updated_at") or recorded.get("created_at")) if recorded else None,
                })

            submission["panel_votes"] = panel_votes
            submission["vote_summary"] = {
                "approved": approved_count,
                "rejected": rejected_count,
                "pending": max(len(group_panel) - approved_count - rejected_count, 0),
                "needed": max(2 - max(approved_count, rejected_count), 0),
            }
            submission["current_user_vote"] = current_vote

    def _record_panel_decision(entry_id: int, vote: str):
        user = current_user()
        entry = get_research_by_id(entry_id)
        if not entry or entry.get("department_id") != user["department_id"]:
            flash("Research entry not found or access denied.", "danger")
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        group_id = entry.get("submitted_by")
        group_panel = get_group_panelists(group_id) if group_id else []
        panelist_ids = [p["panelist_id"] for p in group_panel]
        if not group_id or user["id"] not in panelist_ids:
            flash("You are not assigned to this group.", "danger")
            return redirect(url_for("panelist_dashboard", active_tab="groups"))

        if entry.get("status") != STATUS_UNDER_REVIEW:
            flash("This proposal already has a final decision.", "warning")
            return _vote_redirect(group_id)

        approved_entry = get_approved_proposal_by_group(group_id)
        if vote == "Approved" and approved_entry and approved_entry.get("id") != entry_id:
            flash("This group already has an approved title. Only one title can be approved per group.", "warning")
            return _vote_redirect(group_id)

        comment = request.form.get("comment", "").strip()
        rejection_reason = None
        if vote == "Rejected":
            valid_reasons = {
                "already_approved",
                "cannot_develop",
                "too_similar",
                "out_of_scope",
                "needs_major_revision",
                "resource_limitation",
                "other",
            }
            rejection_reason = request.form.get("rejection_reason", "other").strip()
            if rejection_reason not in valid_reasons:
                rejection_reason = "other"

        save_panel_vote(entry_id, user["id"], vote, comment, rejection_reason)
        counts = get_panel_vote_counts(entry_id)

        final_status = None
        if counts["Approved"] >= 2:
            set_research_status(entry_id, "Approved")
            set_rejection_reason(entry_id, None)
            if comment:
                update_proposal_comment(entry_id, comment)
            final_status = "Approved"
        elif counts["Rejected"] >= 2:
            set_research_status(entry_id, "Rejected")
            set_rejection_reason(entry_id, rejection_reason or "other")
            if comment:
                update_proposal_comment(entry_id, comment)
            final_status = "Rejected"
        else:
            set_research_status(entry_id, STATUS_UNDER_REVIEW)
            set_rejection_reason(entry_id, None)

        actor_name = user.get("full_name") or user.get("username") or "A panelist"
        tally_text = f"{counts['Approved']} approved, {counts['Rejected']} rejected"
        chairman = get_group_chairman(group_id)
        if chairman and chairman["panelist_id"] != user["id"]:
            message = (
                f"{actor_name} {vote.lower()} \"{entry.get('title')}\". "
                f"Current tally: {tally_text}."
            )
            if final_status:
                message += f" Majority reached. The proposal is now {final_status.lower()}."
            add_panel_notification(chairman["panelist_id"], group_id, entry_id, message)

        log_activity(
            user["id"],
            "panelist",
            f"Cast {vote.lower()} vote",
            target=entry.get("title"),
            detail=f"Tally: {tally_text}; final={final_status or 'pending'}",
            dept_id=user.get("department_id"),
        )
        if final_status:
            log_activity(
                user["id"],
                "panelist",
                f"Majority {final_status.lower()} decision reached",
                target=entry.get("title"),
                detail=f"Resolved by 2-of-3 panel voting.",
                dept_id=user.get("department_id"),
            )
            flash(f"Majority {final_status.lower()} reached. Proposal {final_status.lower()}.", "success")
        else:
            flash(
                f"Your {vote.lower()} vote was recorded. Current tally: {tally_text}.",
                "success",
            )
        return _vote_redirect(group_id)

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
        _attach_assigned_group_stats(assigned_groups)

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
        _attach_submission_feedback(submissions)
        _attach_panel_vote_state(submissions, group_panel, user["id"])

        current_panel = next((p for p in group_panel if p["panelist_id"] == user["id"]), None)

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
            group_panelists=group_panel,
            current_panel_role=current_panel["role"] if current_panel else "",
            is_chairman=bool(current_panel and current_panel["role"] == "chairman"),
            back_url=url_for("panelist_dashboard", active_tab="groups"),
        )

    @app.route("/panelist/notifications")
    def panelist_notifications():
        guard = require_role("panelist")
        if guard:
            return guard

        user = current_user()
        notifications = get_unread_panel_notifications(user["id"])
        mark_panel_notifications_seen(user["id"], [n["id"] for n in notifications])
        return jsonify({"notifications": notifications})

    @app.route("/panelist/research/approve/<int:entry_id>", methods=["POST"])
    def panelist_approve(entry_id):
        guard = require_role("panelist")
        if guard:
            return guard
        return _record_panel_decision(entry_id, "Approved")

    @app.route("/panelist/research/reject/<int:entry_id>", methods=["POST"])
    def panelist_reject(entry_id):
        guard = require_role("panelist")
        if guard:
            return guard
        return _record_panel_decision(entry_id, "Rejected")
