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
    # coordinator / group helpers
    get_groups_by_dept,
    add_group_user,
    update_group,
    count_submissions_by_group,
    batch_count_submissions,
    batch_get_group_panelists,
    batch_get_coordinator_programs,
    submit_research,
    set_research_status,
    set_rejection_reason,
    get_research_by_dept_with_submitter,
    # section helpers
    get_sections_by_dept,
    add_section,
    delete_section,
    get_section_by_id,
    # coordinator ↔ program helpers
    get_coordinator_programs,
    set_coordinator_programs,
    # panelist assignment helpers
    get_panelists_by_dept,
    assign_group_panelists,
    get_group_panelists,
    get_assigned_groups_for_panelist,
    # student group helpers
    get_submissions_by_group,
    update_proposal_comment,
    update_proposal_details,
    update_group_profile,
    # check history helpers
    log_check,
    get_checks_by_user,
    get_all_checks,
    # security / profile helpers
    get_user_by_email,
    set_reset_token,
    clear_reset_token,
    update_user_profile,
    # avatar + proposal workflow helpers
    update_user_avatar,
    get_approved_proposal_by_group,
    submit_group_for_review,
    get_pending_count_by_group,
    # deadline helpers
    set_deadline,
    get_deadline_by_dept,
    delete_deadline,
    # activity log helpers
    log_activity,
    get_activity_log,
    # proposal messages helpers
    add_proposal_message,
    get_proposal_messages,
    # analytics
    get_analytics_summary,
    get_rejection_archive,
    # re-submission
    resubmit_proposal,
)
from model.similarity import analyze, compute_rejection_risk, quick_title_similarity, get_word_matches
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename
from database.db import get_rejected_research
import json as _json
import secrets
from datetime import timedelta, datetime, timezone
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=2)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["WTF_CSRF_TIME_LIMIT"] = 3600

csrf = CSRFProtect(app)
limiter = Limiter(get_remote_address, app=app, default_limits=[])

# ── Avatar uploads ───────────────────────────────────────────────────
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "static", "uploads", "avatars")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB

def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Jinja2 custom filters
@app.template_filter('from_json')
def from_json_filter(value):
    if not value:
        return []
    try:
        return _json.loads(value)
    except Exception:
        return []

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
@limiter.limit("10 per minute")
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = get_user(username)
        # Support hashed passwords and legacy plaintext (auto-upgrades on login)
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


# ------------------------------------------------------------------ #
# Forgot / Reset password routes
# ------------------------------------------------------------------ #

def _get_serializer():
    return URLSafeTimedSerializer(app.secret_key, salt="password-reset")


@app.route("/forgot-password", methods=["GET", "POST"])
@limiter.limit("5 per hour")
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = get_user_by_email(email) if email else None
        # Always show same message to prevent user enumeration
        flash(
            "If that email is registered, you will receive a reset link shortly.",
            "info",
        )
        if user:
            s = _get_serializer()
            token = s.dumps({"user_id": user["id"], "email": email})
            expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
            set_reset_token(user["id"], token, expires)
            reset_url = url_for("reset_password", token=token, _external=True)
            # In a real deployment, send reset_url by email.
            # For development convenience, flash the link.
            flash(
                f'Reset link (dev only): <a href="{reset_url}" class="alert-link">'
                f"Click here to reset your password</a>",
                "warning",
            )
        return redirect(url_for("forgot_password"))
    return render_template("forgot_password.html")


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    s = _get_serializer()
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


# ------------------------------------------------------------------ #
# Profile edit route
# ------------------------------------------------------------------ #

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
        # Validate email uniqueness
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
    if not _allowed_file(file.filename):
        flash("Only PNG, JPG, JPEG, and WEBP images are allowed.", "danger")
        return redirect(url_for("profile"))
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    filename = f"{user['id']}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    update_user_avatar(user["id"], filename)
    # Refresh session so the navbar shows the photo immediately
    if "user" in session:
        session["user"] = dict(session["user"])
        session["user"]["avatar"] = filename
    flash("Profile picture updated.", "success")
    return redirect(url_for("profile"))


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
    flash("All 3 proposals have been submitted for panel review!", "success")
    return redirect(url_for("index"))


# ------------------------------------------------------------------ #
# Re-submission after rejection
# ------------------------------------------------------------------ #

@app.route("/proposal/<int:research_id>/resubmit", methods=["GET", "POST"])
def resubmit_proposal_route(research_id):
    guard = require_role("student")
    if guard:
        return guard
    user = current_user()
    from database.db import get_research_by_id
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


# ------------------------------------------------------------------ #
# Proposal message thread (group replies on rejection)
# ------------------------------------------------------------------ #

@app.route("/proposal/<int:research_id>/message", methods=["POST"])
def send_proposal_message(research_id):
    guard = require_login()
    if guard:
        return guard
    user = current_user()
    msg = request.form.get("message", "").strip()
    if not msg:
        flash("Message cannot be empty.", "danger")
    else:
        add_proposal_message(research_id, user["id"], user["role"], msg)
    # Redirect back to wherever the user came from
    next_url = request.form.get("next") or request.referrer or url_for("index")
    return redirect(next_url)


# ------------------------------------------------------------------ #
# Coordinator: deadlines
# ------------------------------------------------------------------ #

@app.route("/coordinator/deadline", methods=["POST"])
def coordinator_set_deadline():
    guard = require_role("coordinator")
    if guard:
        return guard
    user = current_user()
    dept_id = user["department_id"]
    deadline_date = request.form.get("deadline_date", "").strip()
    label = request.form.get("label", "Submission Deadline").strip() or "Submission Deadline"
    action = request.form.get("action", "set")

    if action == "clear":
        delete_deadline(dept_id)
        log_activity(user["id"], "coordinator", "Cleared deadline", dept_id=dept_id)
        flash("Deadline cleared.", "info")
    elif deadline_date:
        set_deadline(dept_id, deadline_date, label, user["id"])
        log_activity(user["id"], "coordinator", "Set deadline",
                     target=label, detail=deadline_date, dept_id=dept_id)
        flash(f"Deadline set to {deadline_date}.", "success")
    else:
        flash("Please provide a deadline date.", "danger")
    return redirect(url_for("coordinator_dashboard", active_tab="groups"))


# ------------------------------------------------------------------ #
# Activity Log routes
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# Analytics dashboard
# ------------------------------------------------------------------ #

@app.route("/analytics")
def analytics():
    guard = require_role("admin", "dept_admin", "coordinator")
    if guard:
        return guard
    user = current_user()
    dept_id = user.get("department_id")  # None for global admin
    summary = get_analytics_summary(dept_id=dept_id)
    archive = get_rejection_archive(dept_id=dept_id)
    return render_template("analytics.html", user=user, summary=summary, archive=archive)


# ------------------------------------------------------------------ #
# Main / Student / Panelist routes
# ------------------------------------------------------------------ #

@app.route("/")
def index():
    guard = require_login()
    if guard:
        return guard
    import json as _json
    departments = get_all_dept_objects()
    user = current_user()

    # Always reload fresh user data from DB so group fields are current
    if user:
        fresh = get_user_by_id(user["id"])
        if fresh:
            user = dict(user)
            for field in ("group_name", "team_leader", "members", "adviser"):
                user[field] = fresh.get(field) or ("[]" if field == "members" else "")

    programs = get_all_programs(user.get("department_id")) if user and user.get("department_id") else []
    recent_checks = get_checks_by_user(user["id"], limit=5) if user else []

    # Student-specific data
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

    # Validate inputs
    if not proposed_title:
        flash("Title is required for analysis.", "danger")
        return redirect(url_for("index"))
    if not proposed_objectives:
        flash("Research Objectives are required for analysis.", "danger")
        return redirect(url_for("index"))
    if not proposed_scope:
        flash("Scope is required for analysis.", "danger")
        return redirect(url_for("index"))

    # Determine department/program for search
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

    # Rejection risk — compare proposed title against panel-rejected entries
    rejection_risk = None
    if dept_id:
        rejected_entries = get_rejected_research(dept_id)
        if rejected_entries:
            rejection_risk = compute_rejection_risk(
                proposed_title, proposed_objectives, proposed_scope, rejected_entries
            )

    # Pass submission count for student groups
    sub_count = 0
    if user["role"] == "student":
        sub_count = count_submissions_by_group(user["id"])

    # Log this check to history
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
        top_score=round(top_score, 1),
        overall_color=result["overall"]["color"],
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
        # dept_admin can access research + users tabs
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
    # admin sees all non-admin users; dept_admin sees users in their dept
    if user["role"] == "admin":
        all_users = get_all_users()
    elif user["role"] == "dept_admin":
        all_users = [u for u in get_all_users()
                     if u["role"] != "admin" and u["department_id"] == user.get("department_id")]
    else:
        all_users = []

    # Build coordinator → [program_ids] map for the admin UI (batch)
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
    # dept_admin can only manage coordinators in their own dept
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
    guard = require_role("admin", "dept_admin")
    if guard:
        return guard

    current = current_user()
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()
    dept_id_str = request.form.get("department_id", "").strip()
    role = request.form.get("role", "dept_admin").strip()

    # dept_admin can only create coordinators or panelists, locked to their own dept
    if current["role"] == "dept_admin":
        if role not in ("coordinator", "panelist"):
            role = "coordinator"
        dept_id_str = str(current["department_id"])

    # Only allow these roles to be created this way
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
    # dept_admin can only modify accounts in their dept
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
    # dept_admin can only delete accounts in their dept
    if current["role"] == "dept_admin" and target["department_id"] != current["department_id"]:
        flash("Access denied.", "danger")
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
# API: Quick title-only similarity (for live meter)
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# API: Word-level match details
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# API: Taken Topics (topic clusters in a department)
# ------------------------------------------------------------------ #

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

    stop = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "using", "based", "its", "this", "are", "is", "be", "as",
        "by", "from", "that", "which", "system", "study", "research",
        "analysis", "development", "implementation", "design", "approach",
    }

    from collections import Counter
    bigram_counter = Counter()
    bigram_titles = {}

    for e in entries:
        title = (e.get("title") or "").lower()
        words = [w.strip(".,;:!?()\"'") for w in title.split()]
        words = [w for w in words if w and w not in stop and len(w) > 2]
        seen = set()
        for i in range(len(words) - 1):
            bg = f"{words[i]} {words[i+1]}"
            if bg not in seen:
                seen.add(bg)
                bigram_counter[bg] += 1
                if bg not in bigram_titles:
                    bigram_titles[bg] = []
                bigram_titles[bg].append(e.get("title", ""))

    clusters = []
    for bg, count in bigram_counter.most_common(30):
        if count >= 2:
            clusters.append({
                "topic": bg.title(),
                "count": count,
                "titles": bigram_titles[bg][:5],
            })

    return jsonify({"clusters": clusters, "total": len(entries)})


# ------------------------------------------------------------------ #
# API: Rejection patterns (for proactive warnings)
# ------------------------------------------------------------------ #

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

    stop = {
        "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
        "with", "using", "based", "its", "this", "are", "is", "be", "as",
        "by", "from", "that", "which", "system", "study", "research",
        "analysis", "development", "implementation", "design", "approach",
    }

    from collections import Counter
    topic_counter = Counter()
    topic_titles = {}

    for e in rejected:
        title = (e.get("title") or "").lower()
        words = [w.strip(".,;:!?()\"'") for w in title.split()]
        words = [w for w in words if w and w not in stop and len(w) > 2]
        for i in range(len(words) - 1):
            bg = f"{words[i]} {words[i+1]}"
            topic_counter[bg] += 1
            if bg not in topic_titles:
                topic_titles[bg] = []
            topic_titles[bg].append({
                "title": e.get("title", ""),
                "comments": e.get("comments", ""),
            })

    patterns = []
    for bg, count in topic_counter.most_common(15):
        if count >= 2:
            patterns.append({
                "topic": bg.title(),
                "count": count,
                "entries": topic_titles[bg][:5],
            })

    return jsonify({"patterns": patterns, "total": len(rejected)})


# ------------------------------------------------------------------ #
# Coordinator routes
# ------------------------------------------------------------------ #

@app.route("/coordinator")
def coordinator_dashboard():
    guard = require_role("coordinator")
    if guard:
        return guard

    user = current_user()
    dept_id = user["department_id"]
    active_tab = request.args.get("active_tab", "groups")

    # Filter groups to only this coordinator's assigned programs (if any assigned)
    coord_progs  = get_coordinator_programs(user["id"])
    program_ids  = [p["id"] for p in coord_progs] if coord_progs else None

    groups   = get_groups_by_dept(dept_id, program_ids)
    sections = get_sections_by_dept(dept_id)
    research = [r for r in get_research_by_dept_with_submitter(dept_id)
                if r.get("status") != "Draft"]
    programs = get_all_programs(dept_id)
    panelists = get_panelists_by_dept(dept_id)

    # Attach submission count and panel assignments to each group (batch)
    group_ids = [g["id"] for g in groups]
    sub_counts = batch_count_submissions(group_ids)
    panel_map  = batch_get_group_panelists(group_ids)
    for g in groups:
        g["sub_count"] = sub_counts.get(g["id"], 0)
        g["panelists"] = panel_map.get(g["id"], [])

    return render_template(
        "coordinator.html",
        user=user,
        groups=groups,
        sections=sections,
        research=research,
        programs=programs,
        panelists=panelists,
        active_tab=active_tab,
        deadline=get_deadline_by_dept(dept_id),
        coord_programs=coord_progs,
    )


@app.route("/coordinator/groups/add", methods=["POST"])
def coordinator_add_group():
    guard = require_role("coordinator")
    if guard:
        return guard

    user = current_user()
    dept_id = user["department_id"]

    username    = request.form.get("username", "").strip()
    password    = request.form.get("password", "").strip()
    prog_id_str = request.form.get("program_id", "").strip()
    group_name  = request.form.get("group_name", "").strip()
    team_leader = request.form.get("team_leader", "").strip()
    # members: comma-separated names
    raw_members = request.form.get("members", "").strip()
    members_list = [m.strip() for m in raw_members.split(",") if m.strip()]
    adviser     = request.form.get("adviser", "").strip()
    year_str    = request.form.get("year", "").strip()
    year        = int(year_str) if year_str.isdigit() else None
    sect_str    = request.form.get("section_id", "").strip()
    section_id  = int(sect_str) if sect_str.isdigit() else None

    if not username or not password or not group_name or not team_leader:
        flash("Username, password, group name, and team leader are required.", "danger")
        return redirect(url_for("coordinator_dashboard", active_tab="groups"))

    import json as _json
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

    username    = request.form.get("username", "").strip()
    prog_id_str = request.form.get("program_id", "").strip()
    group_name  = request.form.get("group_name", "").strip()
    team_leader = request.form.get("team_leader", "").strip()
    raw_members = request.form.get("members", "").strip()
    members_list = [m.strip() for m in raw_members.split(",") if m.strip()]
    adviser     = request.form.get("adviser", "").strip()
    sect_str    = request.form.get("section_id", "").strip()
    section_id  = int(sect_str) if sect_str.isdigit() else None
    # Derive year from section; fall back to existing group year
    if section_id:
        sec  = get_section_by_id(section_id)
        year = sec["year"] if sec else target.get("year")
    else:
        year = target.get("year")

    import json as _json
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
    user    = current_user()
    dept_id = user["department_id"]
    name    = request.form.get("name", "").strip()
    year_str = request.form.get("year", "").strip()
    year    = int(year_str) if year_str.isdigit() else None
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
    user    = current_user()
    dept_id = user["department_id"]
    sec     = get_section_by_id(section_id)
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

    from datetime import date as _date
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

    # Run similarity analysis for each submission so coordinators can see scores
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


# ------------------------------------------------------------------ #
# Student group — submit proposal
# ------------------------------------------------------------------ #

@app.route("/submit", methods=["POST"])
def submit_proposal():
    guard = require_role("student")
    if guard:
        return guard

    user = current_user()
    dept_id = user.get("department_id")
    prog_id = user.get("program_id")

    # Enforce max 3 proposals per group
    current_count = count_submissions_by_group(user["id"])
    if current_count >= 3:
        flash("Your group has already reached the 3-proposal limit.", "danger")
        return redirect(url_for("index"))

    title      = request.form.get("title", "").strip()
    objectives = request.form.get("objectives", "").strip()
    scope      = request.form.get("scope", "").strip()
    revision_notes = request.form.get("revision_notes", "").strip()

    if not title or not objectives or not scope:
        flash("Title, objectives, and scope are required to submit.", "danger")
        return redirect(url_for("index"))

    # Server-side similarity guard: re-run analysis to prevent bypass
    entries = get_all_research(dept_id=dept_id)
    from model.similarity import analyze as _analyze
    _result = _analyze(title, objectives, scope, entries)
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

    # Attach revision notes as initial comment if provided
    if revision_notes:
        from database.db import get_submissions_by_group, update_proposal_comment
        subs = get_submissions_by_group(user["id"])
        if subs:
            latest = subs[-1]
            update_proposal_comment(latest["id"], f"[Student revision notes] {revision_notes}")

    flash(f"Proposal submitted successfully! ({current_count + 1}/3 proposals used)", "success")
    return redirect(url_for("index"))


# ------------------------------------------------------------------ #
# Student group management routes
# ------------------------------------------------------------------ #

@app.route("/group")
def student_group_dashboard():
    guard = require_role("student")
    if guard:
        return guard

    import json as _json
    from datetime import date
    user = current_user()

    # Always reload fresh data from DB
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
    # Attach message threads to each submission
    for s in submissions:
        s["messages"] = get_proposal_messages(s["id"])
    panel = get_group_panelists(user["id"])
    panelists = get_panelists_by_dept(user["department_id"]) if user.get("department_id") else []

    # Build member_positions list; fall back to plain members if not set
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
        deadline=get_deadline_by_dept(user.get("department_id")),
    )


@app.route("/group/update-profile", methods=["POST"])
def student_update_profile():
    guard = require_role("student")
    if guard:
        return guard

    import json as _json
    user = current_user()
    adviser = request.form.get("adviser", "").strip()
    names     = request.form.getlist("member_name[]")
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

    # Ensure this proposal belongs to the current student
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
    )
    flash("Proposal details saved successfully.", "success")
    return redirect(url_for("student_group_dashboard", active_tab="proposals"))


# ------------------------------------------------------------------ #
# History / logs route
# ------------------------------------------------------------------ #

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


# ------------------------------------------------------------------ #
# Panelist routes
# ------------------------------------------------------------------ #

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

    # Attach pending proposal count to each assigned group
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


# ------------------------------------------------------------------ #
# Print: Title Proposal Approval Sheet (C-2)
# ------------------------------------------------------------------ #

@app.route("/print/approval-sheet/<int:group_id>")
def print_approval_sheet(group_id):
    guard = require_login()
    if guard:
        return guard

    user = current_user()
    # Allow coordinator, panelist (assigned), dept_admin, or the student themselves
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

    # Build member → position map from member_positions JSON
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

    # Security: verify this panelist is actually assigned to the requested group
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
    # Attach message threads to each submission
    for s in submissions:
        s["messages"] = get_proposal_messages(s["id"])

    # Run similarity analysis for each submission so panelists can see scores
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

    # Enforce one-approval-per-group rule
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


# ------------------------------------------------------------------ #

if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)

