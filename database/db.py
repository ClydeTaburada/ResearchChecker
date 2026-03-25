"""
Database initialisation and helper functions.
Supports: departments, programs, research entries, users.
"""

import sqlite3
import json
import os
from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "db.sqlite")
DATASET_PATH = os.path.join(os.path.dirname(BASE_DIR), "dataset.json")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Create tables and seed initial data."""
    conn = get_connection()
    cur = conn.cursor()

    # ── Departments ──────────────────────────────────────────────────
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS departments (
            id   INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT    NOT NULL UNIQUE
        )
        """
    )

    # ── Programs ─────────────────────────────────────────────────────
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS programs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT    NOT NULL,
            department_id INTEGER NOT NULL,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE,
            UNIQUE (name, department_id)
        )
        """
    )

    # ── Research entries ─────────────────────────────────────────────
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS research (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            title         TEXT    NOT NULL,
            objectives    TEXT    NOT NULL,
            scope         TEXT    NOT NULL,
            year          INTEGER NOT NULL,
            status        TEXT    NOT NULL DEFAULT 'Approved',
            department_id INTEGER,
            program_id    INTEGER,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE SET NULL,
            FOREIGN KEY (program_id)    REFERENCES programs(id)    ON DELETE SET NULL
        )
        """
    )

    # ── Users ────────────────────────────────────────────────────────
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT    NOT NULL UNIQUE,
            password      TEXT    NOT NULL,
            role          TEXT    NOT NULL DEFAULT 'student',
            department_id INTEGER,
            program_id    INTEGER,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE SET NULL,
            FOREIGN KEY (program_id)    REFERENCES programs(id)    ON DELETE SET NULL
        )
        """
    )

    # ── Check history / logs ─────────────────────────────────────────
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS checks (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER,
            title      TEXT    NOT NULL,
            objectives TEXT,
            dept_id    INTEGER,
            verdict    TEXT,
            top_score  REAL,
            checked_at TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
            FOREIGN KEY (user_id)  REFERENCES users(id)       ON DELETE SET NULL,
            FOREIGN KEY (dept_id)  REFERENCES departments(id) ON DELETE SET NULL
        )
        """
    )

    # ── Group Panelists (panel assignments per group) ────────────────
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS group_panelists (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            group_id    INTEGER NOT NULL,
            panelist_id INTEGER NOT NULL,
            role        TEXT    NOT NULL DEFAULT 'member',
            FOREIGN KEY (group_id)    REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (panelist_id) REFERENCES users(id) ON DELETE CASCADE,
            UNIQUE (group_id, panelist_id)
        )
        """
    )

    conn.commit()

    # ── Column migrations (safe: add only if missing) ─────────────────
    cur.execute("PRAGMA table_info(users)")
    user_cols = {r[1] for r in cur.fetchall()}
    for col, typedef in [
        ("group_name",       "TEXT"),
        ("team_leader",      "TEXT"),
        ("members",          "TEXT"),   # JSON array of member names
        ("adviser",          "TEXT"),
        ("member_positions", "TEXT"),   # JSON array of {name, position} objects
    ]:
        if col not in user_cols:
            cur.execute(f"ALTER TABLE users ADD COLUMN {col} {typedef}")

    cur.execute("PRAGMA table_info(research)")
    research_cols = {r[1] for r in cur.fetchall()}
    if "submitted_by" not in research_cols:
        cur.execute(
            "ALTER TABLE research ADD COLUMN submitted_by INTEGER "
            "REFERENCES users(id) ON DELETE SET NULL"
        )
    if "comments" not in research_cols:
        cur.execute("ALTER TABLE research ADD COLUMN comments TEXT")
    for col, typedef in [
        ("research_agenda",      "TEXT"),
        ("research_gap",         "TEXT"),
        ("overview",             "TEXT"),
        ("purpose_statement",    "TEXT"),
        ("supporting_theories",  "TEXT"),
        ("supporting_literature","TEXT"),
        ("supporting_systems",   "TEXT"),
        ("references_text",      "TEXT"),
        ("benefits",             "TEXT"),
        ("limitations",          "TEXT"),
        ("target_users",         "TEXT"),
        ("sdgs",                 "TEXT"),
    ]:
        if col not in research_cols:
            cur.execute(f"ALTER TABLE research ADD COLUMN {col} {typedef}")

    conn.commit()

    # ── Seed STI West Negros University departments & programs ────────
    cur.execute("SELECT COUNT(*) FROM departments")
    if cur.fetchone()[0] == 0:
        dept_programs = {
            "CICT – College of Information and Communications Technology": [
                "Bachelor of Science in Computer Science",
                "Bachelor of Science in Information Technology",
            ],
            "CBMA – College of Business Management and Accountancy": [
                "Bachelor of Science in Business Administration",
                "Bachelor of Science in Accountancy",
                "Bachelor of Science in Entrepreneurship",
            ],
            "CCJE – College of Criminal Justice Education": [
                "Bachelor of Science in Criminology",
            ],
            "CED – College of Education": [
                "Bachelor of Elementary Education",
                "Bachelor of Secondary Education",
                "Bachelor of Physical Education",
            ],
            "CoE – College of Engineering": [
                "Bachelor of Science in Civil Engineering",
                "Bachelor of Science in Electrical Engineering",
                "Bachelor of Science in Electronics Engineering",
            ],
            "CHTM – College of Hospitality and Tourism Management": [
                "Bachelor of Science in Hospitality Management",
                "Bachelor of Science in Tourism Management",
            ],
            "CAS – College of Arts and Sciences": [
                "Bachelor of Arts in Communication",
                "Bachelor of Science in Psychology",
                "Bachelor of Science in Biology",
            ],
        }
        for dept_name, prog_list in dept_programs.items():
            cur.execute("INSERT INTO departments (name) VALUES (?)", (dept_name,))
            dept_id = cur.lastrowid
            for prog_name in prog_list:
                cur.execute(
                    "INSERT INTO programs (name, department_id) VALUES (?, ?)",
                    (prog_name, dept_id),
                )
        conn.commit()

    # ── Seed default users ────────────────────────────────────────────
    cur.execute("SELECT COUNT(*) FROM users")
    if cur.fetchone()[0] == 0:
        cur.execute("SELECT id FROM departments WHERE name LIKE 'CICT%'")
        row = cur.fetchone()
        cict_id = row[0] if row else None
        cur.execute(
            "SELECT id FROM programs WHERE name LIKE '%Computer Science%' AND department_id=?",
            (cict_id,),
        )
        row = cur.fetchone()
        cs_prog_id = row[0] if row else None

        default_users = [
            ("admin",     generate_password_hash("admin123"),    "admin",    None,    None),
            ("panelist1", generate_password_hash("panelist123"), "panelist", cict_id, cs_prog_id),
            ("student1",  generate_password_hash("student123"),  "student",  cict_id, cs_prog_id),
        ]
        cur.executemany(
            "INSERT INTO users (username, password, role, department_id, program_id) VALUES (?,?,?,?,?)",
            default_users,
        )
        conn.commit()

    # ── Seed research from dataset.json ───────────────────────────────
    cur.execute("SELECT COUNT(*) FROM research")
    if cur.fetchone()[0] == 0 and os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Build lookup maps  name→id  for depts and programs
        cur.execute("SELECT id, name FROM departments")
        dept_map = {r["name"]: r["id"] for r in cur.fetchall()}
        cur.execute("SELECT id, name, department_id FROM programs")
        prog_map = {}  # (dept_id, prog_name) → prog_id
        for r in cur.fetchall():
            prog_map[(r["department_id"], r["name"])] = r["id"]

        for rec in data:
            dept_name = rec.get("department", "")
            prog_name = rec.get("program", "")
            dept_id = dept_map.get(dept_name)
            prog_id = prog_map.get((dept_id, prog_name)) if dept_id else None
            cur.execute(
                """
                INSERT INTO research
                    (title, objectives, scope, year, status, department_id, program_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["title"], rec["objectives"], rec["scope"],
                    rec["year"], rec.get("status", "Approved"),
                    dept_id, prog_id,
                ),
            )
        conn.commit()

    conn.close()


# ══════════════════════════════════════════════════════════════════════
# DEPARTMENT helpers
# ══════════════════════════════════════════════════════════════════════

def get_all_dept_objects() -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM departments ORDER BY name")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_dept_by_id(dept_id: int) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM departments WHERE id=?", (dept_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def add_department(name: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO departments (name) VALUES (?)", (name,))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_department(dept_id: int, name: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE departments SET name=? WHERE id=?", (name, dept_id))
    conn.commit()
    conn.close()


def delete_department(dept_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM departments WHERE id=?", (dept_id,))
    conn.commit()
    conn.close()


# ══════════════════════════════════════════════════════════════════════
# PROGRAM helpers
# ══════════════════════════════════════════════════════════════════════

def get_all_programs(dept_id: int | None = None) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    if dept_id:
        cur.execute(
            """
            SELECT p.*, d.name AS department_name
            FROM programs p JOIN departments d ON p.department_id=d.id
            WHERE p.department_id=? ORDER BY p.name
            """,
            (dept_id,),
        )
    else:
        cur.execute(
            """
            SELECT p.*, d.name AS department_name
            FROM programs p JOIN departments d ON p.department_id=d.id
            ORDER BY d.name, p.name
            """
        )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_program_by_id(prog_id: int) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT p.*, d.name AS department_name
        FROM programs p JOIN departments d ON p.department_id=d.id
        WHERE p.id=?
        """,
        (prog_id,),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def add_program(name: str, dept_id: int) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO programs (name, department_id) VALUES (?, ?)", (name, dept_id)
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_program(prog_id: int, name: str, dept_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE programs SET name=?, department_id=? WHERE id=?",
        (name, dept_id, prog_id),
    )
    conn.commit()
    conn.close()


def delete_program(prog_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM programs WHERE id=?", (prog_id,))
    conn.commit()
    conn.close()


# ══════════════════════════════════════════════════════════════════════
# RESEARCH helpers
# ══════════════════════════════════════════════════════════════════════

def get_all_research(dept_id: int | None = None, prog_id: int | None = None) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    query = """
        SELECT r.*,
               d.name AS department_name,
               p.name AS program_name
        FROM research r
        LEFT JOIN departments d ON r.department_id = d.id
        LEFT JOIN programs    p ON r.program_id    = p.id
        WHERE 1=1
    """
    params = []
    if dept_id:
        query += " AND r.department_id = ?"
        params.append(dept_id)
    if prog_id:
        query += " AND r.program_id = ?"
        params.append(prog_id)
    query += " ORDER BY r.year DESC"
    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_research_by_id(entry_id: int) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT r.*,
               d.name AS department_name,
               p.name AS program_name
        FROM research r
        LEFT JOIN departments d ON r.department_id = d.id
        LEFT JOIN programs    p ON r.program_id    = p.id
        WHERE r.id = ?
        """,
        (entry_id,),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def add_research(title, objectives, scope, year, status, dept_id, prog_id,
                 submitted_by=None) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO research
            (title, objectives, scope, year, status, department_id, program_id, submitted_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (title, objectives, scope, year, status,
         dept_id if dept_id else None,
         prog_id if prog_id else None,
         submitted_by),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_research(entry_id, title, objectives, scope, year, status, dept_id, prog_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE research
        SET title=?, objectives=?, scope=?, year=?, status=?,
            department_id=?, program_id=?
        WHERE id=?
        """,
        (title, objectives, scope, year, status,
         dept_id if dept_id else None,
         prog_id if prog_id else None,
         entry_id),
    )
    conn.commit()
    conn.close()


def delete_research(entry_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM research WHERE id = ?", (entry_id,))
    conn.commit()
    conn.close()


# ══════════════════════════════════════════════════════════════════════
# USER helpers
# ══════════════════════════════════════════════════════════════════════

def get_user(username: str) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT u.*,
               d.name AS department_name,
               p.name AS program_name
        FROM users u
        LEFT JOIN departments d ON u.department_id = d.id
        LEFT JOIN programs    p ON u.program_id    = p.id
        WHERE u.username = ?
        """,
        (username,),
    )
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_users() -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT u.id, u.username, u.role, u.department_id, u.program_id,
               u.group_name, u.team_leader, u.members, u.adviser,
               d.name AS department_name, p.name AS program_name
        FROM users u
        LEFT JOIN departments d ON u.department_id = d.id
        LEFT JOIN programs    p ON u.program_id    = p.id
        ORDER BY u.role, u.username
        """
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_user_by_id(user_id: int) -> dict | None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id=?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def add_user(username: str, password: str, role: str,
             dept_id: int | None, prog_id: int | None) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (username, password, role, department_id, program_id) VALUES (?,?,?,?,?)",
        (username, generate_password_hash(password), role, dept_id, prog_id),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def delete_user(user_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id=?", (user_id,))
    conn.commit()
    conn.close()


def update_user_password(user_id: int, new_password: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE users SET password=? WHERE id=?", (generate_password_hash(new_password), user_id))
    conn.commit()
    conn.close()


# ══════════════════════════════════════════════════════════════════════
# COORDINATOR / GROUP helpers
# ══════════════════════════════════════════════════════════════════════

def get_groups_by_dept(dept_id: int) -> list[dict]:
    """Return all student-group accounts in a department."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT u.id, u.username, u.group_name, u.team_leader, u.members, u.adviser,
               u.department_id, u.program_id, p.name AS program_name
        FROM users u
        LEFT JOIN programs p ON u.program_id = p.id
        WHERE u.role = 'student' AND u.department_id = ?
        ORDER BY u.group_name
        """,
        (dept_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_group_user(username: str, password: str, dept_id: int,
                   prog_id: int | None, group_name: str,
                   team_leader: str, members_json: str, adviser: str) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO users
            (username, password, role, department_id, program_id,
             group_name, team_leader, members, adviser)
        VALUES (?, ?, 'student', ?, ?, ?, ?, ?, ?)
        """,
        (username, generate_password_hash(password), dept_id, prog_id if prog_id else None,
         group_name, team_leader, members_json, adviser),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_group(user_id: int, username: str, prog_id: int | None,
                  group_name: str, team_leader: str,
                  members_json: str, adviser: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE users
        SET username=?, program_id=?, group_name=?, team_leader=?, members=?, adviser=?
        WHERE id=?
        """,
        (username, prog_id if prog_id else None,
         group_name, team_leader, members_json, adviser, user_id),
    )
    conn.commit()
    conn.close()


def count_submissions_by_group(user_id: int) -> int:
    """Count how many proposals this group has submitted."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM research WHERE submitted_by = ?", (user_id,)
    )
    count = cur.fetchone()[0]
    conn.close()
    return count


def submit_research(title: str, objectives: str, scope: str,
                    year: int, dept_id: int, prog_id: int | None,
                    submitted_by: int) -> int:
    """Insert a proposal with status='Pending', returning its id."""
    return add_research(title, objectives, scope, year, "Pending",
                        dept_id, prog_id, submitted_by=submitted_by)


def set_research_status(entry_id: int, status: str):
    """Update just the status field of a research entry."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE research SET status=? WHERE id=?", (status, entry_id))
    conn.commit()
    conn.close()


# ══════════════════════════════════════════════════════════════════════
# GROUP PANELIST helpers
# ══════════════════════════════════════════════════════════════════════

def get_panelists_by_dept(dept_id: int) -> list[dict]:
    """Return all panelist accounts in a department."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, username FROM users WHERE role='panelist' AND department_id=? ORDER BY username",
        (dept_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def assign_group_panelists(group_id: int, chairman_id: int | None, member_ids: list[int]):
    """Replace all panel assignments for a group with the new set."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM group_panelists WHERE group_id=?", (group_id,))
    if chairman_id:
        cur.execute(
            "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,'chairman')",
            (group_id, chairman_id),
        )
    for pid in member_ids:
        if pid != chairman_id:
            cur.execute(
                "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,'member')",
                (group_id, pid),
            )
    conn.commit()
    conn.close()


def get_group_panelists(group_id: int) -> list[dict]:
    """Return panelists assigned to a group with their role and username."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT gp.panelist_id, gp.role, u.username
        FROM group_panelists gp
        JOIN users u ON gp.panelist_id = u.id
        WHERE gp.group_id = ?
        ORDER BY gp.role DESC, u.username
        """,
        (group_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_assigned_groups_for_panelist(panelist_id: int) -> list[dict]:
    """Return groups assigned to a panelist, with the panelist's role."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT u.id, u.username, u.group_name, u.team_leader, u.program_id,
               p.name AS program_name, gp.role AS panel_role
        FROM group_panelists gp
        JOIN users u ON gp.group_id = u.id
        LEFT JOIN programs p ON u.program_id = p.id
        WHERE gp.panelist_id = ?
        ORDER BY gp.role DESC, u.group_name
        """,
        (panelist_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_submissions_by_group(user_id: int) -> list[dict]:
    """Return all proposals submitted by a student group, oldest first (by id)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT r.id, r.title, r.objectives, r.scope, r.year, r.status, r.comments,
               r.research_agenda, r.research_gap, r.overview, r.purpose_statement,
               r.supporting_theories, r.supporting_literature, r.supporting_systems,
               r.references_text, r.benefits, r.limitations, r.target_users, r.sdgs,
               p.name AS program_name
        FROM research r
        LEFT JOIN programs p ON r.program_id = p.id
        WHERE r.submitted_by = ?
        ORDER BY r.id ASC
        """,
        (user_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def update_proposal_comment(entry_id: int, comment: str):
    """Update the comments/recommendations on a research proposal."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE research SET comments=? WHERE id=?", (comment, entry_id))
    conn.commit()
    conn.close()


def update_proposal_details(
    entry_id: int,
    research_agenda: str,
    research_gap: str,
    overview: str,
    purpose_statement: str,
    supporting_theories: str,
    supporting_literature: str,
    supporting_systems: str,
    references_text: str,
    benefits: str,
    limitations: str,
    target_users: str,
    sdgs: str,
):
    """Student fills in the detailed proposal fields for a submitted research entry."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE research SET
            research_agenda=?, research_gap=?, overview=?, purpose_statement=?,
            supporting_theories=?, supporting_literature=?, supporting_systems=?,
            references_text=?, benefits=?, limitations=?, target_users=?, sdgs=?
        WHERE id=?
        """,
        (
            research_agenda, research_gap, overview, purpose_statement,
            supporting_theories, supporting_literature, supporting_systems,
            references_text, benefits, limitations, target_users, sdgs,
            entry_id,
        ),
    )
    conn.commit()
    conn.close()


def update_group_profile(user_id: int, adviser: str, member_positions_json: str):
    """Student updates their own adviser and member position details."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE users SET adviser=?, member_positions=? WHERE id=?",
        (adviser, member_positions_json, user_id),
    )
    conn.commit()
    conn.close()


def get_research_by_dept_with_submitter(dept_id: int) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT r.*,
               d.name  AS department_name,
               p.name  AS program_name,
               u.group_name AS submitter_group
        FROM research r
        LEFT JOIN departments d ON r.department_id = d.id
        LEFT JOIN programs    p ON r.program_id    = p.id
        LEFT JOIN users       u ON r.submitted_by  = u.id
        WHERE r.department_id = ?
        ORDER BY r.year DESC, r.id DESC
        """,
        (dept_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


# ══════════════════════════════════════════════════════════════════════
# CHECK HISTORY helpers
# ══════════════════════════════════════════════════════════════════════

def log_check(user_id: int | None, title: str, objectives: str,
             dept_id: int | None, verdict: str, top_score: float):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(
        """
        INSERT INTO checks (user_id, title, objectives, dept_id, verdict, top_score)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, title, objectives, dept_id, verdict, round(top_score, 2)),
    )
    conn.commit()
    conn.close()


def get_checks_by_user(user_id: int, limit: int = 20) -> list[dict]:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(
        """
        SELECT c.*, d.name AS dept_name
        FROM checks c
        LEFT JOIN departments d ON c.dept_id = d.id
        WHERE c.user_id = ?
        ORDER BY c.id DESC
        LIMIT ?
        """,
        (user_id, limit),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_all_checks(limit: int = 200) -> list[dict]:
    """All checks across all users — for admin history view."""
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(
        """
        SELECT c.*, d.name AS dept_name, u.username
        FROM checks c
        LEFT JOIN departments d ON c.dept_id  = d.id
        LEFT JOIN users       u ON c.user_id  = u.id
        ORDER BY c.id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_rejected_research(dept_id: int | None = None) -> list[dict]:
    """Return only Rejected research entries, optionally filtered by dept."""
    conn = get_connection()
    cur = conn.cursor()
    query = """
        SELECT r.*,
               d.name AS department_name,
               p.name AS program_name
        FROM research r
        LEFT JOIN departments d ON r.department_id = d.id
        LEFT JOIN programs    p ON r.program_id    = p.id
        WHERE r.status = 'Rejected'
    """
    params = []
    if dept_id:
        query += " AND r.department_id = ?"
        params.append(dept_id)
    query += " ORDER BY r.year DESC"
    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


# Legacy: used in some templates for plain text lists
def get_all_departments() -> list[str]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM departments ORDER BY name")
    rows = [r[0] for r in cur.fetchall()]
    conn.close()
    return rows
