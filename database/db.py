"""
Database initialisation and helper functions.
Supports: departments, programs, research entries, users.
"""

import sqlite3
import json
import os
import time
import threading
from contextlib import contextmanager
from werkzeug.security import generate_password_hash

from ui_meta import STATUS_DRAFT, STATUS_UNDER_REVIEW, get_proposal_section_label

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "db.sqlite")
DATASET_PATH = os.path.join(os.path.dirname(BASE_DIR), "dataset.json")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def get_db():
    """Context-managed database connection — guarantees close on exit."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


# ── Simple TTL cache for hot queries ─────────────────────────────────
_cache_lock = threading.Lock()
_research_cache: dict[tuple, tuple[float, list]] = {}   # key → (ts, data)
_RESEARCH_TTL = 30  # seconds


def invalidate_research_cache():
    """Call after any write to the research table."""
    with _cache_lock:
        _research_cache.clear()


def init_db():
    """Create tables and seed initial data."""
    with get_db() as conn:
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

        # Normalize legacy review rows to the current workflow status.
        cur.execute(
            "UPDATE research SET status=? WHERE status='Pending'",
            (STATUS_UNDER_REVIEW,),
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

        # ── Sections (per department + year) ────────────────────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sections (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT    NOT NULL,
                year          INTEGER NOT NULL,
                department_id INTEGER NOT NULL,
                FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE
            )
            """
        )

        # ── Coordinator ↔ Program assignments (many-to-many) ─────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS coordinator_programs (
                coordinator_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                program_id     INTEGER NOT NULL REFERENCES programs(id) ON DELETE CASCADE,
                PRIMARY KEY (coordinator_id, program_id)
            )
            """
        )

        # ── Submission Deadlines (per department) ────────────────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS deadlines (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                department_id INTEGER NOT NULL UNIQUE,
                deadline_date TEXT    NOT NULL,
                label         TEXT    DEFAULT 'Submission Deadline',
                created_by    INTEGER,
                FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE,
                FOREIGN KEY (created_by)    REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )

        # ── Activity Log ─────────────────────────────────────────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_log (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER,
                role       TEXT,
                action     TEXT    NOT NULL,
                target     TEXT,
                detail     TEXT,
                dept_id    INTEGER,
                logged_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
                FOREIGN KEY (dept_id) REFERENCES departments(id) ON DELETE SET NULL
            )
            """
        )

        # ── Group Reply Messages on rejections ───────────────────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS proposal_messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                research_id INTEGER NOT NULL,
                sender_id   INTEGER,
                sender_role TEXT,
                section_key TEXT,
                message     TEXT    NOT NULL,
                sent_at     TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (research_id) REFERENCES research(id) ON DELETE CASCADE,
                FOREIGN KEY (sender_id)   REFERENCES users(id)    ON DELETE SET NULL
            )
            """
        )

        # ── Panel votes (one vote per panelist per proposal) ────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS panel_votes (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                research_id      INTEGER NOT NULL,
                panelist_id      INTEGER NOT NULL,
                vote             TEXT    NOT NULL CHECK (vote IN ('Approved', 'Rejected')),
                comment          TEXT,
                rejection_reason TEXT,
                created_at       TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                updated_at       TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (research_id) REFERENCES research(id) ON DELETE CASCADE,
                FOREIGN KEY (panelist_id) REFERENCES users(id)    ON DELETE CASCADE,
                UNIQUE (research_id, panelist_id)
            )
            """
        )

        # ── Chairman notifications for live panel decisions ─────────────
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS panel_notifications (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL,
                group_id    INTEGER NOT NULL,
                research_id INTEGER NOT NULL,
                message     TEXT    NOT NULL,
                seen        INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (user_id)     REFERENCES users(id)    ON DELETE CASCADE,
                FOREIGN KEY (group_id)    REFERENCES users(id)    ON DELETE CASCADE,
                FOREIGN KEY (research_id) REFERENCES research(id) ON DELETE CASCADE
            )
            """
        )

        # ── Rejection Archive (preserves rejected titles after revision) ──
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rejection_archive (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                research_id   INTEGER,
                title         TEXT    NOT NULL,
                objectives    TEXT,
                scope         TEXT,
                comments      TEXT,
                department_id INTEGER,
                program_id    INTEGER,
                submitted_by  INTEGER,
                archived_at   TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE SET NULL,
                FOREIGN KEY (program_id)    REFERENCES programs(id)    ON DELETE SET NULL,
                FOREIGN KEY (submitted_by)  REFERENCES users(id)       ON DELETE SET NULL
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
            ("email",            "TEXT DEFAULT ''"),
            ("full_name",        "TEXT DEFAULT ''"),
            ("reset_token",      "TEXT DEFAULT NULL"),
            ("reset_token_expires", "TEXT DEFAULT NULL"),
            ("avatar",            "TEXT DEFAULT NULL"),
            ("year",              "INTEGER"),
            ("section_id",        "INTEGER REFERENCES sections(id) ON DELETE SET NULL"),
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
            ("contribution",         "TEXT"),
            ("rejection_reason",     "TEXT"),
        ]:
            if col not in research_cols:
                cur.execute(f"ALTER TABLE research ADD COLUMN {col} {typedef}")

        cur.execute("PRAGMA table_info(proposal_messages)")
        proposal_message_cols = {r[1] for r in cur.fetchall()}
        if "section_key" not in proposal_message_cols:
            cur.execute("ALTER TABLE proposal_messages ADD COLUMN section_key TEXT")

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

        # ── Seed default users (dev/testing only) ─────────────────────────
        cur.execute("SELECT COUNT(*) FROM users")
        if cur.fetchone()[0] == 0 and os.environ.get("FLASK_ENV") != "production":
            cur.execute("SELECT id FROM departments WHERE name LIKE 'CICT%'")
            row = cur.fetchone()
            cict_id = row[0] if row else None
            cur.execute(
                "SELECT id FROM programs WHERE name LIKE '%Computer Science%' AND department_id=?",
                (cict_id,),
            )
            row = cur.fetchone()
            cs_prog_id = row[0] if row else None
            cur.execute(
                "SELECT id FROM programs WHERE name LIKE '%Information Technology%' AND department_id=?",
                (cict_id,),
            )
            row = cur.fetchone()
            it_prog_id = row[0] if row else None

            default_users = [
                ("admin",        generate_password_hash("admin123"),       "dept_admin",   cict_id, None),
                ("coordinator1", generate_password_hash("coord123"),       "coordinator",  cict_id, None),
                ("panelist1",    generate_password_hash("panelist123"),    "panelist",     cict_id, cs_prog_id),
                ("panelist2",    generate_password_hash("panelist123"),    "panelist",     cict_id, it_prog_id),
                ("student1",     generate_password_hash("student123"),     "student",      cict_id, cs_prog_id),
                ("student2",     generate_password_hash("student123"),     "student",      cict_id, it_prog_id),
            ]
            cur.executemany(
                "INSERT INTO users (username, password, role, department_id, program_id) VALUES (?,?,?,?,?)",
                default_users,
            )
            conn.commit()

            # ── Set up student groups with proper metadata ────────────────
            import json as _json
            cur.execute("SELECT id FROM users WHERE username='student1'")
            s1_id = cur.fetchone()[0]
            cur.execute("SELECT id FROM users WHERE username='student2'")
            s2_id = cur.fetchone()[0]

            cur.execute(
                "UPDATE users SET group_name=?, team_leader=?, members=?, adviser=? WHERE id=?",
                ("Group Alpha", "Juan Dela Cruz",
                 _json.dumps(["Juan Dela Cruz", "Maria Santos", "Pedro Reyes"]),
                 "Dr. Ana Lim", s1_id),
            )
            cur.execute(
                "UPDATE users SET group_name=?, team_leader=?, members=?, adviser=? WHERE id=?",
                ("Group Bravo", "Jose Rizal",
                 _json.dumps(["Jose Rizal", "Andres Bonifacio", "Emilio Aguinaldo"]),
                 "Dr. Ramon Cruz", s2_id),
            )
            conn.commit()

            # ── Assign panelists to student groups ────────────────────────
            cur.execute("SELECT id FROM users WHERE username='panelist1'")
            p1_id = cur.fetchone()[0]
            cur.execute("SELECT id FROM users WHERE username='panelist2'")
            p2_id = cur.fetchone()[0]

            # panelist1 is chairman for Group Alpha, member for Group Bravo
            # panelist2 is chairman for Group Bravo, member for Group Alpha
            cur.execute(
                "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,?)",
                (s1_id, p1_id, "chairman"),
            )
            cur.execute(
                "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,?)",
                (s1_id, p2_id, "member"),
            )
            cur.execute(
                "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,?)",
                (s2_id, p2_id, "chairman"),
            )
            cur.execute(
                "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,?)",
                (s2_id, p1_id, "member"),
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



# ══════════════════════════════════════════════════════════════════════
# DEPARTMENT helpers
# ══════════════════════════════════════════════════════════════════════

def get_all_dept_objects() -> list[dict]:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM departments ORDER BY name")
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def get_dept_by_id(dept_id: int) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM departments WHERE id=?", (dept_id,))
        row = cur.fetchone()
        return dict(row) if row else None


def add_department(name: str) -> int:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("INSERT INTO departments (name) VALUES (?)", (name,))
        conn.commit()
        new_id = cur.lastrowid
        return new_id


def update_department(dept_id: int, name: str):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE departments SET name=? WHERE id=?", (name, dept_id))
        conn.commit()


def delete_department(dept_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM departments WHERE id=?", (dept_id,))
        conn.commit()


# ══════════════════════════════════════════════════════════════════════
# PROGRAM helpers
# ══════════════════════════════════════════════════════════════════════

def get_all_programs(dept_id: int | None = None) -> list[dict]:
    with get_db() as conn:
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
        return rows


def get_program_by_id(prog_id: int) -> dict | None:
    with get_db() as conn:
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
        return dict(row) if row else None


def add_program(name: str, dept_id: int) -> int:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO programs (name, department_id) VALUES (?, ?)", (name, dept_id)
        )
        conn.commit()
        new_id = cur.lastrowid
        return new_id


def update_program(prog_id: int, name: str, dept_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE programs SET name=?, department_id=? WHERE id=?",
            (name, dept_id, prog_id),
        )
        conn.commit()


def delete_program(prog_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM programs WHERE id=?", (prog_id,))
        conn.commit()


# ══════════════════════════════════════════════════════════════════════
# RESEARCH helpers
# ══════════════════════════════════════════════════════════════════════

def get_all_research(dept_id: int | None = None, prog_id: int | None = None) -> list[dict]:
    cache_key = (dept_id, prog_id)
    now = time.monotonic()
    with _cache_lock:
        cached = _research_cache.get(cache_key)
        if cached and now - cached[0] < _RESEARCH_TTL:
            return cached[1]
    with get_db() as conn:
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
        with _cache_lock:
            _research_cache[cache_key] = (now, rows)
        return rows


def get_research_by_id(entry_id: int) -> dict | None:
    with get_db() as conn:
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
        return dict(row) if row else None


def add_research(title, objectives, scope, year, status, dept_id, prog_id,
                 submitted_by=None) -> int:
    with get_db() as conn:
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
        invalidate_research_cache()
        return new_id


def update_research(entry_id, title, objectives, scope, year, status, dept_id, prog_id):
    with get_db() as conn:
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
        invalidate_research_cache()


def delete_research(entry_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM research WHERE id = ?", (entry_id,))
        conn.commit()
        invalidate_research_cache()


# ══════════════════════════════════════════════════════════════════════
# USER helpers
# ══════════════════════════════════════════════════════════════════════

def get_user(username: str) -> dict | None:
    with get_db() as conn:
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
        return dict(row) if row else None


def get_all_users() -> list[dict]:
    with get_db() as conn:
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
        return rows


def get_user_by_id(user_id: int) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE id=?", (user_id,))
        row = cur.fetchone()
        return dict(row) if row else None


def add_user(username: str, password: str, role: str,
             dept_id: int | None, prog_id: int | None) -> int:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO users (username, password, role, department_id, program_id) VALUES (?,?,?,?,?)",
            (username, generate_password_hash(password), role, dept_id, prog_id),
        )
        conn.commit()
        new_id = cur.lastrowid
        return new_id


def delete_user(user_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM users WHERE id=?", (user_id,))
        conn.commit()


def update_user_password(user_id: int, new_password: str):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE users SET password=? WHERE id=?", (generate_password_hash(new_password), user_id))
        conn.commit()


def get_user_by_email(email: str) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),))
        row = cur.fetchone()
        return dict(row) if row else None


def set_reset_token(user_id: int, token: str, expires: str):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE users SET reset_token=?, reset_token_expires=? WHERE id=?",
            (token, expires, user_id),
        )
        conn.commit()


def clear_reset_token(user_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE users SET reset_token=NULL, reset_token_expires=NULL WHERE id=?",
            (user_id,),
        )
        conn.commit()


def update_user_profile(user_id: int, full_name: str, email: str):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE users SET full_name=?, email=? WHERE id=?",
            (full_name.strip(), email.strip().lower(), user_id),
        )
        conn.commit()


# ══════════════════════════════════════════════════════════════════════
# COORDINATOR / GROUP helpers
# ══════════════════════════════════════════════════════════════════════

def get_groups_by_dept(dept_id: int,
                       program_ids: list[int] | None = None) -> list[dict]:
    """Return student-group accounts in a department, optionally filtered by program."""
    with get_db() as conn:
        cur = conn.cursor()
        if program_ids:
            placeholders = ",".join("?" * len(program_ids))
            cur.execute(
                f"""
                SELECT u.id, u.username, u.group_name, u.team_leader, u.members, u.adviser,
                       u.department_id, u.program_id, u.year, u.section_id, p.name AS program_name
                FROM users u
                LEFT JOIN programs p ON u.program_id = p.id
                WHERE u.role = 'student' AND u.department_id = ?
                  AND (u.program_id IN ({placeholders}) OR u.program_id IS NULL)
                ORDER BY u.group_name
                """,
                (dept_id, *program_ids),
            )
        else:
            cur.execute(
                """
                SELECT u.id, u.username, u.group_name, u.team_leader, u.members, u.adviser,
                       u.department_id, u.program_id, u.year, u.section_id, p.name AS program_name
                FROM users u
                LEFT JOIN programs p ON u.program_id = p.id
                WHERE u.role = 'student' AND u.department_id = ?
                ORDER BY u.group_name
                """,
                (dept_id,),
            )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def add_group_user(username: str, password: str, dept_id: int,
                   prog_id: int | None, group_name: str,
                   team_leader: str, members_json: str, adviser: str,
                   year: int | None = None,
                   section_id: int | None = None) -> int:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO users
                (username, password, role, department_id, program_id,
                 group_name, team_leader, members, adviser, year, section_id)
            VALUES (?, ?, 'student', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (username, generate_password_hash(password), dept_id, prog_id if prog_id else None,
             group_name, team_leader, members_json, adviser, year,
             section_id if section_id else None),
        )
        conn.commit()
        new_id = cur.lastrowid
        return new_id


def update_group(user_id: int, username: str, prog_id: int | None,
                  group_name: str, team_leader: str,
                  members_json: str, adviser: str,
                  year: int | None = None,
                  section_id: int | None = None):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE users
            SET username=?, program_id=?, group_name=?, team_leader=?, members=?,
                adviser=?, year=?, section_id=?
            WHERE id=?
            """,
            (username, prog_id if prog_id else None,
             group_name, team_leader, members_json, adviser, year,
             section_id if section_id else None, user_id),
        )
        conn.commit()


def count_submissions_by_group(user_id: int) -> int:
    """Count how many proposals this group has submitted."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM research WHERE submitted_by = ?", (user_id,)
        )
        count = cur.fetchone()[0]
        return count


def batch_count_submissions(group_ids: list[int]) -> dict[int, int]:
    """Return {group_id: submission_count} for all given group IDs in one query."""
    if not group_ids:
        return {}
    with get_db() as conn:
        cur = conn.cursor()
        placeholders = ",".join("?" * len(group_ids))
        cur.execute(
            f"SELECT submitted_by, COUNT(*) FROM research "
            f"WHERE submitted_by IN ({placeholders}) GROUP BY submitted_by",
            group_ids,
        )
        result = {row[0]: row[1] for row in cur.fetchall()}
        return result


def batch_get_group_panelists(group_ids: list[int]) -> dict[int, list[dict]]:
    """Return {group_id: [panelist_dicts]} for all given group IDs in one query."""
    if not group_ids:
        return {}
    with get_db() as conn:
        cur = conn.cursor()
        placeholders = ",".join("?" * len(group_ids))
        cur.execute(
            f"""
            SELECT gp.group_id, gp.panelist_id, gp.role,
                   u.username, u.full_name, u.avatar
            FROM group_panelists gp
            JOIN users u ON gp.panelist_id = u.id
            WHERE gp.group_id IN ({placeholders})
            ORDER BY gp.group_id, gp.role DESC, u.username
            """,
            group_ids,
        )
        result: dict[int, list[dict]] = {gid: [] for gid in group_ids}
        for row in cur.fetchall():
            d = dict(row)
            gid = d.pop("group_id")
            result[gid].append(d)
        return result


def batch_get_coordinator_programs(coord_ids: list[int]) -> dict[int, list[int]]:
    """Return {coordinator_id: [program_ids]} for all given coordinator IDs."""
    if not coord_ids:
        return {}
    with get_db() as conn:
        cur = conn.cursor()
        placeholders = ",".join("?" * len(coord_ids))
        cur.execute(
            f"SELECT coordinator_id, program_id FROM coordinator_programs "
            f"WHERE coordinator_id IN ({placeholders})",
            coord_ids,
        )
        result: dict[int, list[int]] = {cid: [] for cid in coord_ids}
        for row in cur.fetchall():
            result[row[0]].append(row[1])
        return result


# ══════════════════════════════════════════════════════════════════════
# SECTION helpers
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# COORDINATOR ↔ PROGRAM helpers
# ══════════════════════════════════════════════════════════════════════

def get_coordinator_programs(coord_id: int) -> list[dict]:
    """Return programs assigned to a coordinator: [{id, name}, ...]"""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT p.id, p.name
            FROM coordinator_programs cp
            JOIN programs p ON cp.program_id = p.id
            WHERE cp.coordinator_id = ?
            ORDER BY p.name
            """,
            (coord_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def set_coordinator_programs(coord_id: int, program_ids: list[int]):
    """Replace all program assignments for a coordinator."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM coordinator_programs WHERE coordinator_id = ?", (coord_id,))
        for pid in program_ids:
            cur.execute(
                "INSERT OR IGNORE INTO coordinator_programs (coordinator_id, program_id) VALUES (?,?)",
                (coord_id, pid),
            )
        conn.commit()


def get_sections_by_dept(dept_id: int) -> list[dict]:
    """Return all sections for a department, ordered newest year first then by name."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM sections
            WHERE department_id = ?
            ORDER BY year DESC, name ASC
            """,
            (dept_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def add_section(name: str, year: int, dept_id: int) -> int:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO sections (name, year, department_id) VALUES (?, ?, ?)",
            (name, year, dept_id),
        )
        conn.commit()
        new_id = cur.lastrowid
        return new_id


def delete_section(section_id: int, dept_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        # Unassign groups in this section first
        cur.execute(
            "UPDATE users SET section_id = NULL WHERE section_id = ? AND department_id = ?",
            (section_id, dept_id),
        )
        cur.execute(
            "DELETE FROM sections WHERE id = ? AND department_id = ?",
            (section_id, dept_id),
        )
        conn.commit()


def get_section_by_id(section_id: int) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM sections WHERE id = ?", (section_id,))
        row = cur.fetchone()
        return dict(row) if row else None


def submit_research(title: str, objectives: str, scope: str,
                    year: int, dept_id: int, prog_id: int | None,
                    submitted_by: int) -> int:
    """Insert a proposal with status='Draft', returning its id."""
    return add_research(title, objectives, scope, year, "Draft",
                        dept_id, prog_id, submitted_by=submitted_by)


def set_research_status(entry_id: int, status: str):
    """Update just the status field of a research entry."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE research SET status=? WHERE id=?", (status, entry_id))
        conn.commit()
        invalidate_research_cache()


def set_rejection_reason(entry_id: int, reason: str | None):
    """Store the structured rejection reason for a research proposal."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE research SET rejection_reason=? WHERE id=?", (reason, entry_id))
        conn.commit()
        invalidate_research_cache()


# ══════════════════════════════════════════════════════════════════════
# GROUP PANELIST helpers
# ══════════════════════════════════════════════════════════════════════

def get_panelists_by_dept(dept_id: int) -> list[dict]:
    """Return all panelist accounts in a department."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, username, full_name FROM users WHERE role='panelist' AND department_id=? ORDER BY username",
            (dept_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def assign_group_panelists(group_id: int, chairman_id: int | None, member_ids: list[int]):
    """Replace all panel assignments for a group with the new set."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM group_panelists WHERE group_id=?", (group_id,))
        assigned_ids: list[int] = []
        if chairman_id:
            assigned_ids.append(chairman_id)
            cur.execute(
                "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,'chairman')",
                (group_id, chairman_id),
            )
        for pid in member_ids:
            if pid != chairman_id:
                assigned_ids.append(pid)
                cur.execute(
                    "INSERT OR IGNORE INTO group_panelists (group_id, panelist_id, role) VALUES (?,?,'member')",
                    (group_id, pid),
                )

        # Drop stale votes from panelists no longer assigned to this group.
        if assigned_ids:
            placeholders = ",".join("?" for _ in assigned_ids)
            cur.execute(
                f"""
                DELETE FROM panel_votes
                WHERE research_id IN (SELECT id FROM research WHERE submitted_by=?)
                  AND panelist_id NOT IN ({placeholders})
                """,
                (group_id, *assigned_ids),
            )
        else:
            cur.execute(
                "DELETE FROM panel_votes WHERE research_id IN (SELECT id FROM research WHERE submitted_by=?)",
                (group_id,),
            )
        conn.commit()


def get_group_panelists(group_id: int) -> list[dict]:
    """Return panelists assigned to a group with their role and username."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT gp.panelist_id, gp.role, u.username, u.full_name, u.avatar
            FROM group_panelists gp
            JOIN users u ON gp.panelist_id = u.id
            WHERE gp.group_id = ?
            ORDER BY CASE gp.role WHEN 'chairman' THEN 0 ELSE 1 END,
                     COALESCE(NULLIF(u.full_name, ''), u.username)
            """,
            (group_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def get_group_chairman(group_id: int) -> dict | None:
    """Return the chairman assigned to a group, if any."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT gp.panelist_id, gp.role, u.username, u.full_name, u.avatar
            FROM group_panelists gp
            JOIN users u ON gp.panelist_id = u.id
            WHERE gp.group_id = ? AND gp.role = 'chairman'
            LIMIT 1
            """,
            (group_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None


def save_panel_vote(
    research_id: int,
    panelist_id: int,
    vote: str,
    comment: str = "",
    rejection_reason: str | None = None,
):
    """Create or update a panelist vote for a proposal."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM panel_votes WHERE research_id=? AND panelist_id=?",
            (research_id, panelist_id),
        )
        existing = cur.fetchone()
        payload = (vote, comment or None, rejection_reason, research_id, panelist_id)
        if existing:
            cur.execute(
                """
                UPDATE panel_votes
                SET vote=?, comment=?, rejection_reason=?,
                    updated_at=datetime('now', 'localtime')
                WHERE research_id=? AND panelist_id=?
                """,
                payload,
            )
        else:
            cur.execute(
                """
                INSERT INTO panel_votes (research_id, panelist_id, vote, comment, rejection_reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                (research_id, panelist_id, vote, comment or None, rejection_reason),
            )
        conn.commit()


def get_panel_votes_for_research(research_id: int) -> list[dict]:
    """Return recorded panel votes for a proposal, including panel role metadata."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT pv.panelist_id, pv.vote, pv.comment, pv.rejection_reason,
                   pv.created_at, pv.updated_at,
                   u.username, u.full_name, u.avatar,
                   COALESCE(gp.role, 'member') AS panel_role
            FROM panel_votes pv
            JOIN users u ON pv.panelist_id = u.id
            LEFT JOIN research r ON r.id = pv.research_id
            LEFT JOIN group_panelists gp
                   ON gp.group_id = r.submitted_by AND gp.panelist_id = pv.panelist_id
            WHERE pv.research_id = ?
            ORDER BY CASE COALESCE(gp.role, 'member') WHEN 'chairman' THEN 0 ELSE 1 END,
                     COALESCE(NULLIF(u.full_name, ''), u.username),
                     pv.id
            """,
            (research_id,),
        )
        return [dict(r) for r in cur.fetchall()]


def get_panel_vote_counts(research_id: int) -> dict[str, int]:
    """Count approve and reject votes for a proposal."""
    counts = {"Approved": 0, "Rejected": 0}
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT vote, COUNT(*) AS cnt FROM panel_votes WHERE research_id=? GROUP BY vote",
            (research_id,),
        )
        for row in cur.fetchall():
            counts[row[0]] = row[1]
    return counts


def add_panel_notification(user_id: int, group_id: int, research_id: int, message: str):
    """Queue a notification for a panelist, typically the chairman."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO panel_notifications (user_id, group_id, research_id, message)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, group_id, research_id, message),
        )
        conn.commit()


def get_unread_panel_notifications(user_id: int, limit: int = 20) -> list[dict]:
    """Return unread panel notifications for a user in oldest-first order."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT pn.id, pn.user_id, pn.group_id, pn.research_id, pn.message, pn.created_at,
                   r.title AS research_title,
                   u.group_name, u.username AS group_username
            FROM panel_notifications pn
            LEFT JOIN research r ON r.id = pn.research_id
            LEFT JOIN users u ON u.id = pn.group_id
            WHERE pn.user_id = ? AND pn.seen = 0
            ORDER BY pn.id ASC
            LIMIT ?
            """,
            (user_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]


def mark_panel_notifications_seen(user_id: int, notification_ids: list[int]):
    """Mark the given panel notifications as seen for a user."""
    if not notification_ids:
        return
    placeholders = ",".join("?" for _ in notification_ids)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            f"UPDATE panel_notifications SET seen=1 WHERE user_id=? AND id IN ({placeholders})",
            (user_id, *notification_ids),
        )
        conn.commit()


def get_assigned_groups_for_panelist(panelist_id: int) -> list[dict]:
    """Return groups assigned to a panelist, with the panelist's role."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT u.id, u.username, u.group_name, u.team_leader, u.program_id,
                   u.avatar, p.name AS program_name, gp.role AS panel_role
            FROM group_panelists gp
            JOIN users u ON gp.group_id = u.id
            LEFT JOIN programs p ON u.program_id = p.id
            WHERE gp.panelist_id = ?
            ORDER BY gp.role DESC, u.group_name
            """,
            (panelist_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def get_submissions_by_group(user_id: int) -> list[dict]:
    """Return all proposals submitted by a student group, oldest first (by id)."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT r.id, r.title, r.objectives, r.scope, r.year, r.status, r.comments,
                   r.rejection_reason,
                   r.research_agenda, r.research_gap, r.overview, r.purpose_statement,
                   r.supporting_theories, r.supporting_literature, r.supporting_systems,
                   r.references_text, r.benefits, r.limitations, r.target_users, r.sdgs, r.contribution,
                   p.name AS program_name
            FROM research r
            LEFT JOIN programs p ON r.program_id = p.id
            WHERE r.submitted_by = ?
            ORDER BY r.id ASC
            """,
            (user_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def update_proposal_comment(entry_id: int, comment: str):
    """Update the comments/recommendations on a research proposal."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE research SET comments=? WHERE id=?", (comment, entry_id))
        conn.commit()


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
    contribution: str = "",
):
    """Student fills in the detailed proposal fields for a submitted research entry."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE research SET
                research_agenda=?, research_gap=?, overview=?, purpose_statement=?,
                supporting_theories=?, supporting_literature=?, supporting_systems=?,
                references_text=?, benefits=?, limitations=?, target_users=?, sdgs=?,
                contribution=?
            WHERE id=?
            """,
            (
                research_agenda, research_gap, overview, purpose_statement,
                supporting_theories, supporting_literature, supporting_systems,
                references_text, benefits, limitations, target_users, sdgs,
                contribution, entry_id,
            ),
        )
        conn.commit()


def update_group_profile(user_id: int, adviser: str, member_positions_json: str):
    """Student updates their own adviser and member position details."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE users SET adviser=?, member_positions=? WHERE id=?",
            (adviser, member_positions_json, user_id),
        )
        conn.commit()


def get_research_by_dept_with_submitter(dept_id: int) -> list[dict]:
    with get_db() as conn:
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
        return rows


def update_user_avatar(user_id: int, filename: str):
    """Store the avatar filename for a user."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE users SET avatar=? WHERE id=?", (filename, user_id))
        conn.commit()


def get_approved_proposal_by_group(group_id: int) -> dict | None:
    """Return the first approved proposal for a group, or None."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM research WHERE submitted_by=? AND status='Approved' LIMIT 1",
            (group_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None


def submit_group_for_review(group_id: int):
    """Promote all Draft proposals for a group to Under Review."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE research SET status=? WHERE submitted_by=? AND status=?",
            (STATUS_UNDER_REVIEW, group_id, STATUS_DRAFT),
        )
        conn.commit()


def get_under_review_count_by_group(group_id: int) -> int:
    """Count proposals that are currently under review for a group."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM research WHERE submitted_by=? AND status=?",
            (group_id, STATUS_UNDER_REVIEW),
        )
        count = cur.fetchone()[0]
        return count


# ══════════════════════════════════════════════════════════════════════
# CHECK HISTORY helpers
# ══════════════════════════════════════════════════════════════════════

def log_check(user_id: int | None, title: str, objectives: str,
             dept_id: int | None, verdict: str, top_score: float):
    with get_db() as conn:
        cur  = conn.cursor()
        cur.execute(
            """
            INSERT INTO checks (user_id, title, objectives, dept_id, verdict, top_score)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, title, objectives, dept_id, verdict, round(top_score, 2)),
        )
        conn.commit()


def get_checks_by_user(user_id: int, limit: int = 20) -> list[dict]:
    with get_db() as conn:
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
        return rows


def get_all_checks(limit: int = 200) -> list[dict]:
    """All checks across all users — for admin history view."""
    with get_db() as conn:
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
        return rows


def get_rejected_research(dept_id: int | None = None) -> list[dict]:
    """Return rejected research entries PLUS archived rejected titles for rejection-risk checks.

    Active rejected entries (status='Rejected' in research table) are included, as are
    any previously-rejected titles that have since been revised (stored in rejection_archive).
    This ensures the similarity/rejection-risk checker warns future groups even after
    the original submitter revises their proposal.
    """
    with get_db() as conn:
        cur = conn.cursor()

        dept_filter = " AND r.department_id = ?" if dept_id else ""
        dept_filter_a = " AND ra.department_id = ?" if dept_id else ""
        params = [dept_id] if dept_id else []
        params_a = [dept_id] if dept_id else []

        # Currently-rejected live entries
        cur.execute(
            f"""
            SELECT r.id, r.title, r.objectives, r.scope, r.comments,
                   r.department_id, r.program_id, r.year,
                   d.name AS department_name, p.name AS program_name,
                   'active' AS source
            FROM research r
            LEFT JOIN departments d ON r.department_id = d.id
            LEFT JOIN programs    p ON r.program_id    = p.id
            WHERE r.status = 'Rejected'
            {dept_filter}
            ORDER BY r.year DESC
            """,
            params,
        )
        active = [dict(r) for r in cur.fetchall()]

        # Archived (previously rejected, now revised)
        cur.execute(
            f"""
            SELECT ra.research_id AS id, ra.title, ra.objectives, ra.scope, ra.comments,
                   ra.department_id, ra.program_id, NULL AS year,
                   d.name AS department_name, p.name AS program_name,
                   'archived' AS source
            FROM rejection_archive ra
            LEFT JOIN departments d ON ra.department_id = d.id
            LEFT JOIN programs    p ON ra.program_id    = p.id
            WHERE 1=1
            {dept_filter_a}
            ORDER BY ra.archived_at DESC
            """,
            params_a,
        )
        archived = [dict(r) for r in cur.fetchall()]

        return active + archived


# Legacy: used in some templates for plain text lists
def get_all_departments() -> list[str]:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT name FROM departments ORDER BY name")
        rows = [r[0] for r in cur.fetchall()]
        return rows


# ══════════════════════════════════════════════════════════════════════
# DEADLINE helpers
# ══════════════════════════════════════════════════════════════════════

def set_deadline(department_id: int, deadline_date: str, label: str, created_by: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO deadlines (department_id, deadline_date, label, created_by)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(department_id) DO UPDATE SET
                deadline_date = excluded.deadline_date,
                label         = excluded.label,
                created_by    = excluded.created_by
            """,
            (department_id, deadline_date, label, created_by),
        )
        conn.commit()


def get_deadline_by_dept(department_id: int) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM deadlines WHERE department_id = ?",
            (department_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None


def delete_deadline(department_id: int):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM deadlines WHERE department_id = ?", (department_id,))
        conn.commit()


# ══════════════════════════════════════════════════════════════════════
# ACTIVITY LOG helpers
# ══════════════════════════════════════════════════════════════════════

def log_activity(user_id: int | None, role: str, action: str,
                 target: str | None = None, detail: str | None = None,
                 dept_id: int | None = None):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO activity_log (user_id, role, action, target, detail, dept_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, role, action, target, detail, dept_id),
        )
        conn.commit()


def get_activity_log(dept_id: int | None = None, limit: int = 200) -> list[dict]:
    with get_db() as conn:
        cur = conn.cursor()
        query = """
            SELECT al.*, u.username
            FROM activity_log al
            LEFT JOIN users u ON al.user_id = u.id
        """
        params: list = []
        if dept_id:
            query += " WHERE al.dept_id = ?"
            params.append(dept_id)
        query += " ORDER BY al.id DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        rows = [dict(r) for r in cur.fetchall()]
        return rows


# ══════════════════════════════════════════════════════════════════════
# PROPOSAL MESSAGES (group reply on rejection) helpers
# ══════════════════════════════════════════════════════════════════════

def add_proposal_message(
    research_id: int,
    sender_id: int,
    sender_role: str,
    message: str,
    section_key: str | None = None,
):
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO proposal_messages (research_id, sender_id, sender_role, section_key, message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (research_id, sender_id, sender_role, section_key, message),
        )
        conn.commit()


def get_proposal_messages(research_id: int) -> list[dict]:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT pm.*, u.username, u.full_name, u.avatar
            FROM proposal_messages pm
            LEFT JOIN users u ON pm.sender_id = u.id
            WHERE pm.research_id = ?
            ORDER BY pm.id ASC
            """,
            (research_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        for row in rows:
            row["section_label"] = get_proposal_section_label(row.get("section_key"))
        return rows


# ══════════════════════════════════════════════════════════════════════
# ANALYTICS helpers (for admin dashboard)
# ══════════════════════════════════════════════════════════════════════

def get_analytics_summary(dept_id: int | None = None) -> dict:
    """Return counts for the analytics dashboard."""
    with get_db() as conn:
        cur = conn.cursor()
        base = "FROM research r WHERE 1=1"
        params: list = []
        if dept_id:
            base += " AND r.department_id = ?"
            params.append(dept_id)

        def count(extra="", p=None):
            cur.execute(f"SELECT COUNT(*) {base} {extra}", (params + (p or [])))
            return cur.fetchone()[0]

        total      = count()
        approved   = count("AND r.status='Approved'")
        rejected   = count("AND r.status='Rejected'")
        under_review = count(f"AND r.status='{STATUS_UNDER_REVIEW}'")
        draft      = count("AND r.status='Draft'")

        # Submissions per program
        q = """
            SELECT p.name AS program_name, COUNT(r.id) AS cnt
            FROM research r
            LEFT JOIN programs p ON r.program_id = p.id
            WHERE 1=1
        """
        if dept_id:
            q += " AND r.department_id = ?"
            cur.execute(q + " GROUP BY r.program_id ORDER BY cnt DESC", params)
        else:
            cur.execute(q + " GROUP BY r.program_id ORDER BY cnt DESC")
        by_program = [dict(r) for r in cur.fetchall()]

        # Submissions per year
        q2 = "SELECT r.year, COUNT(*) AS cnt FROM research r WHERE 1=1"
        if dept_id:
            q2 += " AND r.department_id = ?"
            cur.execute(q2 + " GROUP BY r.year ORDER BY r.year DESC LIMIT 10", params)
        else:
            cur.execute(q2 + " GROUP BY r.year ORDER BY r.year DESC LIMIT 10")
        by_year = [dict(r) for r in cur.fetchall()]

        # Active groups count
        q3 = "SELECT COUNT(*) FROM users WHERE role='student'"
        if dept_id:
            q3 += " AND department_id = ?"
            cur.execute(q3, params)
        else:
            cur.execute(q3)
        group_count = cur.fetchone()[0]

        return {
            "total": total, "approved": approved, "rejected": rejected,
            "under_review": under_review, "draft": draft,
            "by_program": by_program, "by_year": by_year,
            "group_count": group_count,
        }


def get_rejection_archive(dept_id: int | None = None) -> list[dict]:
    """Return all archived (previously rejected) titles, optionally filtered by dept."""
    with get_db() as conn:
        cur = conn.cursor()
        query = """
            SELECT ra.id, ra.research_id, ra.title, ra.objectives, ra.scope,
                   ra.comments, ra.archived_at,
                   d.name AS department_name, p.name AS program_name,
                   u.username AS submitted_by_name
            FROM rejection_archive ra
            LEFT JOIN departments d ON ra.department_id = d.id
            LEFT JOIN programs    p ON ra.program_id    = p.id
            LEFT JOIN users       u ON ra.submitted_by  = u.id
            WHERE 1=1
        """
        params: list = []
        if dept_id:
            query += " AND ra.department_id = ?"
            params.append(dept_id)
        query += " ORDER BY ra.archived_at DESC"
        cur.execute(query, params)
        rows = [dict(r) for r in cur.fetchall()]
        return rows


def resubmit_proposal(research_id: int, new_title: str, new_objectives: str, new_scope: str):
    """Archive the rejected version, then reset the proposal to Draft with updated content."""
    with get_db() as conn:
        cur = conn.cursor()
        # Fetch original before overwriting
        cur.execute(
            "SELECT title, objectives, scope, comments, department_id, program_id, submitted_by "
            "FROM research WHERE id=? AND status='Rejected'",
            (research_id,),
        )
        row = cur.fetchone()
        if row:
            # Preserve the rejected title in the archive
            cur.execute(
                """
                INSERT INTO rejection_archive
                    (research_id, title, objectives, scope, comments,
                     department_id, program_id, submitted_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (research_id, row[0], row[1], row[2], row[3], row[4], row[5], row[6]),
            )
        cur.execute(
            """
            UPDATE research
            SET title=?, objectives=?, scope=?, status='Draft', comments=NULL
            WHERE id=? AND status='Rejected'
            """,
            (new_title, new_objectives, new_scope, research_id),
        )
        conn.commit()
        invalidate_research_cache()
