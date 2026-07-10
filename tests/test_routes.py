"""
tests/test_routes.py — Smoke tests for major routes.
"""

from tests.conftest import login


def _create_submission(app, username, *, status="Draft", comments=None):
    from database.db import (
        get_db,
        submit_research,
        set_research_status,
        update_proposal_comment,
    )

    with app.app_context():
        with get_db() as conn:
            row = conn.execute(
                "SELECT id, department_id, program_id FROM users WHERE username = ?",
                (username,),
            ).fetchone()

        research_id = submit_research(
            f"{username} Proposal",
            "Document the study objectives.",
            "Define the study scope.",
            2026,
            row["department_id"],
            row["program_id"],
            row["id"],
        )
        set_research_status(research_id, status)
        if comments is not None:
            update_proposal_comment(research_id, comments)
        return row["id"], research_id


class TestAdminRoutes:

    def test_admin_dashboard_requires_login(self, client):
        resp = client.get("/admin", follow_redirects=False)
        assert resp.status_code == 302

    def test_admin_dashboard_accessible(self, client):
        resp = login(client, "admin", "admin123")
        assert b"Welcome" in resp.data or b"admin" in resp.data.lower()
        resp = client.get("/admin")
        assert resp.status_code == 200
        assert b"Admin Workspace" in resp.data
        assert b"Navigation" in resp.data
        assert b"Search, filter, and maintain the approved archive" in resp.data

    def test_admin_tabs(self, client, app):
        from database.db import add_user

        with app.app_context():
            add_user("platformadmin", "platform123", "admin", None, None)

        login(client, "platformadmin", "platform123")
        expectations = {
            "research": b"Research Repository",
            "departments": b"Department Setup",
            "programs": b"Program Setup",
            "users": b"Account Management",
        }
        for tab, marker in expectations.items():
            resp = client.get(f"/admin?active_tab={tab}")
            assert resp.status_code == 200, f"Tab {tab} returned {resp.status_code}"
            assert marker in resp.data


class TestCoordinatorRoutes:

    def test_coordinator_requires_role(self, client):
        login(client, "student1", "student123")
        resp = client.get("/coordinator", follow_redirects=True)
        assert b"Access denied" in resp.data or b"denied" in resp.data.lower()

    def test_coordinator_dashboard_accessible(self, client):
        login(client, "coordinator1", "coord123")
        resp = client.get("/coordinator")
        assert resp.status_code == 200
        assert b"Coordinator Workspace" in resp.data
        assert b"Student Group Management" in resp.data
        assert b"Suggested Flow" in resp.data
        assert b"Pending / Active Groups" in resp.data
        assert b"Show Done Groups" in resp.data

    def test_coordinator_submissions_tab_uses_workspace_summary(self, client):
        login(client, "coordinator1", "coord123")
        resp = client.get("/coordinator?active_tab=submissions")

        assert resp.status_code == 200
        assert b"Submission Monitoring" in resp.data
        assert b"Research Repository" in resp.data

    def test_coordinator_assign_panel_uses_panelist_full_names(self, client, app):
        from database.db import get_db

        with app.app_context():
            with get_db() as conn:
                conn.execute(
                    "UPDATE users SET full_name=? WHERE username=?",
                    ("Prof. Maria Cruz", "panelist1"),
                )
                conn.execute(
                    "UPDATE users SET full_name=? WHERE username=?",
                    ("Engr. Paolo Reyes", "panelist2"),
                )
                conn.commit()

        login(client, "coordinator1", "coord123")
        resp = client.get("/coordinator")

        assert resp.status_code == 200
        assert b"Prof. Maria Cruz" in resp.data
        assert b"Engr. Paolo Reyes" in resp.data
        assert b">panelist1</option>" not in resp.data
        assert b">panelist2</option>" not in resp.data


class TestStudentRoutes:

    def test_index_after_login(self, client):
        login(client, "student1", "student123")
        resp = client.get("/")
        assert resp.status_code == 200

    def test_group_dashboard(self, client):
        login(client, "student1", "student123")
        resp = client.get("/group")
        assert resp.status_code == 200

    def test_analyze_shows_notice_when_no_safe_title_recommendations_exist(self, client, monkeypatch):
        import routes.student as student_routes

        monkeypatch.setattr(
            student_routes,
            "analyze",
            lambda *args, **kwargs: {
                "query": {
                    "title": "Smart Laboratory Equipment Borrowing and Damage Reporting System for BSIT Laboratories",
                    "objectives": "Track equipment borrowing, returns, and damage reports for BSIT laboratories.",
                    "scope": "Limited to one BSIT laboratory unit and excludes RFID integration.",
                },
                "results": [
                    {
                        "id": 1,
                        "title": "Context-Aware Laboratory Equipment Borrowing and Fault Reporting System for BSIT Laboratories",
                        "objectives": "Log borrowing and damage reports.",
                        "scope": "Limited to BSIT laboratory equipment monitoring.",
                        "year": 2024,
                        "status": "Approved",
                        "department_name": "CICT",
                        "program_name": "BSIT",
                        "title_sim": 88.0,
                        "obj_sim": 84.0,
                        "scope_sim": 81.0,
                        "score": 86.0,
                        "label": "Highly Similar",
                        "icon": "⚠️",
                        "color": "warning",
                        "interpretation": "Significant similarity — revision recommended.",
                    }
                ],
                "overall": {
                    "message": "⚠️ MODERATE SIMILARITY – Needs Revision",
                    "color": "warning",
                    "icon": "⚠️",
                },
                "suggestions": [
                    "No safe title recommendations are available for this title right now. Revise the core topic, scope, or methodology and run the check again."
                ],
                "agenda_alignment": None,
                "title_recommendation_notice": "No safe title recommendations are available for this title right now. Revise the core topic, scope, or methodology and run the check again.",
                "title_recommendations": [],
                "word_swaps": [],
                "consistency": None,
                "scope_overlaps": [],
                "calibration": {"note": None},
                "obj_duplicates": [],
            },
        )

        login(client, "student1", "student123")
        resp = client.post(
            "/analyze",
            data={
                "title": "Smart Laboratory Equipment Borrowing and Damage Reporting System for BSIT Laboratories",
                "objectives": "Track equipment borrowing, returns, and damage reports for BSIT laboratories.",
                "scope": "Limited to one BSIT laboratory unit and excludes RFID integration.",
            },
            follow_redirects=True,
        )

        assert resp.status_code == 200
        assert b"No Safe Suggestions" in resp.data
        assert b"No safe title recommendations are available for this title right now." in resp.data

    def test_send_proposal_message_with_section_key(self, client, app):
        _, research_id = _create_submission(app, "student1")

        login(client, "panelist1", "panelist123")
        resp = client.post(
            f"/proposal/{research_id}/message",
            data={
                "message": "Please tighten the objectives to match the title.",
                "section_key": "objectives",
            },
            follow_redirects=False,
        )

        assert resp.status_code == 302

        with app.app_context():
            from database.db import get_proposal_messages

            messages = get_proposal_messages(research_id)

        assert messages[-1]["section_key"] == "objectives"
        assert messages[-1]["section_label"] == "Objectives"


class TestPanelistRoutes:

    def test_panelist_dashboard(self, client):
        login(client, "panelist1", "panelist123")
        resp = client.get("/panelist")
        assert resp.status_code == 200

    def test_panelist_assigned_groups_are_split_into_review_and_done(self, client, app):
        _create_submission(app, "student1", status="Under Review")
        _create_submission(app, "student2", status="Approved")

        login(client, "panelist1", "panelist123")
        resp = client.get("/panelist?active_tab=groups")

        assert resp.status_code == 200
        assert b"Assigned Group Workspace" in resp.data
        assert b"Needs Review" in resp.data
        assert b"Done" in resp.data
        assert b"Open Review Workspace" in resp.data
        assert b"Open Group Details" in resp.data

    def test_panelist_all_tab_filters_by_submission_status(self, client, app):
        _create_submission(app, "student1", status="Under Review")
        _create_submission(app, "student2", status="Rejected")

        login(client, "panelist1", "panelist123")
        resp = client.get("/panelist?active_tab=all")

        assert resp.status_code == 200
        assert b'data-status="Under Review"' in resp.data
        assert b'data-status="Rejected"' in resp.data
        assert b'data-status="review"' not in resp.data
        assert b'data-status="done"' not in resp.data
        assert b">Under Review<" in resp.data
        assert b">Rejected<" in resp.data

    def test_panelist_group_view_shows_group_revision_notes(self, client, app, monkeypatch):
        group_id, _ = _create_submission(
            app,
            "student1",
            status="Under Review",
            comments="[Student revision notes] We narrowed the objectives and scope to attendance events only.",
        )

        import model.similarity as similarity_model

        monkeypatch.setattr(
            similarity_model,
            "analyze",
            lambda *args, **kwargs: {
                "overall": {
                    "color": "warning",
                    "icon": "⚠️",
                    "message": "⚠️ MODERATE SIMILARITY – Needs Revision",
                },
                "results": [
                    {
                        "title": "Face Recognition-Based Attendance Monitoring System",
                        "objectives": "Automate attendance capture and generate instructor reports.",
                        "scope": "Limited to classroom attendance capture and reporting.",
                        "year": 2023,
                        "status": "Approved",
                        "title_sim": 82.7,
                        "obj_sim": 70.5,
                        "scope_sim": 69.3,
                        "score": 74.2,
                        "color": "warning",
                        "icon": "⚠️",
                        "label": "Highly Similar",
                        "interpretation": "Moderate overlap — consider further differentiation.",
                    }
                ],
            },
        )

        login(client, "panelist1", "panelist123")
        resp = client.get(f"/panelist/group/{group_id}")

        assert resp.status_code == 200
        assert b"Comments from the Group" in resp.data
        assert b"Similarity Differentiation Note" in resp.data
        assert b"[Student revision notes]" not in resp.data
        assert b"View Comparison" in resp.data
        assert b"collapse show mt-3" in resp.data
        assert b"Field Navigation" in resp.data
        assert b"Jump To" in resp.data


class TestSharedRoutes:

    def test_history_requires_login(self, client):
        resp = client.get("/history", follow_redirects=False)
        assert resp.status_code == 302

    def test_history_accessible(self, client):
        login(client, "admin", "admin123")
        resp = client.get("/history")
        assert resp.status_code == 200

    def test_activity_log(self, client):
        login(client, "admin", "admin123")
        resp = client.get("/activity-log")
        assert resp.status_code == 200

    def test_analytics(self, client):
        login(client, "admin", "admin123")
        resp = client.get("/analytics")
        assert resp.status_code == 200


class TestAPIRoutes:

    def test_api_programs_requires_auth(self, client):
        resp = client.get("/api/programs")
        # Unauthenticated: redirect (302) or unauthorized (401)
        assert resp.status_code in (302, 401)

    def test_api_programs(self, client):
        login(client, "admin", "admin123")
        resp = client.get("/api/programs?dept_id=1")
        assert resp.status_code == 200
        assert resp.content_type.startswith("application/json")

    def test_api_taken_topics(self, client):
        login(client, "admin", "admin123")
        resp = client.get("/api/taken-topics")
        assert resp.status_code == 200
