"""
tests/test_routes.py — Smoke tests for major routes.
"""

from tests.conftest import login


class TestAdminRoutes:

    def test_admin_dashboard_requires_login(self, client):
        resp = client.get("/admin", follow_redirects=False)
        assert resp.status_code == 302

    def test_admin_dashboard_accessible(self, client):
        resp = login(client, "admin", "admin123")
        assert b"Welcome" in resp.data or b"admin" in resp.data.lower()
        resp = client.get("/admin")
        assert resp.status_code == 200

    def test_admin_tabs(self, client):
        login(client, "admin", "admin123")
        for tab in ("research", "departments", "programs", "users"):
            resp = client.get(f"/admin?active_tab={tab}")
            assert resp.status_code == 200, f"Tab {tab} returned {resp.status_code}"


class TestCoordinatorRoutes:

    def test_coordinator_requires_role(self, client):
        login(client, "student1", "student123")
        resp = client.get("/coordinator", follow_redirects=True)
        assert b"Access denied" in resp.data or b"denied" in resp.data.lower()

    def test_coordinator_dashboard_accessible(self, client):
        login(client, "coordinator1", "coord123")
        resp = client.get("/coordinator")
        assert resp.status_code == 200


class TestStudentRoutes:

    def test_index_after_login(self, client):
        login(client, "student1", "student123")
        resp = client.get("/")
        assert resp.status_code == 200

    def test_group_dashboard(self, client):
        login(client, "student1", "student123")
        resp = client.get("/group")
        assert resp.status_code == 200


class TestPanelistRoutes:

    def test_panelist_dashboard(self, client):
        login(client, "panelist1", "panelist123")
        resp = client.get("/panelist")
        assert resp.status_code == 200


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
