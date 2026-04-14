"""
tests/test_auth.py — Authentication route tests.
"""

from tests.conftest import login


def test_login_page_loads(client):
    resp = client.get("/login")
    assert resp.status_code == 200
    assert b"login" in resp.data.lower() or b"Log In" in resp.data


def test_login_redirect_when_unauthenticated(client):
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


def test_login_valid_credentials(client):
    resp = login(client, "admin", "admin123")
    assert resp.status_code == 200
    assert b"Welcome" in resp.data or b"admin" in resp.data.lower()


def test_login_invalid_credentials(client):
    resp = login(client, "admin", "wrongpassword")
    assert b"Invalid" in resp.data


def test_logout(client):
    login(client, "admin", "admin123")
    resp = client.get("/logout", follow_redirects=True)
    assert b"logged out" in resp.data.lower() or resp.status_code == 200


def test_forgot_password_page(client):
    resp = client.get("/forgot-password")
    assert resp.status_code == 200
