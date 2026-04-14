"""
tests/conftest.py — Shared fixtures for the test suite.
"""

import os
import sys
import pytest

# Prevent module-level app creation inside app.py
os.environ["FLASK_TESTING"] = "1"

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    """Create an application instance configured for testing (once per session)."""
    from config import Config

    tmp = tmp_path_factory.mktemp("data")

    class TestConfig(Config):
        TESTING = True
        WTF_CSRF_ENABLED = False
        RATELIMIT_ENABLED = False
        DATABASE_PATH = str(tmp / "test.sqlite")
        UPLOAD_FOLDER = str(tmp / "avatars")
        SECRET_KEY = "test-secret-key"

    # Point db module to the test database BEFORE importing create_app
    import database.db as db_mod
    db_mod.DB_PATH = TestConfig.DATABASE_PATH

    from app import create_app
    application = create_app(TestConfig)
    yield application


@pytest.fixture()
def client(app):
    """A Flask test client."""
    return app.test_client()


def login(client, username, password):
    """Helper to log in via the test client."""
    return client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=True,
    )
