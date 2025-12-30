"""Tests for admin endpoints."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from app.main import app
from app.database import SessionLocal, engine
from app.models import Base, AdminUser
from app.auth import get_password_hash

client = TestClient(app)


@pytest.fixture(scope="function")
def setup_db():
    """Setup test database with admin user."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        admin = AdminUser(
            email="test@admin.com",
            hashed_password=get_password_hash("testpass")
        )
        db.add(admin)
        db.commit()
    finally:
        db.close()
    yield
    Base.metadata.drop_all(bind=engine)


def test_admin_login_success(setup_db):
    """Test successful admin login."""
    response = client.post(
        "/admin/login",
        json={"email": "test@admin.com", "password": "testpass"}
    )
    assert response.status_code == 200
    assert "token" in response.json()


def test_admin_login_failure(setup_db):
    """Test failed admin login."""
    response = client.post(
        "/admin/login",
        json={"email": "test@admin.com", "password": "wrongpass"}
    )
    assert response.status_code == 401


def test_admin_protected_route(setup_db):
    """Test that admin routes are protected."""
    # Try to access without token
    response = client.get("/admin/fatwas")
    assert response.status_code == 403  # Forbidden


def test_admin_protected_route_with_token(setup_db):
    """Test admin route with valid token."""
    # Login first
    login_response = client.post(
        "/admin/login",
        json={"email": "test@admin.com", "password": "testpass"}
    )
    token = login_response.json()["token"]
    
    # Access protected route
    response = client.get(
        "/admin/fatwas",
        headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
