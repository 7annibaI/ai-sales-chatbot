"""Tests for admin endpoints."""
import pytest


def test_admin_login_success(client, admin_user):
    """Test successful admin login."""
    response = client.post(
        "/admin/login",
        json={"email": "admin@test.com", "password": "testpass123"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert data["token_type"] == "bearer"


def test_admin_login_wrong_password(client, admin_user):
    """Test login with wrong password."""
    response = client.post(
        "/admin/login",
        json={"email": "admin@test.com", "password": "wrongpassword"}
    )
    assert response.status_code == 401


def test_admin_login_nonexistent_user(client):
    """Test login with non-existent user."""
    response = client.post(
        "/admin/login",
        json={"email": "nonexistent@test.com", "password": "testpass123"}
    )
    assert response.status_code == 401


def test_admin_routes_protected(client):
    """Test that admin routes are protected."""
    # Test without token
    endpoints = [
        ("GET", "/admin/fatwas"),
        ("GET", "/admin/failures"),
        ("GET", "/admin/stats"),
        ("POST", "/admin/reindex"),
    ]
    
    for method, endpoint in endpoints:
        if method == "GET":
            response = client.get(endpoint)
        else:
            response = client.post(endpoint)
        
        assert response.status_code in [401, 403], f"Endpoint {endpoint} should be protected"


def test_admin_fatwas_list(client, auth_headers):
    """Test listing fatwas."""
    response = client.get("/admin/fatwas", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_admin_failures_list(client, auth_headers):
    """Test listing failed questions."""
    response = client.get("/admin/failures", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_admin_stats(client, auth_headers):
    """Test getting system stats."""
    response = client.get("/admin/stats", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert "fatwas_count" in data
    assert "chunks_count" in data


def test_admin_fatwa_not_found(client, auth_headers):
    """Test getting non-existent fatwa."""
    response = client.get("/admin/fatwas/999", headers=auth_headers)
    assert response.status_code == 404
