"""Tests for admin endpoints."""
import pytest
from io import BytesIO


def test_admin_login_success(client, admin_user):
    """Test successful admin login."""
    response = client.post("/admin/login", json={
        "email": "admin@test.com",
        "password": "testpass123"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


def test_admin_login_wrong_password(client, admin_user):
    """Test login with wrong password."""
    response = client.post("/admin/login", json={
        "email": "admin@test.com",
        "password": "wrongpassword"
    })
    
    assert response.status_code == 401


def test_admin_login_nonexistent_user(client):
    """Test login with nonexistent user."""
    response = client.post("/admin/login", json={
        "email": "nonexistent@test.com",
        "password": "password"
    })
    
    assert response.status_code == 401


def test_admin_endpoints_require_auth(client):
    """Test that admin endpoints require authentication."""
    # Without token
    response = client.get("/admin/fatwas")
    assert response.status_code == 403  # No auth header
    
    response = client.post("/admin/reindex")
    assert response.status_code == 403
    
    response = client.get("/admin/failures")
    assert response.status_code == 403


def test_list_fatwas_empty(client, admin_token):
    """Test listing fatwas when database is empty."""
    response = client.get(
        "/admin/fatwas",
        headers={"Authorization": f"Bearer {admin_token}"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 0


def test_list_fatwas_with_data(client, admin_token, db_session):
    """Test listing fatwas with data."""
    from app.models.fatwa import Fatwa
    
    # Create test fatwa
    fatwa = Fatwa(
        title="Test Fatwa",
        source_name="Test Source",
        original_text="Test content"
    )
    db_session.add(fatwa)
    db_session.commit()
    
    response = client.get(
        "/admin/fatwas",
        headers={"Authorization": f"Bearer {admin_token}"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["title"] == "Test Fatwa"


def test_get_fatwa_detail(client, admin_token, db_session):
    """Test getting fatwa details."""
    from app.models.fatwa import Fatwa, FatwaChunk
    
    # Create test fatwa with chunks
    fatwa = Fatwa(
        title="Test Fatwa",
        source_name="Test Source",
        original_text="Test content"
    )
    db_session.add(fatwa)
    db_session.flush()
    
    chunk = FatwaChunk(
        fatwa_id=fatwa.id,
        chunk_text="Test chunk",
        chunk_index=0
    )
    db_session.add(chunk)
    db_session.commit()
    
    response = client.get(
        f"/admin/fatwas/{fatwa.id}",
        headers={"Authorization": f"Bearer {admin_token}"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "Test Fatwa"
    assert len(data["chunks"]) == 1


def test_get_failed_questions(client, admin_token, db_session):
    """Test getting failed questions."""
    from app.models.feedback import ChatSession
    
    # Create refused session
    session = ChatSession(
        session_id="failed-123",
        user_message="test question",
        answer="refused",
        confidence="LOW",
        was_refused=True,
        refusal_reason="test reason"
    )
    db_session.add(session)
    db_session.commit()
    
    response = client.get(
        "/admin/failures",
        headers={"Authorization": f"Bearer {admin_token}"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["user_message"] == "test question"
    assert data[0]["was_refused"] == True
