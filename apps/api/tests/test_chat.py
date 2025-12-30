"""Tests for chat endpoints."""
import pytest


def test_chat_health(client):
    """Test chat health endpoint."""
    response = client.get("/chat/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_chat_no_sources_refusal(client):
    """Test that chat refuses when no sources are available."""
    response = client.post(
        "/chat",
        json={"message": "ما حكم الصلاة؟"}
    )
    assert response.status_code == 200
    data = response.json()
    
    # Should return refusal response when no sources
    assert data["confidence"] == "LOW"
    assert data["refusal_reason"] == "no_match"
    assert "لم أجد فتوى صريحة" in data["answer_ar"]
    assert data["disclaimer"] is not None


def test_chat_empty_message(client):
    """Test chat with empty message."""
    response = client.post(
        "/chat",
        json={"message": ""}
    )
    assert response.status_code == 422  # Validation error


def test_chat_with_session_id(client):
    """Test chat with session ID."""
    response = client.post(
        "/chat",
        json={
            "message": "سؤال عن الصلاة",
            "session_id": "test-session-123"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "test-session-123"


def test_chat_response_structure(client):
    """Test that chat response has correct structure."""
    response = client.post(
        "/chat",
        json={"message": "ما حكم الزكاة؟"}
    )
    assert response.status_code == 200
    data = response.json()
    
    # Check required fields
    assert "answer_ar" in data
    assert "sources" in data
    assert "confidence" in data
    assert "disclaimer" in data
    
    # Check sources is a list
    assert isinstance(data["sources"], list)
    
    # Check confidence is valid enum
    assert data["confidence"] in ["HIGH", "MEDIUM", "LOW"]
