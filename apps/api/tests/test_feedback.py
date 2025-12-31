"""Tests for feedback endpoints."""
import pytest


def test_submit_positive_feedback(client):
    """Test submitting positive feedback."""
    response = client.post(
        "/feedback",
        json={
            "message": "ما حكم الصلاة؟",
            "rating": "positive",
            "note": "إجابة مفيدة"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True


def test_submit_negative_feedback(client):
    """Test submitting negative feedback."""
    response = client.post(
        "/feedback",
        json={
            "message": "سؤال ما",
            "rating": "negative",
            "session_id": "test-session-123"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True


def test_submit_feedback_without_note(client):
    """Test submitting feedback without optional note."""
    response = client.post(
        "/feedback",
        json={
            "message": "سؤال",
            "rating": "positive"
        }
    )
    assert response.status_code == 200


def test_submit_feedback_invalid_rating(client):
    """Test submitting feedback with invalid rating."""
    response = client.post(
        "/feedback",
        json={
            "message": "سؤال",
            "rating": "invalid"
        }
    )
    assert response.status_code == 422  # Validation error
