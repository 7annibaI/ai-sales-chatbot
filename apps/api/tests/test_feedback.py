"""Tests for feedback endpoint."""
import pytest
from app.models.feedback import ChatSession, Feedback


def test_submit_feedback(client, db_session):
    """Test submitting feedback for a chat session."""
    # Create a chat session first
    session = ChatSession(
        session_id="test-session-123",
        user_message="test message",
        answer="test answer",
        confidence="HIGH",
        was_refused=False,
        sources_count=1
    )
    db_session.add(session)
    db_session.commit()
    
    # Submit feedback
    response = client.post("/feedback", json={
        "session_id": "test-session-123",
        "rating": 1,
        "note": "Great answer!"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "feedback_id" in data
    
    # Verify in database
    feedback = db_session.query(Feedback).filter(
        Feedback.session_id == "test-session-123"
    ).first()
    
    assert feedback is not None
    assert feedback.rating == 1
    assert feedback.note == "Great answer!"


def test_feedback_nonexistent_session(client):
    """Test feedback for nonexistent session."""
    response = client.post("/feedback", json={
        "session_id": "nonexistent",
        "rating": 1
    })
    
    assert response.status_code == 404


def test_feedback_validation(client, db_session):
    """Test feedback input validation."""
    # Create session
    session = ChatSession(
        session_id="test-session",
        user_message="test",
        answer="test",
        confidence="HIGH",
        was_refused=False
    )
    db_session.add(session)
    db_session.commit()
    
    # Invalid rating (out of range)
    response = client.post("/feedback", json={
        "session_id": "test-session",
        "rating": 5
    })
    assert response.status_code == 422
    
    # Missing required field
    response = client.post("/feedback", json={
        "session_id": "test-session"
    })
    assert response.status_code == 422
