"""Database models."""
from app.models.fatwa import Fatwa, FatwaChunk, FatwaCategory
from app.models.user import User
from app.models.feedback import Feedback, FailedQuestion, Rating

__all__ = [
    "Fatwa",
    "FatwaChunk",
    "FatwaCategory",
    "User",
    "Feedback",
    "FailedQuestion",
    "Rating",
]
