"""API routers."""
from app.routers.chat import router as chat_router
from app.routers.feedback import router as feedback_router
from app.routers.admin import router as admin_router

__all__ = [
    "chat_router",
    "feedback_router", 
    "admin_router",
]
