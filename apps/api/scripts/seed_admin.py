#!/usr/bin/env python3
"""Script to seed the admin user."""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import get_settings
from app.core.database import SessionLocal, engine, Base
from app.core.security import get_password_hash
from app.models.user import User


def seed_admin():
    """Create the default admin user."""
    settings = get_settings()
    
    # Create tables if they don't exist
    Base.metadata.create_all(bind=engine)
    
    db = SessionLocal()
    try:
        # Check if admin exists
        existing = db.query(User).filter(User.email == settings.ADMIN_EMAIL).first()
        
        if existing:
            print(f"Admin user already exists: {settings.ADMIN_EMAIL}")
            return
        
        # Create admin user
        admin = User(
            email=settings.ADMIN_EMAIL,
            hashed_password=get_password_hash(settings.ADMIN_PASSWORD),
            is_admin=True,
            is_active=True
        )
        db.add(admin)
        db.commit()
        
        print(f"Admin user created successfully!")
        print(f"Email: {settings.ADMIN_EMAIL}")
        print(f"Password: {settings.ADMIN_PASSWORD}")
        print("\n⚠️  Please change the password in production!")
        
    finally:
        db.close()


if __name__ == "__main__":
    seed_admin()
