"""Seed admin user script."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy.orm import Session
from app.database import SessionLocal, engine
from app.models import Base, AdminUser
from app.auth import get_password_hash


def seed_admin(email: str = "admin@futwa.ai", password: str = "admin123"):
    """Create admin user."""
    # Create tables if they don't exist
    Base.metadata.create_all(bind=engine)
    
    db = SessionLocal()
    try:
        # Check if admin exists
        existing = db.query(AdminUser).filter(AdminUser.email == email).first()
        if existing:
            print(f"Admin user {email} already exists")
            return
        
        # Create admin
        admin = AdminUser(
            email=email,
            hashed_password=get_password_hash(password)
        )
        db.add(admin)
        db.commit()
        
        print(f"✓ Created admin user: {email}")
        print(f"  Password: {password}")
        print("  ⚠️  Change this password in production!")
        
    finally:
        db.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", default="admin@futwa.ai")
    parser.add_argument("--password", default="admin123")
    args = parser.parse_args()
    
    seed_admin(email=args.email, password=args.password)
