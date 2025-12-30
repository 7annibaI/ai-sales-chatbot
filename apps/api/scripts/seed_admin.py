"""Seed admin user."""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.core.database import SessionLocal
from app.core.security import get_password_hash
from app.models.user import User


def seed_admin():
    """Create default admin user."""
    db = SessionLocal()
    
    try:
        # Check if admin exists
        existing = db.query(User).filter(User.email == "admin@futwa.om").first()
        
        if existing:
            print("Admin user already exists!")
            return
        
        # Create admin user
        admin = User(
            email="admin@futwa.om",
            hashed_password=get_password_hash("admin123"),
            full_name="Administrator",
            is_active=True,
            is_admin=True
        )
        
        db.add(admin)
        db.commit()
        
        print("✅ Admin user created successfully!")
        print("Email: admin@futwa.om")
        print("Password: admin123")
        print("⚠️  IMPORTANT: Change the password in production!")
        
    except Exception as e:
        print(f"❌ Error creating admin user: {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    seed_admin()
