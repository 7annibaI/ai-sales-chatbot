from __future__ import annotations

from sqlalchemy import select

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.session import db_session
from app.models.admin import AdminUser


def main() -> None:
    settings = get_settings()
    with db_session() as db:
        existing = db.scalar(select(AdminUser).where(AdminUser.email == settings.admin_seed_email))
        if existing:
            return
        db.add(
            AdminUser(
                email=settings.admin_seed_email,
                password_hash=hash_password(settings.admin_seed_password),
                role="admin",
            )
        )


if __name__ == "__main__":
    main()

