
"""Admin functions for SAHAAYA user approval."""

from sqlalchemy import text
from app.db_config import get_engine


def verify_admin(admin_id, connection):
    """Check whether the requesting account is an approved admin."""

    admin = connection.execute(
        text("""
            SELECT user_id
            FROM accounts
            WHERE user_id = :admin_id
              AND LOWER(role) = 'admin'
              AND is_approved = 1
        """),
        {"admin_id": admin_id}
    ).first()

    if admin is None:
        raise PermissionError(
            "Access denied. Only approved administrators can perform this action."
        )


def get_pending_users(admin_id):
    """Return registrations awaiting admin approval."""

    engine = get_engine()

    try:
        with engine.connect() as connection:
            verify_admin(admin_id, connection)

            users = connection.execute(
                text("""
                    SELECT
                        user_id,
                        name,
                        email,
                        role,
                        phone
                    FROM accounts
                    WHERE is_approved = 0
                      AND LOWER(role) IN ('elderly', 'family', 'caregiver')
                    ORDER BY user_id
                """)
            ).mappings().all()

            return [dict(user) for user in users]

    finally:
        engine.dispose()


def approve_user(admin_id, user_id):
    """Approve a pending registration."""

    engine = get_engine()

    try:
        with engine.begin() as connection:
            verify_admin(admin_id, connection)

            result = connection.execute(
                text("""
                    UPDATE accounts
                    SET is_approved = 1
                    WHERE user_id = :user_id
                      AND is_approved = 0
                      AND LOWER(role) IN ('elderly', 'family', 'caregiver')
                """),
                {"user_id": user_id}
            )

            if result.rowcount == 1:
                return "User approved successfully."

            return "User not found or is no longer pending."

    finally:
        engine.dispose()


def reject_user(admin_id, user_id):
    """Reject a pending registration."""

    engine = get_engine()

    try:
        with engine.begin() as connection:
            verify_admin(admin_id, connection)

            result = connection.execute(
                text("""
                    UPDATE accounts
                    SET is_approved = 2
                    WHERE user_id = :user_id
                      AND is_approved = 0
                      AND LOWER(role) IN ('elderly', 'family', 'caregiver')
                """),
                {"user_id": user_id}
            )

            if result.rowcount == 1:
                return "User rejected successfully."

            return "User not found or is no longer pending."

    finally:
        engine.dispose()
