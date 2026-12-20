
"""Authentication functions for SAHAAYA."""

from sqlalchemy import text
from werkzeug.security import check_password_hash

from app.db_config import get_engine


def authenticate_user(email, password):
    """
    Authenticate a user using email and password.

    Returns a dictionary containing the login status.
    """

    email = (email or "").strip().lower()

    if not email or not password:
        return {
            "status": "invalid_credentials",
            "message": "Enter your email and password."
        }

    engine = get_engine()

    try:
        with engine.connect() as connection:
            account = connection.execute(
                text("""
                    SELECT
                        user_id,
                        name,
                        email,
                        password_hash,
                        role,
                        is_approved
                    FROM accounts
                    WHERE LOWER(email) = :email
                    LIMIT 1
                """),
                {"email": email}
            ).mappings().first()

        # Check whether the account exists
        if account is None:
            return {
                "status": "invalid_credentials",
                "message": "Invalid email or password."
            }

        # Check the password
        stored_hash = account["password_hash"]

        if not stored_hash:
            return {
                "status": "invalid_credentials",
                "message": "Invalid email or password."
            }

        if not check_password_hash(stored_hash, password):
            return {
                "status": "invalid_credentials",
                "message": "Invalid email or password."
            }

        # Check admin approval
        approval = account["is_approved"]

        if approval == 0 or approval is None:
            return {
                "status": "pending_approval",
                "message": "Your account is waiting for admin approval."
            }

        if approval == 2:
            return {
                "status": "rejected",
                "message": "Your account registration was rejected."
            }

        if approval != 1:
            return {
                "status": "invalid_status",
                "message": "Your account status is not valid."
            }

        # Login successful
        return {
            "status": "success",
            "message": "Login successful.",
            "user_id": account["user_id"],
            "name": account["name"],
            "email": account["email"],
            "role": account["role"]
        }

    finally:
        engine.dispose()
