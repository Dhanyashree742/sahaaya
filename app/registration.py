
"""User registration functions for SAHAAYA."""

import re

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from werkzeug.security import generate_password_hash

from app.db_config import get_engine


ALLOWED_ROLES = {"elderly", "family", "caregiver"}


def validate_password(password):
    """Validate password strength."""

    if not password:
        raise ValueError("Password is required.")

    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")

    if not re.search(r"[A-Z]", password):
        raise ValueError(
            "Password must contain at least one uppercase letter."
        )

    if not re.search(r"[a-z]", password):
        raise ValueError(
            "Password must contain at least one lowercase letter."
        )

    if not re.search(r"[0-9]", password):
        raise ValueError(
            "Password must contain at least one number."
        )

    if not re.search(r"[^A-Za-z0-9]", password):
        raise ValueError(
            "Password must contain at least one special character."
        )


def register_user(name, email, password, role, phone=None):
    """
    Register a new SAHAAYA user.

    New accounts require admin approval.
    Returns the newly created user ID.
    """

    # 1. Validate and standardise input
    name = (name or "").strip()
    email = (email or "").strip().lower()
    role = (role or "").strip().lower()
    phone = (phone or "").strip() or None

    if not name:
        raise ValueError("Name is required.")

    if not email or "@" not in email:
        raise ValueError("Enter a valid email address.")

    # Validate password strength
    validate_password(password)

    if role not in ALLOWED_ROLES:
        raise ValueError(
            "Invalid role. Choose elderly, family, or caregiver."
        )

    # 2. Hash the password
    password_hash = generate_password_hash(password)

    engine = get_engine()

    try:
        # 3. Insert both records in one transaction
        with engine.begin() as connection:

            # Lock the sequence row to prevent duplicate IDs
            sequence = connection.execute(
                text("""
                    SELECT next_value
                    FROM id_sequences
                    WHERE sequence_name = 'account_user_id'
                    FOR UPDATE
                """)
            ).fetchone()

            if sequence is None:
                raise RuntimeError(
                    "Account ID sequence is missing from id_sequences."
                )

            new_user_id = sequence[0]

            # Reserve the ID
            connection.execute(
                text("""
                    UPDATE id_sequences
                    SET next_value = :next_id
                    WHERE sequence_name = 'account_user_id'
                """),
                {"next_id": new_user_id + 1}
            )

            # Insert account details
            connection.execute(
                text("""
                    INSERT INTO accounts (
                        user_id,
                        name,
                        email,
                        password_hash,
                        role,
                        phone,
                        is_approved
                    )
                    VALUES (
                        :user_id,
                        :name,
                        :email,
                        :password_hash,
                        :role,
                        :phone,
                        0
                    )
                """),
                {
                    "user_id": new_user_id,
                    "name": name,
                    "email": email,
                    "password_hash": password_hash,
                    "role": role,
                    "phone": phone
                }
            )

            # Insert the corresponding user profile
            connection.execute(
                text("""
                    INSERT INTO users (user_id)
                    VALUES (:user_id)
                """),
                {"user_id": new_user_id}
            )

        # Transaction committed successfully
        return new_user_id

    except IntegrityError as error:
        if "uq_accounts_email" in str(error.orig):
            raise ValueError(
                "An account with this email address already exists."
            ) from error

        raise

    finally:
        engine.dispose()
