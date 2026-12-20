
from getpass import getpass

from sqlalchemy import text
from werkzeug.security import generate_password_hash

from app.db_config import get_engine


def main():
    password = getpass("Enter new admin password: ")
    confirm_password = getpass("Confirm admin password: ")

    if len(password) < 8:
        print("Password must contain at least 8 characters.")
        return

    if password != confirm_password:
        print("Passwords do not match.")
        return

    password_hash = generate_password_hash(password)
    engine = get_engine()

    try:
        with engine.begin() as connection:
            result = connection.execute(
                text("""
                    UPDATE accounts
                    SET password_hash = :password_hash
                    WHERE user_id = 99
                      AND LOWER(role) = 'admin'
                      AND is_approved = 1
                """),
                {"password_hash": password_hash}
            )

            if result.rowcount == 1:
                print("Admin password successfully updated.")
            else:
                print("Admin account not found or not approved.")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
