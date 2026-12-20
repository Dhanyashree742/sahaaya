
"""
SAHAAYA Database Creation and CSV Data Loader.

Safety:
- Never deletes an existing database.
- Creates the database only if it does not exist.
- Loads CSV files into a newly created database.
- Initializes the account ID sequence after CSV loading.
"""

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

# Project paths
ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
DATA = ROOT / "data"
SYN = DATA / "synthetic"
SCHEMA = APP / "schema.sql"

# Import database configuration
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import db_config as cfg


# Database tables and corresponding CSV files
TABLES = {
    "accounts": SYN / "accounts.csv",
    "users": SYN / "users.csv",
    "health_profiles": SYN / "health_profiles.csv",
    "medications": SYN / "medications.csv",
    "dose_logs": SYN / "dose_logs.csv",
    "measurements": SYN / "measurements.csv",
    "appointments": SYN / "appointments.csv",
    "activity_catalogue": DATA / "activity_catalogue.csv",
    "activity_logs": SYN / "activity_logs.csv",
    "care_links": SYN / "care_links.csv",
    "consents": SYN / "consents.csv",
    "tasks": SYN / "tasks.csv",
    "sos_requests": SYN / "sos_requests.csv",
    "notifications": SYN / "notifications.csv",
    "learning_resources": DATA / "learning_resources.csv",
    "resource_progress": SYN / "resource_progress.csv",
    "user_interests": SYN / "user_interests.csv",
    "query_phrases": DATA / "query_phrases.csv",
}


def check_required_files():
    """Check whether all required CSV and schema files exist."""

    print("\nChecking required files...")

    missing_files = []

    for table_name, file_path in TABLES.items():
        if file_path.exists():
            print(f"Found: {file_path.name}")
        else:
            missing_files.append(str(file_path))

    if not SCHEMA.exists():
        missing_files.append(str(SCHEMA))

    if missing_files:
        raise FileNotFoundError(
            "The following files are missing:\n"
            + "\n".join(missing_files)
        )

    print("\nAll required files are available.")


def read_csv_file(file_path):
    """Read CSV data and prepare values for MySQL."""

    df = pd.read_csv(file_path, keep_default_na=False)

    # Convert empty strings to None
    df = df.replace("", None)

    # Convert boolean strings to integer values
    for column in df.columns:
        df[column] = df[column].replace({
            "True": 1,
            "False": 0,
            "true": 1,
            "false": 0
        })

    return df


def read_schema_statements():
    """Read SQL statements from schema.sql."""

    sql = SCHEMA.read_text(encoding="utf-8")

    statements = [
        statement.strip()
        for statement in sql.split(";")
        if statement.strip()
    ]

    return statements


def create_database():
    """
    Create the database only if it does not already exist.

    Returns:
        True if a new database was created.
        False if the database already exists.
    """

    print("\nConnecting to MySQL server...")

    server_engine = create_engine(cfg.server_url())

    try:
        with server_engine.connect() as connection:

            print("Connected to MySQL successfully.")

            result = connection.execute(
                text("""
                    SELECT SCHEMA_NAME
                    FROM information_schema.SCHEMATA
                    WHERE SCHEMA_NAME = :database_name
                """),
                {"database_name": cfg.DB_NAME}
            )

            if result.fetchone():
                print(
                    f"\nDatabase '{cfg.DB_NAME}' already exists."
                )
                print("Existing database will NOT be modified.")
                return False

            connection.execute(
                text(
                    f"CREATE DATABASE `{cfg.DB_NAME}` "
                    "CHARACTER SET utf8mb4 "
                    "COLLATE utf8mb4_unicode_ci"
                )
            )

            print(
                f"\nDatabase '{cfg.DB_NAME}' created successfully."
            )

            return True

    finally:
        server_engine.dispose()


def create_tables(engine):
    """Create database tables using schema.sql."""

    print("\nCreating database tables...")

    statements = read_schema_statements()

    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))

    print(f"Executed {len(statements)} SQL statements.")


def load_csv_data(engine):
    """Load CSV records into their respective database tables."""

    print("\nLoading CSV data...")

    total_records = 0
    loaded_tables = 0

    for table_name, file_path in TABLES.items():

        print(f"\nLoading table: {table_name}")

        df = read_csv_file(file_path)

        if df.empty:
            print("CSV is empty. Skipping.")
            continue

        # Get actual database table columns
        with engine.connect() as connection:

            result = connection.execute(
                text("""
                    SELECT COLUMN_NAME
                    FROM information_schema.COLUMNS
                    WHERE TABLE_SCHEMA = :database_name
                    AND TABLE_NAME = :table_name
                """),
                {
                    "database_name": cfg.DB_NAME,
                    "table_name": table_name
                }
            )

            valid_columns = {
                row[0] for row in result.fetchall()
            }

        # Check for unknown CSV columns
        unknown_columns = set(df.columns) - valid_columns

        if unknown_columns:
            raise ValueError(
                f"Unknown columns in {table_name}: "
                f"{unknown_columns}"
            )

        # Insert CSV records
        df.to_sql(
            name=table_name,
            con=engine,
            if_exists="append",
            index=False,
            chunksize=1000
        )

        inserted_count = len(df)

        # Verify inserted records
        with engine.connect() as connection:

            actual_count = connection.execute(
                text(f"SELECT COUNT(*) FROM `{table_name}`")
            ).scalar()

        if actual_count != inserted_count:
            raise RuntimeError(
                f"Record count mismatch in {table_name}. "
                f"Expected {inserted_count}, "
                f"found {actual_count}."
            )

        total_records += inserted_count
        loaded_tables += 1

        print(
            f"Successfully inserted {inserted_count:,} records."
        )

    return loaded_tables, total_records


def initialize_account_id_sequence(engine):
    """
    Initialize the next account ID after loading synthetic data.
    """

    print("\nInitializing account ID sequence...")

    with engine.begin() as connection:

        # Find the highest existing account ID
        highest_id = connection.execute(
            text("""
                SELECT COALESCE(MAX(user_id), 0)
                FROM accounts
            """)
        ).scalar()

        next_id = highest_id + 1

        # Initialize or safely update the counter
        connection.execute(
            text("""
                INSERT INTO id_sequences
                    (sequence_name, next_value)
                VALUES
                    ('account_user_id', :next_id)
                ON DUPLICATE KEY UPDATE
                    next_value = GREATEST(next_value, :next_id)
            """),
            {"next_id": next_id}
        )

    print(f"Next account ID: {next_id}")

    return next_id


def validate_foreign_keys(engine):
    """Count foreign-key relationships defined in the database."""

    print("\nValidating foreign-key definitions...")

    with engine.connect() as connection:

        result = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM information_schema.KEY_COLUMN_USAGE
                WHERE TABLE_SCHEMA = :database_name
                AND REFERENCED_TABLE_NAME IS NOT NULL
            """),
            {"database_name": cfg.DB_NAME}
        )

        fk_count = result.scalar()

    print(f"Foreign-key relationships: {fk_count}")

    return fk_count


def main():

    print("=" * 60)
    print("SAHAAYA DATABASE CREATION")
    print("=" * 60)

    print(f"\nDatabase: {cfg.DB_NAME}")
    print(f"Schema: {SCHEMA}")

    # Check required files first
    check_required_files()

    # Ask for confirmation
    confirm = input(
        "\nThis script will create a NEW database "
        "and load the CSV files.\n"
        "It will NOT delete or modify an existing database.\n"
        "Type YES to continue: "
    ).strip()

    if confirm != "YES":
        print("\nDatabase creation cancelled.")
        return

    # Create database only if it does not already exist
    created = create_database()

    if not created:
        print(
            "\nSetup stopped safely. "
            "Your existing database has been preserved."
        )
        return

    # Connect to the newly created database
    engine = cfg.get_engine()

    try:

        # Create tables
        create_tables(engine)

        # Load CSV data
        loaded_tables, total_records = load_csv_data(engine)

        # Initialize account ID sequence
        next_account_id = initialize_account_id_sequence(engine)

        # Validate foreign keys
        fk_count = validate_foreign_keys(engine)

        # Final summary
        print("\n" + "=" * 60)
        print("SAHAAYA DATABASE SETUP COMPLETED")
        print("=" * 60)

        print(f"Database: {cfg.DB_NAME}")
        print(f"Tables loaded: {loaded_tables}")
        print(f"Total records inserted: {total_records:,}")
        print(f"Foreign-key relationships: {fk_count}")
        print(f"Next account ID: {next_account_id}")

        print("\nDatabase setup completed successfully.")

    finally:
        engine.dispose()


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
