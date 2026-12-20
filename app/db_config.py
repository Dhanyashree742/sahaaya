
"""Database connection settings for MySQL Server.

Make sure the MySQL80 Windows service is running
before executing any database script.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

DB_USER = os.environ.get("SAHAAYA_DB_USER", "root")
DB_PASS = os.environ.get("SAHAAYA_DB_PASS")
DB_HOST = os.environ.get("SAHAAYA_DB_HOST", "127.0.0.1")
DB_PORT = os.environ.get("SAHAAYA_DB_PORT", "3306")
DB_NAME = os.environ.get("SAHAAYA_DB_NAME", "sahaaya")


def server_url():
    if not DB_PASS:
        raise ValueError(
            "SAHAAYA_DB_PASS environment variable is not configured."
        )

    return URL.create(
        drivername="mysql+pymysql",
        username=DB_USER,
        password=DB_PASS,
        host=DB_HOST,
        port=int(DB_PORT),
        query={"charset": "utf8mb4"}
    )


def get_engine():
    return create_engine(
        server_url().set(database=DB_NAME)
    )
