
"""Main entry point for the SAHAAYA Flask application."""

import os

from flask import Flask
from flask_wtf.csrf import CSRFProtect


csrf = CSRFProtect()


def create_app():
    app = Flask(__name__)

    secret_key = os.environ.get("SAHAAYA_SECRET_KEY")

    if not secret_key:
        raise RuntimeError(
            "SAHAAYA_SECRET_KEY environment variable is not configured."
        )

    app.config["SECRET_KEY"] = secret_key

    # Session cookie security
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    # Enable CSRF protection for POST forms
    csrf.init_app(app)

    # Register application routes
    from app.routes import main
    app.register_blueprint(main)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
