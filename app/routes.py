
"""Flask routes for the SAHAAYA application."""

from datetime import date
from sqlalchemy import text
from app.db_config import get_engine

from functools import wraps

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

from app.registration import register_user
from app.auth import authenticate_user
from app.admin import (
    get_pending_users,
    approve_user,
    reject_user
)
import traceback

main = Blueprint("main", __name__)


# --------------------------------------------------
# Access control
# --------------------------------------------------

def login_required(view):
    """Allow access only to logged-in users."""

    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("main.login"))

        return view(*args, **kwargs)

    return wrapped_view


def admin_required(view):
    """Allow access only to logged-in administrators."""

    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in first.", "warning")
            return redirect(url_for("main.login"))

        if session.get("role") != "admin":
            flash("You are not authorised to access this page.", "danger")
            return redirect(url_for("main.dashboard"))

        return view(*args, **kwargs)

    return wrapped_view


# --------------------------------------------------
# Home
# --------------------------------------------------

@main.route("/")
def home():

    if "user_id" in session:
        if session.get("role") == "admin":
            return redirect(url_for("main.admin_dashboard"))

        return redirect(url_for("main.dashboard"))

    return redirect(url_for("main.login"))


# --------------------------------------------------
# Registration
# --------------------------------------------------

@main.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "")
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        role = request.form.get("role", "")
        phone = request.form.get("phone", "")

        try:
            user_id = register_user(
                name=name,
                email=email,
                password=password,
                role=role,
                phone=phone
            )

            flash(
                "Registration successful! Your account is waiting for admin approval.",
                "success"
            )

            return redirect(url_for("main.login"))

        except ValueError as error:
            flash(str(error), "danger")

        except Exception:
            flash(
                "Registration could not be completed. Please try again.",
                "danger"
            )

    return render_template("register.html")


# --------------------------------------------------
# Login
# --------------------------------------------------

@main.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        if session.get("role") == "admin":
            return redirect(url_for("main.admin_dashboard"))

        return redirect(url_for("main.dashboard"))

    if request.method == "POST":

        email = request.form.get("email", "")
        password = request.form.get("password", "")

        try:
            result = authenticate_user(email, password)

            if result["status"] == "success":

                session.clear()

                session["user_id"] = result["user_id"]
                session["name"] = result["name"]
                session["email"] = result["email"]
                session["role"] = result["role"]

                flash("Login successful!", "success")

                if result["role"] == "admin":
                    return redirect(url_for("main.admin_dashboard"))

                return redirect(url_for("main.dashboard"))

            flash(result["message"], "danger")

        except Exception:
          traceback.print_exc()

          flash(
              "Unable to process login. Please try again.",
              "danger"
         )

    return render_template("login.html")


# --------------------------------------------------
# Logout
# --------------------------------------------------

@main.route("/logout", methods=["POST"])
@login_required
def logout():

    session.clear()

    flash("You have been logged out successfully.", "success")

    return redirect(url_for("main.login"))


# --------------------------------------------------
# User dashboard
# --------------------------------------------------

@main.route("/dashboard")
@login_required
def dashboard():

    if session.get("role") == "admin":
        return redirect(url_for("main.admin_dashboard"))

    return render_template(
        "dashboard.html",
        name=session.get("name"),
        role=session.get("role")
    )

# --------------------------------------------------
# Healthcare Management
# --------------------------------------------------

@main.route("/healthcare", methods=["GET", "POST"])
@login_required
def healthcare():

    # This first version is for elderly users.
    if session.get("role") != "elderly":
        flash("Healthcare profile access is currently available to elderly users only.", "warning")
        return redirect(url_for("main.dashboard"))

    engine = get_engine()
    user_id = session["user_id"]

    blood_groups = [
        "A+", "A-", "B+", "B-",
        "AB+", "AB-", "O+", "O-"
    ]

    try:
        if request.method == "POST":

            dob_input = request.form.get("date_of_birth", "").strip()
            blood_group = request.form.get("blood_group", "").strip()
            medical_history = request.form.get("medical_history", "").strip()
            allergies = request.form.get("allergies", "").strip()

            # Validate date of birth
            try:
                date_of_birth = date.fromisoformat(dob_input)
            except ValueError:
                flash("Please enter a valid date of birth.", "danger")
                return redirect(url_for("main.healthcare"))

            if date_of_birth > date.today():
                flash("Date of birth cannot be in the future.", "danger")
                return redirect(url_for("main.healthcare"))

            if blood_group and blood_group not in blood_groups:
                flash("Please select a valid blood group.", "danger")
                return redirect(url_for("main.healthcare"))

            if len(allergies) > 100:
                flash("Allergy information must not exceed 100 characters.", "danger")
                return redirect(url_for("main.healthcare"))

            with engine.begin() as connection:

                existing_profile = connection.execute(
                    text("""
                        SELECT user_id
                        FROM health_profiles
                        WHERE user_id = :user_id
                    """),
                    {"user_id": user_id}
                ).fetchone()

                if existing_profile:
                    connection.execute(
                        text("""
                            UPDATE health_profiles
                            SET date_of_birth = :dob,
                                blood_group = :blood_group,
                                medical_history = :medical_history,
                                allergies = :allergies
                            WHERE user_id = :user_id
                        """),
                        {
                            "dob": date_of_birth,
                            "blood_group": blood_group or None,
                            "medical_history": medical_history or None,
                            "allergies": allergies or None,
                            "user_id": user_id
                        }
                    )

                else:
                    connection.execute(
                        text("""
                            INSERT INTO health_profiles
                            (user_id, date_of_birth, blood_group,
                             medical_history, allergies)
                            VALUES
                            (:user_id, :dob, :blood_group,
                             :medical_history, :allergies)
                        """),
                        {
                            "user_id": user_id,
                            "dob": date_of_birth,
                            "blood_group": blood_group or None,
                            "medical_history": medical_history or None,
                            "allergies": allergies or None
                        }
                    )

            flash("Healthcare profile saved successfully.", "success")
            return redirect(url_for("main.healthcare"))

        # Retrieve the user's existing healthcare profile
        with engine.connect() as connection:
            profile = connection.execute(
                text("""
                    SELECT date_of_birth, blood_group,
                           medical_history, allergies
                    FROM health_profiles
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id}
            ).mappings().first()

        age = None

        if profile and profile["date_of_birth"]:
            dob = profile["date_of_birth"]
            today = date.today()
            age = today.year - dob.year - (
                (today.month, today.day) < (dob.month, dob.day)
            )

        return render_template(
    "healthcare.html",
    profile=profile,
    age=age,
    blood_groups=blood_groups,
    today=date.today().isoformat()
)

    except Exception:
        flash("Unable to process your healthcare profile. Please try again.", "danger")
        return redirect(url_for("main.dashboard"))

    finally:
        engine.dispose()





# --------------------------------------------------
# Admin dashboard
# --------------------------------------------------

@main.route("/admin")
@admin_required
def admin_dashboard():

    try:
        pending_users = get_pending_users(
            session["user_id"]
        )

        return render_template(
            "admin_dashboard.html",
            pending_users=pending_users
        )

    except PermissionError:
        session.clear()
        flash("Administrator verification failed. Please log in again.", "danger")
        return redirect(url_for("main.login"))

    except Exception:
        flash("Unable to load pending registrations.", "danger")
        return redirect(url_for("main.login"))


# --------------------------------------------------
# Approve registration
# --------------------------------------------------

@main.route("/admin/approve/<int:user_id>", methods=["POST"])
@admin_required
def approve_registration(user_id):

    try:
        message = approve_user(
            session["user_id"],
            user_id
        )

        flash(message, "success")

    except PermissionError:
        session.clear()
        flash("Administrator verification failed.", "danger")
        return redirect(url_for("main.login"))

    except Exception:
        flash("Unable to approve this registration.", "danger")

    return redirect(url_for("main.admin_dashboard"))


# --------------------------------------------------
# Reject registration
# --------------------------------------------------

@main.route("/admin/reject/<int:user_id>", methods=["POST"])
@admin_required
def reject_registration(user_id):

    try:
        message = reject_user(
            session["user_id"],
            user_id
        )

        flash(message, "success")

    except PermissionError:
        session.clear()
        flash("Administrator verification failed.", "danger")
        return redirect(url_for("main.login"))

    except Exception:
        flash("Unable to reject this registration.", "danger")

    return redirect(url_for("main.admin_dashboard"))
