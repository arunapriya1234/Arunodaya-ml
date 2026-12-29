import hashlib
import logging
import os
import re
import secrets
import smtplib
import sqlite3
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    send_from_directory,
    request,
    session,
    url_for,
)
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_wtf import CSRFProtect, FlaskForm
from flask_wtf.csrf import generate_csrf
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from wtforms import (
    BooleanField,
    IntegerField,
    PasswordField,
    SelectField,
    StringField,
    SubmitField,
    TextAreaField,
)
from wtforms.validators import DataRequired, EqualTo, Length, NumberRange, Optional, ValidationError

from services.account_store import (
    close_db,
    get_dance_forms,
    get_db,
    initialize_database,
    record_practice_seconds,
    serialize_profile,
)
from services.hasta_curriculum import (
    ASAMYUKTA_HASTAS,
    SAMYUKTA_HASTAS,
    get_hasta_groups,
)
from services.practice_analyzer import PracticeAnalyzer, PracticeStateStore


ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
EMAIL_PATTERN = re.compile(r"^[^@\s]{1,64}@[^@\s.]+(?:\.[^@\s.]+)+$")
LOGIN_FAILURE_LIMIT = 8
LOGIN_FAILURE_WINDOW = 15 * 60
PASSWORD_RESET_MAX_AGE = 60 * 60
ALLOWED_NOTE_CATEGORIES = (
    ("theory", "Theory"),
    ("mudras", "Hasta mudras"),
    ("adavu", "Adavus and technique"),
    ("abhinaya", "Abhinaya"),
    ("exam", "Exam preparation"),
    ("general", "General"),
)
MAX_STUDY_NOTE_SIZE = 25 * 1024 * 1024
STORED_NOTE_PATTERN = re.compile(r"^[0-9a-f]{32}\.pdf$")
HASTA_UI_LANGUAGES = {"sa", "en", "kn"}
logger = logging.getLogger(__name__)

def _group_mudra_classes(classes):
    available = {name.casefold(): name for name in classes}
    groups = []
    for label, order in (
        (
            "Asamyukta Hasta",
            tuple(item[2] for item in ASAMYUKTA_HASTAS),
        ),
        (
            "Samyukta Hasta",
            tuple(item[2] for item in SAMYUKTA_HASTAS),
        ),
    ):
        groups.append(
            {
                "name": label,
                "classes": [
                    available[name.casefold()]
                    for name in order
                    if name.casefold() in available
                ],
            }
        )

    ordered_names = {
        name.casefold()
        for order in (
            tuple(item[2] for item in ASAMYUKTA_HASTAS),
            tuple(item[2] for item in SAMYUKTA_HASTAS),
        )
        for name in order
    }
    ungrouped = [name for name in classes if name.casefold() not in ordered_names]
    if ungrouped:
        groups.append({"name": "Other trained mudras", "classes": ungrouped})
    return groups


class User(UserMixin):
    def __init__(self, row):
        self.id = int(row["id"])
        self.email = row["email"]
        self.role = row["role"]
        self.display_name = row["display_name"]
        self.dance_form = row["dance_form"]
        self.experience_level = row["experience_level"]
        self.weekly_goal_minutes = row["weekly_goal_minutes"]


class SignupForm(FlaskForm):
    display_name = StringField("Name", validators=[DataRequired(), Length(min=2, max=60)])
    email = StringField("Email", validators=[DataRequired(), Length(max=254)])
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(),
            Length(min=12, max=128, message="Use a password between 12 and 128 characters."),
        ],
    )
    confirm_password = PasswordField(
        "Confirm password", validators=[DataRequired(), EqualTo("password")]
    )
    dance_form = SelectField("Dance form", validators=[DataRequired()])
    experience_level = SelectField(
        "Experience",
        choices=[
            ("beginner", "Beginner"),
            ("intermediate", "Intermediate"),
            ("advanced", "Advanced"),
        ],
    )
    submit = SubmitField("Create my account")

    def validate_email(self, field):
        normalized = field.data.strip().casefold()
        if not EMAIL_PATTERN.fullmatch(normalized):
            raise ValidationError("Enter a valid email address.")
        if normalized == current_app.config.get("ADMIN_EMAIL", ""):
            raise ValidationError(
                "This address is reserved for the configured administrator account."
            )
        if get_db().execute(
            "SELECT 1 FROM users WHERE email = ?", (normalized,)
        ).fetchone():
            raise ValidationError("An account with that email already exists.")
        field.data = normalized


class LoginForm(FlaskForm):
    email = StringField("Email", validators=[DataRequired(), Length(max=254)])
    password = PasswordField("Password", validators=[DataRequired(), Length(max=128)])
    remember = BooleanField("Keep me signed in")
    submit = SubmitField("Log in")

    def validate_email(self, field):
        normalized = field.data.strip().casefold()
        if not EMAIL_PATTERN.fullmatch(normalized):
            raise ValidationError("Enter a valid email address.")
        field.data = normalized


class ForgotPasswordForm(FlaskForm):
    email = StringField("Email", validators=[DataRequired(), Length(max=254)])
    submit = SubmitField("Send reset link")


class ResetPasswordForm(FlaskForm):
    password = PasswordField(
        "New password",
        validators=[
            DataRequired(),
            Length(min=12, max=128, message="Use a password between 12 and 128 characters."),
        ],
    )
    confirm_password = PasswordField(
        "Confirm new password", validators=[DataRequired(), EqualTo("password")]
    )
    submit = SubmitField("Update password")


class ProfileForm(FlaskForm):
    display_name = StringField("Name", validators=[DataRequired(), Length(min=2, max=60)])
    dance_form = SelectField("Dance form", validators=[DataRequired()])
    experience_level = SelectField(
        "Experience",
        choices=[
            ("beginner", "Beginner"),
            ("intermediate", "Intermediate"),
            ("advanced", "Advanced"),
        ],
    )
    weekly_goal_minutes = IntegerField(
        "Weekly practice goal (minutes)",
        validators=[DataRequired(), NumberRange(min=15, max=840)],
    )
    submit = SubmitField("Save profile")


class StudyNoteForm(FlaskForm):
    title = StringField("Note title", validators=[DataRequired(), Length(min=3, max=120)])
    description = TextAreaField(
        "Description",
        validators=[Optional(), Length(max=1000)],
    )
    dance_form = SelectField("Dance form", validators=[DataRequired()])
    category = SelectField(
        "Study area",
        choices=ALLOWED_NOTE_CATEGORIES,
        validators=[DataRequired()],
    )
    published = BooleanField("Publish to students")
    submit = SubmitField("Add study note")


def _load_user(user_id):
    row = get_db().execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    configured_admin = current_app.config.get("ADMIN_EMAIL", "")
    if row and configured_admin and row["email"].casefold() == configured_admin:
        if row["role"] != "admin":
            get_db().execute("UPDATE users SET role = 'admin' WHERE id = ?", (row["id"],))
            get_db().commit()
            row = get_db().execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
    return User(row) if row else None


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped_view(*args, **kwargs):
        if current_user.role != "admin":
            abort(403)
        return view(*args, **kwargs)

    return wrapped_view


def _reset_serializer():
    return URLSafeTimedSerializer(current_app_secret(), salt="arunodaya-password-reset-v1")


def current_app_secret():
    from flask import current_app as flask_current_app

    return flask_current_app.config["SECRET_KEY"]


def _send_reset_email(email: str, reset_url: str) -> None:
    host = os.environ.get("SMTP_HOST", "").strip()
    sender = os.environ.get("SMTP_FROM", "").strip()
    if not host or not sender:
        raise RuntimeError("SMTP_HOST and SMTP_FROM are required to send password reset email.")

    message = EmailMessage()
    message["Subject"] = "Reset your Arunodaya password"
    message["From"] = sender
    message["To"] = email
    message.set_content(
        "We received a request to reset your Arunodaya password.\n\n"
        f"Use this one-time link within one hour:\n{reset_url}\n\n"
        "If you did not request this change, you can ignore this email."
    )
    port = int(os.environ.get("SMTP_PORT", "587"))
    username = os.environ.get("SMTP_USER", "")
    password = os.environ.get("SMTP_PASSWORD", "")
    timeout = 15
    with smtplib.SMTP(host, port, timeout=timeout) as server:
        server.ehlo()
        if os.environ.get("SMTP_USE_TLS", "true").casefold() != "false":
            server.starttls()
            server.ehlo()
        if username:
            server.login(username, password)
        server.send_message(message)


def _make_reset_token(user_id: int) -> tuple[str, str]:
    nonce = secrets.token_urlsafe(32)
    token = _reset_serializer().dumps({"uid": user_id, "nonce": nonce})
    return token, hashlib.sha256(nonce.encode("utf-8")).hexdigest()


def _reset_record_is_valid(user_id: int, nonce: str) -> bool:
    token_hash = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
    row = get_db().execute(
        """
        SELECT 1 FROM password_reset_tokens
        WHERE user_id = ? AND token_hash = ? AND used_at IS NULL AND expires_at > ?
        """,
        (user_id, token_hash, int(time.time())),
    ).fetchone()
    return row is not None


def _check_login_limiter(email: str, ip_address: str) -> bool:
    row = get_db().execute(
        "SELECT window_started, attempts FROM login_failures WHERE email = ? AND ip_address = ?",
        (email, ip_address),
    ).fetchone()
    if row is None:
        return True
    if int(time.time()) - row["window_started"] >= LOGIN_FAILURE_WINDOW:
        return True
    return row["attempts"] < LOGIN_FAILURE_LIMIT


def _record_login_failure(email: str, ip_address: str) -> None:
    now = int(time.time())
    connection = get_db()
    connection.execute(
        """
        INSERT INTO login_failures(email, ip_address, window_started, attempts)
        VALUES (?, ?, ?, 1)
        ON CONFLICT(email, ip_address) DO UPDATE SET
            window_started = CASE
                WHEN ? - window_started >= ? THEN ?
                ELSE window_started
            END,
            attempts = CASE
                WHEN ? - window_started >= ? THEN 1
                ELSE attempts + 1
            END
        """,
        (
            email,
            ip_address,
            now,
            now,
            LOGIN_FAILURE_WINDOW,
            now,
            now,
            LOGIN_FAILURE_WINDOW,
        ),
    )
    connection.commit()


def create_app(analyzer_factory=PracticeAnalyzer, database_path=None, secret_key=None):
    app = Flask(__name__)
    os.makedirs(app.instance_path, exist_ok=True)
    app.config.update(
        SECRET_KEY=secret_key or os.environ.get("SESSION_SECRET") or secrets.token_hex(32),
        DATABASE=database_path
        or os.environ.get("ARUNODAYA_DATABASE")
        or os.path.join(app.instance_path, "arunodaya.sqlite3"),
        ADMIN_EMAIL=os.environ.get("ADMIN_EMAIL", "").strip().casefold(),
        STUDY_NOTES_FOLDER=os.environ.get("STUDY_NOTES_FOLDER")
        or os.path.join(app.instance_path, "study-notes"),
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").casefold()
        in ("1", "true", "yes"),
        REMEMBER_COOKIE_HTTPONLY=True,
        REMEMBER_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
        WTF_CSRF_TIME_LIMIT=12 * 60 * 60,
        WTF_CSRF_HEADERS=["X-CSRFToken"],
    )
    if not (secret_key or os.environ.get("SESSION_SECRET")) and not app.config["TESTING"]:
        logger.warning(
            "SESSION_SECRET is not set. Sessions and password-reset links will expire "
            "when this process restarts."
        )

    database_parent = os.path.dirname(os.path.abspath(app.config["DATABASE"]))
    os.makedirs(database_parent, exist_ok=True)
    os.makedirs(app.config["STUDY_NOTES_FOLDER"], exist_ok=True)
    initialize_database(app.config["DATABASE"])
    app.teardown_appcontext(close_db)

    csrf = CSRFProtect()
    csrf.init_app(app)
    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.login_message = "Please log in to access your practice studio."
    login_manager.login_message_category = "info"
    login_manager.init_app(app)
    login_manager.user_loader(_load_user)

    analyzer_lock = threading.Lock()
    state_store = PracticeStateStore()
    analyzer = None

    def get_analyzer():
        nonlocal analyzer
        if analyzer is None:
            with analyzer_lock:
                if analyzer is None:
                    analyzer = analyzer_factory(
                        model_dir=os.environ.get(
                            "MUDRA_MODEL_DIR", "outputs/models/landmark_mlp"
                        )
                    )
        return analyzer

    @app.context_processor
    def inject_shared_template_values():
        return {"csrf_token": generate_csrf}

    @app.errorhandler(413)
    def request_too_large(error):
        return jsonify(
            error=f"Upload is too large. Maximum video size is 200 MB (HTTP {error.code})."
        ), 413

    @app.errorhandler(ValueError)
    def invalid_request(error):
        return jsonify(error=str(error)), 400

    @login_manager.unauthorized_handler
    def handle_unauthorized():
        if request.path.startswith("/api/"):
            return jsonify(error="Please log in to use the practice studio."), 401
        return redirect(url_for("login", next=request.full_path))

    @app.get("/")
    def home():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        form = SignupForm()
        forms = get_dance_forms(get_db())
        form.dance_form.choices = [(item["slug"], item["name"]) for item in forms]
        if form.validate_on_submit():
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cursor = get_db().execute(
                """
                INSERT INTO users(
                    email, password_hash, display_name, dance_form,
                    experience_level, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    form.email.data,
                    generate_password_hash(form.password.data, method="scrypt"),
                    form.display_name.data.strip(),
                    form.dance_form.data,
                    form.experience_level.data,
                    now,
                ),
            )
            get_db().commit()
            user = _load_user(str(cursor.lastrowid))
            session.clear()
            login_user(user, fresh=True)
            session.permanent = True
            flash("Welcome to Arunodaya. Your practice space is ready.", "success")
            return redirect(url_for("dashboard"))
        return render_template("signup.html", form=form, dance_forms=forms)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        form = LoginForm()
        if form.validate_on_submit():
            email = form.email.data.strip().casefold()
            ip_address = request.remote_addr or "unknown"
            if not _check_login_limiter(email, ip_address):
                flash("Too many attempts. Wait 15 minutes, then try again.", "error")
                return render_template("login.html", form=form), 429
            row = get_db().execute(
                "SELECT * FROM users WHERE email = ?", (email,)
            ).fetchone()
            valid = row is not None and check_password_hash(
                row["password_hash"], form.password.data
            )
            if not valid:
                _record_login_failure(email, ip_address)
                flash("Email or password is incorrect.", "error")
                return render_template("login.html", form=form), 401
            get_db().execute(
                "DELETE FROM login_failures WHERE email = ? AND ip_address = ?",
                (email, ip_address),
            )
            get_db().commit()
            session.clear()
            login_user(User(row), remember=form.remember.data, fresh=True)
            session.permanent = True
            return redirect(url_for("dashboard"))
        return render_template("login.html", form=form)

    @app.post("/logout")
    @login_required
    def logout():
        logout_user()
        session.clear()
        flash("You have been logged out.", "success")
        return redirect(url_for("home"))

    @app.route("/forgot-password", methods=["GET", "POST"])
    def forgot_password():
        form = ForgotPasswordForm()
        if form.validate_on_submit():
            email = form.email.data.strip().casefold()
            row = get_db().execute(
                "SELECT id FROM users WHERE email = ?", (email,)
            ).fetchone()
            if row:
                token, token_hash = _make_reset_token(row["id"])
                expires_at = int(time.time()) + PASSWORD_RESET_MAX_AGE
                get_db().execute(
                    "UPDATE password_reset_tokens SET used_at = ? "
                    "WHERE user_id = ? AND used_at IS NULL",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), row["id"]),
                )
                get_db().execute(
                    "INSERT INTO password_reset_tokens(user_id, token_hash, expires_at) "
                    "VALUES (?, ?, ?)",
                    (row["id"], token_hash, expires_at),
                )
                get_db().commit()
                public_base = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
                if public_base and not (
                    public_base.startswith("https://")
                    or public_base.startswith("http://127.0.0.1")
                    or public_base.startswith("http://localhost")
                ):
                    logger.error("PUBLIC_BASE_URL must use HTTPS outside localhost.")
                else:
                    reset_path = url_for("reset_password", token=token)
                    reset_url = f"{public_base}{reset_path}" if public_base else url_for(
                        "reset_password", token=token, _external=True
                    )
                    try:
                        _send_reset_email(email, reset_url)
                    except (OSError, smtplib.SMTPException, RuntimeError, ValueError):
                        logger.exception("Password reset email could not be sent.")
            flash(
                "If an account matches that email and email delivery is configured, "
                "a one-time reset link will arrive shortly.",
                "info",
            )
            return redirect(url_for("forgot_password"))
        return render_template("forgot_password.html", form=form)

    @app.route("/reset-password/<token>", methods=["GET", "POST"])
    def reset_password(token):
        form = ResetPasswordForm()
        try:
            payload = _reset_serializer().loads(token, max_age=PASSWORD_RESET_MAX_AGE)
            user_id = int(payload["uid"])
            nonce = str(payload["nonce"])
        except (BadSignature, SignatureExpired, KeyError, TypeError, ValueError):
            flash("That reset link is invalid or has expired. Request a new one.", "error")
            return redirect(url_for("forgot_password"))

        if not _reset_record_is_valid(user_id, nonce):
            flash("That reset link has already been used or has expired.", "error")
            return redirect(url_for("forgot_password"))
        if form.validate_on_submit():
            token_hash = hashlib.sha256(nonce.encode("utf-8")).hexdigest()
            connection = get_db()
            cursor = connection.execute(
                """
                UPDATE password_reset_tokens SET used_at = ?
                WHERE user_id = ? AND token_hash = ? AND used_at IS NULL AND expires_at > ?
                """,
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    user_id,
                    token_hash,
                    int(time.time()),
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                flash("That reset link has already been used or has expired.", "error")
                return redirect(url_for("forgot_password"))
            connection.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (generate_password_hash(form.password.data, method="scrypt"), user_id),
            )
            connection.execute(
                "UPDATE password_reset_tokens SET used_at = ? "
                "WHERE user_id = ? AND used_at IS NULL",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), user_id),
            )
            connection.commit()
            flash("Your password was updated. Please log in with your new password.", "success")
            return redirect(url_for("login"))
        return render_template("reset_password.html", form=form)

    @app.get("/dashboard")
    @login_required
    def dashboard():
        return render_template(
            "dashboard.html",
            student_name=current_user.display_name,
            dance_form=current_user.dance_form,
        )

    @app.get("/notes")
    @login_required
    def study_notes():
        forms = get_dance_forms(get_db())
        dance_form = request.args.get("dance_form", "").strip().casefold()
        valid_forms = {item["slug"] for item in forms}
        if dance_form and dance_form not in valid_forms:
            abort(404)
        query = """
            SELECT notes.id, notes.title, notes.description, notes.dance_form,
                   forms.name AS dance_form_name, notes.category, notes.file_size,
                   notes.created_at, users.display_name AS uploaded_by
            FROM study_notes AS notes
            JOIN dance_forms AS forms ON forms.slug = notes.dance_form
            JOIN users ON users.id = notes.uploaded_by
            WHERE notes.is_published = 1
        """
        parameters = ()
        if dance_form:
            query += " AND notes.dance_form = ?"
            parameters = (dance_form,)
        query += " ORDER BY notes.created_at DESC, notes.id DESC"
        notes = get_db().execute(query, parameters).fetchall()
        return render_template(
            "study_notes.html",
            notes=notes,
            dance_forms=forms,
            selected_dance_form=dance_form,
        )

    @app.get("/notes/<int:note_id>/download")
    @login_required
    def download_study_note(note_id):
        note = get_db().execute(
            """
            SELECT stored_filename, original_filename, is_published
            FROM study_notes WHERE id = ?
            """,
            (note_id,),
        ).fetchone()
        if note is None or (not note["is_published"] and current_user.role != "admin"):
            abort(404)
        if not STORED_NOTE_PATTERN.fullmatch(note["stored_filename"]):
            logger.error("Study note %s has an invalid stored filename.", note_id)
            abort(404)
        response = send_from_directory(
            app.config["STUDY_NOTES_FOLDER"],
            note["stored_filename"],
            mimetype="application/pdf",
            as_attachment=True,
            download_name=note["original_filename"],
        )
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.route("/admin/notes", methods=["GET", "POST"])
    @admin_required
    def admin_notes():
        form = StudyNoteForm()
        forms = get_dance_forms(get_db())
        form.dance_form.choices = [(item["slug"], item["name"]) for item in forms]
        if form.validate_on_submit():
            upload = request.files.get("pdf")
            if upload is None or not upload.filename:
                form_error = "Choose a PDF file to upload."
                return _render_admin_notes(form, form_error=form_error)
            if Path(upload.filename).suffix.casefold() != ".pdf":
                form_error = "Only PDF files are supported."
                return _render_admin_notes(form, form_error=form_error)
            upload.stream.seek(0, os.SEEK_END)
            file_size = upload.stream.tell()
            upload.stream.seek(0)
            if file_size < 5 or file_size > MAX_STUDY_NOTE_SIZE:
                form_error = "Choose a non-empty PDF that is 25 MB or smaller."
                return _render_admin_notes(form, form_error=form_error)
            if upload.stream.read(5) != b"%PDF-":
                form_error = "The selected file does not appear to be a valid PDF."
                return _render_admin_notes(form, form_error=form_error)
            upload.stream.seek(0)
            original_filename = secure_filename(Path(upload.filename).name)
            if not original_filename:
                original_filename = "study-note.pdf"
            stored_filename = f"{uuid.uuid4().hex}.pdf"
            stored_path = os.path.join(app.config["STUDY_NOTES_FOLDER"], stored_filename)
            upload.save(stored_path)
            try:
                get_db().execute(
                    """
                    INSERT INTO study_notes(
                        title, description, dance_form, category, original_filename,
                        stored_filename, file_size, uploaded_by, is_published, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        form.title.data.strip(),
                        (form.description.data or "").strip(),
                        form.dance_form.data,
                        form.category.data,
                        original_filename,
                        stored_filename,
                        file_size,
                        current_user.id,
                        int(form.published.data),
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
                get_db().commit()
            except sqlite3.Error:
                os.unlink(stored_path)
                raise
            flash("Your study note has been added.", "success")
            return redirect(url_for("admin_notes"))

        return _render_admin_notes(form)

    @app.post("/admin/notes/<int:note_id>/publish")
    @admin_required
    def toggle_study_note_publication(note_id):
        note = get_db().execute(
            "SELECT is_published FROM study_notes WHERE id = ?", (note_id,)
        ).fetchone()
        if note is None:
            abort(404)
        get_db().execute(
            "UPDATE study_notes SET is_published = ? WHERE id = ?",
            (int(not note["is_published"]), note_id),
        )
        get_db().commit()
        flash("Study note visibility updated.", "success")
        return redirect(url_for("admin_notes"))

    @app.post("/admin/notes/<int:note_id>/delete")
    @admin_required
    def delete_study_note(note_id):
        connection = get_db()
        note = connection.execute(
            "SELECT stored_filename FROM study_notes WHERE id = ?", (note_id,)
        ).fetchone()
        if note is None:
            abort(404)
        stored_filename = note["stored_filename"]
        if not STORED_NOTE_PATTERN.fullmatch(stored_filename):
            logger.error("Study note %s has an invalid stored filename.", note_id)
            abort(404)
        stored_path = os.path.join(app.config["STUDY_NOTES_FOLDER"], stored_filename)
        if os.path.exists(stored_path):
            os.unlink(stored_path)
        connection.execute("DELETE FROM study_notes WHERE id = ?", (note_id,))
        connection.commit()
        flash("Study note removed.", "success")
        return redirect(url_for("admin_notes"))

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        form = ProfileForm()
        forms = get_dance_forms(get_db())
        form.dance_form.choices = [(item["slug"], item["name"]) for item in forms]
        if request.method == "GET":
            form.display_name.data = current_user.display_name
            form.dance_form.data = current_user.dance_form
            form.experience_level.data = current_user.experience_level
            form.weekly_goal_minutes.data = current_user.weekly_goal_minutes
        if form.validate_on_submit():
            get_db().execute(
                """
                UPDATE users SET display_name = ?, dance_form = ?, experience_level = ?,
                    weekly_goal_minutes = ?
                WHERE id = ?
                """,
                (
                    form.display_name.data.strip(),
                    form.dance_form.data,
                    form.experience_level.data,
                    form.weekly_goal_minutes.data,
                    current_user.id,
                ),
            )
            get_db().commit()
            flash("Your student profile and weekly goal have been saved.", "success")
            return redirect(url_for("profile"))
        return render_template(
            "profile.html",
            form=form,
            profile=serialize_profile(get_db(), current_user),
            dance_forms=forms,
        )

    @app.get("/practice")
    @login_required
    def practice():
        return redirect(url_for("dashboard"))

    def render_module(module, title, description, instructions, template):
        return render_template(
            template,
            module=module,
            title=title,
            description=description,
            instructions=instructions,
        )

    @app.get("/modules/hasta")
    @login_required
    def hasta_module():
        return render_module(
            "hasta",
            "Hasta Mudra Recognition",
            "Practise a clear hand shape and view the model's best-supported Hasta prediction.",
            "Keep both hands fully visible, palms facing the camera, with fingers separated and good lighting.",
            "hasta_module.html",
        )

    @app.get("/modules/navarasa")
    @login_required
    def navarasa_module():
        return render_module(
            "navarasa",
            "Navarasa",
            "Explore an approximate expression estimate from facial blendshape cues.",
            "Face the camera directly, keep your face well lit, and make one expression at a time.",
            "navarasa_module.html",
        )

    @app.get("/modules/posture")
    @login_required
    def posture_module():
        return render_module(
            "posture",
            "Body Posture Detection",
            "Review basic body alignment and Aramandi cues from visible pose landmarks.",
            "Stand far enough back for your shoulders, hips, knees, and ankles to remain in frame.",
            "posture_module.html",
        )

    @app.get("/hasta")
    @login_required
    def hasta_curriculum():
        language = request.args.get("lang", "en")
        if language not in HASTA_UI_LANGUAGES:
            abort(400)
        groups = get_hasta_groups(get_analyzer().mudra_classes)
        return render_template(
            "hasta_curriculum.html",
            groups=groups,
            language=language,
        )

    @app.get("/api/classes")
    @login_required
    def classes():
        service = get_analyzer()
        if not getattr(service, "hasta_available", True):
            return jsonify(
                error=getattr(
                    service, "hasta_error", "Hasta Mudra model is unavailable."
                ),
                classes=[],
                groups=[],
                hasta_available=False,
            ), 503
        available_classes = service.mudra_classes
        return jsonify(
            classes=available_classes,
            groups=_group_mudra_classes(available_classes),
        )

    @app.post("/api/frame")
    @login_required
    def analyze_frame():
        image = request.files.get("frame")
        session_id = request.form.get("session_id", "")
        if image is None:
            return jsonify(error="A camera frame is required."), 400
        if not session_id or len(session_id) > 80:
            return jsonify(error="A valid practice session ID is required."), 400

        target = request.form.get("target_mudra", "").strip() or None
        try:
            sa_frequency = _optional_float(request.form.get("sa_frequency"), "Sa frequency")
            pitch_frequency = _optional_float(
                request.form.get("pitch_frequency"), "Pitch frequency"
            )
            timestamp = _optional_float(request.form.get("timestamp"), "Frame timestamp")
        except ValueError as error:
            return jsonify(error=str(error)), 400
        if timestamp is None:
            timestamp = 0.0
        if sa_frequency is not None and (
            not np.isfinite(sa_frequency) or sa_frequency <= 0
        ):
            return jsonify(error="Sa frequency must be positive."), 400
        if pitch_frequency is not None and (
            not np.isfinite(pitch_frequency) or pitch_frequency <= 0
        ):
            pitch_frequency = None
        if not np.isfinite(timestamp):
            return jsonify(error="Frame timestamp must be finite."), 400

        raw_image = np.frombuffer(image.read(), dtype=np.uint8)
        frame = cv2.imdecode(raw_image, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify(error="The camera frame is not a valid image."), 400

        service = get_analyzer()
        if getattr(service, "hasta_available", True):
            target = _resolve_target(target, service.mudra_classes)
        else:
            target = None
        result = service.analyze_live_frame(
            frame,
            target,
            state_store.get(f"{current_user.id}:{session_id}"),
            timestamp,
            sa_frequency,
            pitch_frequency,
        )
        return jsonify(result)

    @app.post("/api/modules/<module>/frame")
    @login_required
    def analyze_module_frame(module):
        if module not in {"hasta", "navarasa", "posture"}:
            abort(404)
        image = request.files.get("frame")
        if image is None:
            return jsonify(error="A camera frame is required."), 400
        raw_image = np.frombuffer(image.read(), dtype=np.uint8)
        frame = cv2.imdecode(raw_image, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify(error="The camera frame is not a valid image."), 400
        service = get_analyzer()
        target = None
        if module == "hasta":
            if not getattr(service, "hasta_available", True):
                return jsonify(
                    error=getattr(
                        service, "hasta_error", "Hasta Mudra model is unavailable."
                    ),
                    module="hasta",
                    available=False,
                ), 503
            target = _resolve_target(
                request.form.get("target_mudra", "").strip() or None,
                service.mudra_classes,
            )
        result = service.analyze_module_frame(frame, module, target)
        return jsonify(result)

    @app.post("/api/practice/log")
    @login_required
    def log_practice():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="A JSON practice duration is required."), 400
        seconds = payload.get("seconds")
        aramandi_seconds = payload.get("aramandi_seconds", 0)
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int)
            or seconds < 1
            or seconds > 60
            or isinstance(aramandi_seconds, bool)
            or not isinstance(aramandi_seconds, int)
            or aramandi_seconds < 0
            or aramandi_seconds > seconds
        ):
            return jsonify(error="Practice time must be 1–60 seconds per log."), 400
        record_practice_seconds(get_db(), current_user.id, seconds, aramandi_seconds)
        return jsonify(ok=True)

    @app.post("/api/reset")
    @login_required
    def reset_session():
        payload = request.get_json(silent=True) or {}
        session_id = payload.get("session_id", "")
        if not isinstance(session_id, str) or not session_id or len(session_id) > 80:
            return jsonify(error="A practice session ID is required."), 400
        state_store.reset(f"{current_user.id}:{session_id}")
        return jsonify(ok=True)

    @app.post("/api/video")
    @login_required
    def analyze_video():
        video = request.files.get("video")
        if video is None or not video.filename:
            return jsonify(error="Choose a video file to analyze."), 400
        suffix = Path(video.filename).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            return jsonify(
                error="Unsupported video type. Use MP4, MOV, AVI, MKV, or WebM."
            ), 400
        target = request.form.get("target_mudra", "").strip() or None
        service = get_analyzer()
        if getattr(service, "hasta_available", True):
            target = _resolve_target(target, service.mudra_classes)
        else:
            target = None

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="arunodaya_practice_", suffix=suffix, delete=False
            ) as temporary:
                temp_path = temporary.name
                video.save(temporary)
            summary = service.analyze_video(temp_path, target)
            duration = summary.get("duration_seconds", 0)
            if isinstance(duration, int) and 0 < duration <= 7200:
                record_practice_seconds(get_db(), current_user.id, duration, 0)
            return jsonify(summary)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    return app


def _render_admin_notes(form, form_error=None):
    notes = get_db().execute(
        """
        SELECT notes.id, notes.title, notes.description, notes.dance_form,
               forms.name AS dance_form_name, notes.category,
               notes.original_filename, notes.file_size, notes.is_published,
               notes.created_at
        FROM study_notes AS notes
        JOIN dance_forms AS forms ON forms.slug = notes.dance_form
        ORDER BY notes.created_at DESC, notes.id DESC
        """
    ).fetchall()
    forms = get_dance_forms(get_db())
    return render_template(
        "admin_notes.html",
        form=form,
        forms=forms,
        notes=notes,
        form_error=form_error,
    )


def _resolve_target(target, classes):
    if target is None:
        return None
    resolved = next((name for name in classes if name.casefold() == target.casefold()), None)
    if resolved is None:
        raise ValueError(f"Unknown target mudra: {target}")
    return resolved


def _optional_float(value, label):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a number.") from error


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)
