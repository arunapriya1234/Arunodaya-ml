import json
import sqlite3
from datetime import date, datetime, timedelta, timezone

from flask import current_app, g


DANCE_FORMS = (
    ("bharatanatyam", "Bharatanatyam"),
    ("kathak", "Kathak"),
    ("kuchipudi", "Kuchipudi"),
    ("odissi", "Odissi"),
    ("mohiniyattam", "Mohiniyattam"),
    ("manipuri", "Manipuri"),
    ("sattriya", "Sattriya"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect_database(path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA busy_timeout = 10000")
    return connection


def initialize_database(path: str) -> None:
    connection = connect_database(path)
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student'
                    CHECK(role IN ('student', 'teacher', 'admin')),
                display_name TEXT NOT NULL,
                dance_form TEXT NOT NULL DEFAULT 'bharatanatyam',
                experience_level TEXT NOT NULL DEFAULT 'beginner'
                    CHECK(experience_level IN ('beginner', 'intermediate', 'advanced')),
                weekly_goal_minutes INTEGER NOT NULL DEFAULT 150
                    CHECK(weekly_goal_minutes BETWEEN 15 AND 840),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dance_forms (
                slug TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                feedback_config TEXT NOT NULL DEFAULT '{}',
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS daily_practice (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                practice_date TEXT NOT NULL,
                seconds INTEGER NOT NULL DEFAULT 0 CHECK(seconds >= 0),
                aramandi_seconds INTEGER NOT NULL DEFAULT 0 CHECK(aramandi_seconds >= 0),
                mudra_frames INTEGER NOT NULL DEFAULT 0 CHECK(mudra_frames >= 0),
                expression_frames INTEGER NOT NULL DEFAULT 0 CHECK(expression_frames >= 0),
                posture_frames INTEGER NOT NULL DEFAULT 0 CHECK(posture_frames >= 0),
                updated_at TEXT NOT NULL,
                PRIMARY KEY(user_id, practice_date)
            );
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at INTEGER NOT NULL,
                used_at TEXT
            );
            CREATE INDEX IF NOT EXISTS reset_tokens_user_idx
                ON password_reset_tokens(user_id, expires_at);
            CREATE TABLE IF NOT EXISTS login_failures (
                email TEXT NOT NULL,
                ip_address TEXT NOT NULL,
                window_started INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(email, ip_address)
            );
            CREATE TABLE IF NOT EXISTS teacher_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                teacher_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                student_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                dance_form TEXT NOT NULL,
                due_date TEXT,
                status TEXT NOT NULL DEFAULT 'assigned'
                    CHECK(status IN ('assigned', 'completed', 'reviewed')),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS teacher_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL REFERENCES teacher_tasks(id) ON DELETE CASCADE,
                teacher_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                feedback TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS study_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                dance_form TEXT NOT NULL,
                category TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL UNIQUE,
                file_size INTEGER NOT NULL CHECK(file_size > 0),
                uploaded_by INTEGER NOT NULL REFERENCES users(id),
                is_published INTEGER NOT NULL DEFAULT 0 CHECK(is_published IN (0, 1)),
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS study_notes_published_idx
                ON study_notes(is_published, created_at DESC);
            """
        )
        connection.executemany(
            "INSERT OR IGNORE INTO dance_forms(slug, name) VALUES (?, ?)",
            DANCE_FORMS,
        )
        connection.commit()
    finally:
        connection.close()


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = connect_database(current_app.config["DATABASE"])
    return g.db


def close_db(_error=None) -> None:
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()


def get_dance_forms(connection: sqlite3.Connection) -> list[dict]:
    return [
        dict(row)
        for row in connection.execute(
            "SELECT slug, name FROM dance_forms WHERE active = 1 ORDER BY name"
        )
    ]


def record_practice_seconds(
    connection: sqlite3.Connection,
    user_id: int,
    seconds: int,
    aramandi_seconds: int,
) -> None:
    today = date.today().isoformat()
    connection.execute(
        """
        INSERT INTO daily_practice(
            user_id, practice_date, seconds, aramandi_seconds, updated_at
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(user_id, practice_date) DO UPDATE SET
            seconds = seconds + excluded.seconds,
            aramandi_seconds = aramandi_seconds + excluded.aramandi_seconds,
            updated_at = excluded.updated_at
        """,
        (user_id, today, seconds, aramandi_seconds, _utc_now()),
    )
    connection.commit()


def build_dashboard(connection: sqlite3.Connection, user) -> dict:
    today = date.today()
    today_key = today.isoformat()
    rows = connection.execute(
        """
        SELECT practice_date, seconds, aramandi_seconds
        FROM daily_practice
        WHERE user_id = ?
        ORDER BY practice_date DESC
        """,
        (user.id,),
    ).fetchall()
    logs = {row["practice_date"]: dict(row) for row in rows}
    practiced_dates = {key for key, row in logs.items() if row["seconds"] >= 60}
    streak = 0
    streak_day = today
    if today_key not in practiced_dates:
        streak_day -= timedelta(days=1)
    while streak_day.isoformat() in practiced_dates:
        streak += 1
        streak_day -= timedelta(days=1)

    week_start = today - timedelta(days=today.weekday())
    week_dates = [(week_start + timedelta(days=offset)).isoformat() for offset in range(7)]
    week_seconds = sum(logs.get(day, {}).get("seconds", 0) for day in week_dates)
    week = [
        {
            "label": (week_start + timedelta(days=offset)).strftime("%a"),
            "date": week_dates[offset],
            "seconds": logs.get(week_dates[offset], {}).get("seconds", 0),
            "is_today": week_dates[offset] == today_key,
        }
        for offset in range(7)
    ]
    total_seconds = connection.execute(
        "SELECT COALESCE(SUM(seconds), 0) FROM daily_practice WHERE user_id = ?",
        (user.id,),
    ).fetchone()[0]
    best_streak = _best_streak(practiced_dates)

    badges = []
    if total_seconds >= 3600:
        badges.append({"name": "First hour", "detail": "Practised for one hour", "icon": "✦"})
    if streak >= 3:
        badges.append({"name": "Three-day rhythm", "detail": "Three practice days in a row", "icon": "◈"})
    if streak >= 7:
        badges.append({"name": "Week of grace", "detail": "Seven practice days in a row", "icon": "❋"})
    if len(practiced_dates) >= 10:
        badges.append({"name": "Steady student", "detail": "Practised on ten different days", "icon": "✺"})
    if week_seconds >= user.weekly_goal_minutes * 60:
        badges.append({"name": "Weekly goal", "detail": "Reached this week's practice goal", "icon": "☆"})

    calendar_start = today - timedelta(days=34)
    calendar = [
        {
            "date": (calendar_start + timedelta(days=offset)).isoformat(),
            "seconds": logs.get(
                (calendar_start + timedelta(days=offset)).isoformat(), {}
            ).get("seconds", 0),
        }
        for offset in range(35)
    ]
    recent = connection.execute(
        """
        SELECT practice_date, seconds, aramandi_seconds
        FROM daily_practice
        WHERE user_id = ? AND seconds > 0
        ORDER BY practice_date DESC LIMIT 7
        """,
        (user.id,),
    ).fetchall()
    dance_form = connection.execute(
        "SELECT name FROM dance_forms WHERE slug = ?", (user.dance_form,)
    ).fetchone()

    return {
        "student": {
            "name": user.display_name,
            "email": user.email,
            "dance_form": dance_form["name"] if dance_form else "Classical dance",
            "experience_level": user.experience_level,
        },
        "today_seconds": logs.get(today_key, {}).get("seconds", 0),
        "total_seconds": total_seconds,
        "total_days": len(practiced_dates),
        "current_streak": streak,
        "best_streak": best_streak,
        "weekly_seconds": week_seconds,
        "weekly_goal_minutes": user.weekly_goal_minutes,
        "weekly_percent": min(
            100, round(100 * week_seconds / (user.weekly_goal_minutes * 60))
        ),
        "week": week,
        "calendar": calendar,
        "recent": [dict(row) for row in recent],
        "badges": badges,
        "plan": build_daily_plan(user.dance_form, today),
        "challenge": build_daily_challenge(today),
    }


def _best_streak(practiced_dates: set[str]) -> int:
    best = current = 0
    previous = None
    for value in sorted(practiced_dates):
        day = date.fromisoformat(value)
        if previous is not None and day == previous + timedelta(days=1):
            current += 1
        else:
            current = 1
        best = max(best, current)
        previous = day
    return best


def build_daily_plan(dance_form: str, today: date) -> list[dict]:
    focus_by_form = {
        "bharatanatyam": [
            ("Warm-up", "5 min", "Begin with gentle shoulder, wrist and ankle mobility."),
            ("Hasta practice", "10 min", "Practise five mudras slowly, holding each with clarity."),
            ("Abhinaya", "5 min", "Explore one Navarasa in the mirror with a relaxed face."),
            ("Aramandi", "5 min", "Practise steady alignment in short, comfortable intervals."),
        ],
        "kathak": [
            ("Warm-up", "5 min", "Prepare the ankles, knees and torso gently."),
            ("Footwork", "10 min", "Practise clear, even tatkar at a comfortable tempo."),
            ("Expression", "5 min", "Tell a short story with focused eyes and restrained gesture."),
            ("Balance", "5 min", "Practise controlled turns and a steady finishing pose."),
        ],
        "kuchipudi": [
            ("Warm-up", "5 min", "Prepare the ankles, wrists and spine with gentle movement."),
            ("Adavus", "10 min", "Practise a short sequence with clear rhythm and transitions."),
            ("Expression", "5 min", "Explore a lyric or phrase using face and gesture."),
            ("Balance", "5 min", "Practise grounded foot placement and stable posture."),
        ],
    }
    shared_plan = [
        ("Warm-up", "5 min", "Begin with gentle mobility and a comfortable stance."),
        ("Technique", "10 min", "Practise one foundational movement slowly and evenly."),
        ("Expression", "5 min", "Explore a short phrase through gaze and expression."),
        ("Reflection", "5 min", "Repeat your most challenging movement with care."),
    ]
    plan = focus_by_form.get(dance_form, shared_plan)
    offset = today.toordinal() % len(plan)
    return [
        {"focus": plan[(index + offset) % len(plan)][0],
         "duration": plan[(index + offset) % len(plan)][1],
         "task": plan[(index + offset) % len(plan)][2]}
        for index in range(len(plan))
    ]


def build_daily_challenge(today: date) -> dict:
    challenges = (
        ("Mindful minute", "Stay with one foundational pose for 60 calm seconds."),
        ("Clear gesture", "Repeat one hasta mudra slowly and notice the hand shape."),
        ("Steady rhythm", "Practise a short phrase at an even, comfortable tempo."),
        ("Expressive eyes", "Share one expression using your gaze and a relaxed face."),
        ("Grounded stance", "Hold a balanced dance stance for three short intervals."),
        ("Practice pause", "Complete a five-minute focused session without rushing."),
        ("Small reflection", "Repeat one movement and note one thing that improved."),
    )
    title, description = challenges[today.toordinal() % len(challenges)]
    return {"title": title, "description": description}


def serialize_profile(connection: sqlite3.Connection, user) -> dict:
    form = connection.execute(
        "SELECT name FROM dance_forms WHERE slug = ?", (user.dance_form,)
    ).fetchone()
    return {
        "display_name": user.display_name,
        "email": user.email,
        "dance_form": user.dance_form,
        "dance_form_name": form["name"] if form else "Classical dance",
        "experience_level": user.experience_level,
        "weekly_goal_minutes": user.weekly_goal_minutes,
    }


def serialize_tasks(connection: sqlite3.Connection, user_id: int) -> list[dict]:
    return [
        {
            "id": row["id"],
            "title": row["title"],
            "description": row["description"],
            "dance_form": row["dance_form"],
            "due_date": row["due_date"],
            "status": row["status"],
            "teacher_name": row["teacher_name"],
            "feedback": row["feedback"],
        }
        for row in connection.execute(
            """
            SELECT task.id, task.title, task.description, task.dance_form,
                   task.due_date, task.status, teacher.display_name AS teacher_name,
                   feedback.feedback
            FROM teacher_tasks AS task
            JOIN users AS teacher ON teacher.id = task.teacher_id
            LEFT JOIN teacher_feedback AS feedback ON feedback.id = (
                SELECT latest.id FROM teacher_feedback AS latest
                WHERE latest.task_id = task.id ORDER BY latest.created_at DESC LIMIT 1
            )
            WHERE task.student_id = ?
            ORDER BY task.created_at DESC
            """,
            (user_id,),
        ).fetchall()
    ]


def json_for_form(value: dict) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)
