import base64
import io
import os
import re
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch
from urllib.parse import urlparse

import cv2
import numpy as np
from werkzeug.security import generate_password_hash

from services.account_store import connect_database
from services.hasta_curriculum import ASAMYUKTA_HASTAS, SAMYUKTA_HASTAS
from services.practice_analyzer import PracticeAnalyzer
from web_app import create_app


class FakeAnalyzer:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.classes = ["Pathaka", "Tripataka"]
        self.live_target = None

    @property
    def mudra_classes(self):
        return self.classes

    def analyze_live_frame(
        self,
        frame,
        target,
        state,
        timestamp,
        sa_frequency=None,
        pitch_frequency=None,
    ):
        state.last_timestamp = timestamp
        self.live_target = target
        return {
            "mudra": "Pathaka",
            "target_mudra": target,
            "frame_width": int(frame.shape[1]),
            "timestamp": timestamp,
            "pitch_frequency": pitch_frequency,
            "sa_frequency": sa_frequency,
        }

    def analyze_video(self, path, target):
        self.video_target = target
        self.video_path = path
        with open(path, "rb") as video:
            self.uploaded_video = video.read()
        return {"sampled_frames": 1, "mudra_target": target}

    def analyze_module_frame(self, frame, module, target=None):
        self.module_frame = (frame, module, target)
        return {"module": module, "image": "test-image"}


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.analyzers = []
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(self.temp_dir.name, "test.sqlite3")
        self.notes_directory = os.path.join(self.temp_dir.name, "study-notes")
        self.notes_directory_setting = patch.dict(
            os.environ, {"STUDY_NOTES_FOLDER": self.notes_directory}
        )
        self.notes_directory_setting.start()
        self.addCleanup(self.notes_directory_setting.stop)

        def analyzer_factory(model_dir):
            analyzer = FakeAnalyzer(model_dir)
            self.analyzers.append(analyzer)
            return analyzer

        self.app = create_app(
            analyzer_factory,
            database_path=self.database_path,
            secret_key="test-session-secret",
        )
        self.app.config["TESTING"] = True
        self.app.config["WTF_CSRF_ENABLED"] = False
        self.client = self.app.test_client()
        connection = connect_database(self.database_path)
        connection.execute(
            """
            INSERT INTO users(email, password_hash, display_name, dance_form, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "student@example.com",
                generate_password_hash("secure-test-password", method="scrypt"),
                "Test Student",
                "bharatanatyam",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.commit()
        connection.close()
        self.assertEqual(
            self.client.post(
                "/login",
                data={"email": "student@example.com", "password": "secure-test-password"},
            ).status_code,
            302,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _login_as_admin(self):
        connection = connect_database(self.database_path)
        connection.execute(
            """
            INSERT INTO users(email, password_hash, display_name, dance_form, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "admin@example.com",
                generate_password_hash("secure-admin-password", method="scrypt"),
                "Study Admin",
                "bharatanatyam",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.commit()
        connection.close()
        self.app.config["ADMIN_EMAIL"] = "admin@example.com"
        self.client.post("/logout")
        login = self.client.post(
            "/login",
            data={"email": "admin@example.com", "password": "secure-admin-password"},
        )
        self.assertEqual(login.status_code, 302)
        self.client.get("/dashboard")
        connection = connect_database(self.database_path)
        role = connection.execute(
            "SELECT role FROM users WHERE email = ?", ("admin@example.com",)
        ).fetchone()["role"]
        connection.close()
        self.assertEqual(role, "admin")

    def test_studio_page_and_mudra_classes_are_served(self):
        page = self.client.get("/")
        classes = self.client.get("/api/classes")

        self.assertEqual(page.status_code, 302)
        self.assertEqual(page.location, "/dashboard")
        self.assertEqual(classes.get_json()["classes"], ["Pathaka", "Tripataka"])

    def test_mudra_classes_are_grouped_in_asamyuta_then_samyuta_order(self):
        self.client.get("/api/classes")
        self.analyzers[0].classes = [
            item[2] for item in reversed(ASAMYUKTA_HASTAS + SAMYUKTA_HASTAS)
        ]

        response = self.client.get("/api/classes")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [group["name"] for group in response.get_json()["groups"]],
            ["Asamyukta Hasta", "Samyukta Hasta"],
        )
        groups = response.get_json()["groups"]
        self.assertEqual(len(groups[0]["classes"]), 28)
        self.assertEqual(len(groups[1]["classes"]), 24)
        self.assertEqual(
            groups[0]["classes"],
            [item[2] for item in ASAMYUKTA_HASTAS],
        )
        self.assertEqual(
            groups[1]["classes"],
            [item[2] for item in SAMYUKTA_HASTAS],
        )

    def test_hasta_curriculum_page_has_both_ordered_lists(self):
        page = self.client.get("/hasta?lang=kn")
        html = page.get_data(as_text=True)

        self.assertEqual(page.status_code, 200)
        self.assertEqual(html.count('class="hasta-card"'), 52)
        self.assertIn("Asamyukta Hasta · 28", html)
        self.assertIn("Samyukta Hasta · 24", html)
        self.assertIn("ಕನ್ನಡ", html)
        self.assertIn(b"/hasta", self.client.get("/dashboard").data)

    def test_hasta_curriculum_rejects_unknown_interface_language(self):
        response = self.client.get("/hasta?lang=fr")

        self.assertEqual(response.status_code, 400)

    def test_dashboard_contains_only_the_three_separate_modules(self):
        page = self.client.get("/dashboard")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Hasta Mudra Recognition", page.data)
        self.assertIn(b"Navarasa", page.data)
        self.assertIn(b"Body Posture Detection", page.data)
        self.assertEqual(page.data.count(b"Open Module"), 3)
        self.assertNotIn(b"Live feedback", page.data)

    def test_module_pages_are_independent_and_authenticated(self):
        pages = (
            ("/modules/hasta", b"Hasta Mudra Recognition", b"Navarasa", b"BODY ALIGNMENT"),
            ("/modules/navarasa", b"Facial Expression Analysis", b"Hasta Mudra", b"Aramandi stance"),
            ("/modules/posture", b"Body Posture Detection", b"Navarasa", b"Hasta Mudra"),
        )
        for path, expected, unrelated_one, unrelated_two in pages:
            with self.subTest(path=path):
                page = self.client.get(path)
                self.assertEqual(page.status_code, 200)
                self.assertIn(expected, page.data)
                self.assertNotIn(unrelated_one, page.data)
                self.assertNotIn(unrelated_two, page.data)

        anonymous = self.app.test_client()
        for path, *_ in pages:
            with self.subTest(anonymous_path=path):
                response = anonymous.get(path)
                self.assertEqual(response.status_code, 302)
                self.assertIn("/login", response.location)

    def test_root_sends_anonymous_visitors_to_login(self):
        response = self.app.test_client().get("/")

        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)

    def test_login_page_has_branding_show_password_and_registration_links(self):
        self.client.post("/logout")

        page = self.client.get("/login")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"arunodaya-logo.jpg", page.data)
        self.assertIn(b'id="login-password"', page.data)
        self.assertIn(b'class="password-toggle"', page.data)
        self.assertIn(b"/signup", page.data)
        self.assertIn(b"/forgot-password", page.data)

    def test_login_validates_email_and_success_always_goes_to_dashboard(self):
        self.client.post("/logout")
        invalid = self.client.post(
            "/login",
            data={"email": "not-an-email", "password": "secure-test-password"},
        )
        self.assertEqual(invalid.status_code, 200)
        self.assertIn(b"Enter a valid email address.", invalid.data)

        valid = self.client.post(
            "/login?next=/modules/hasta",
            data={
                "email": "  STUDENT@example.com ",
                "password": "secure-test-password",
            },
        )
        self.assertEqual(valid.status_code, 302)
        self.assertEqual(valid.location, "/dashboard")

    def test_module_frame_api_dispatches_only_the_requested_module(self):
        encoded, frame = cv2.imencode(".jpg", np.zeros((12, 20, 3), dtype=np.uint8))
        self.assertTrue(encoded)

        response = self.client.post(
            "/api/modules/navarasa/frame",
            data={"frame": (io.BytesIO(frame.tobytes()), "frame.jpg")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["module"], "navarasa")
        self.assertEqual(self.analyzers[0].module_frame[1], "navarasa")

    def test_landmark_overlay_is_transparent_outside_drawn_pixels(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        annotated = frame.copy()
        annotated[1, 2] = (0, 255, 0)

        encoded_overlay = PracticeAnalyzer._encode_landmark_overlay(frame, annotated)
        overlay = cv2.imdecode(
            np.frombuffer(base64.b64decode(encoded_overlay), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )

        self.assertEqual(overlay.shape, (3, 4, 4))
        self.assertEqual(int(overlay[0, 0, 3]), 0)
        self.assertEqual(int(overlay[1, 2, 3]), 255)
        self.assertEqual(tuple(overlay[1, 2, :3]), (0, 255, 0))

    def test_module_frame_api_rejects_unknown_modules(self):
        encoded, frame = cv2.imencode(".jpg", np.zeros((12, 20, 3), dtype=np.uint8))
        self.assertTrue(encoded)

        response = self.client.post(
            "/api/modules/combined/frame",
            data={"frame": (io.BytesIO(frame.tobytes()), "frame.jpg")},
        )

        self.assertEqual(response.status_code, 404)

    def test_practice_route_redirects_to_the_module_dashboard(self):
        response = self.client.get("/practice")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, "/dashboard")

    def test_live_frame_normalizes_target_case(self):
        frame = np.zeros((12, 20, 3), dtype=np.uint8)
        encoded, image = cv2.imencode(".jpg", frame)
        self.assertTrue(encoded)

        response = self.client.post(
            "/api/frame",
            data={
                "frame": (io.BytesIO(image.tobytes()), "frame.jpg"),
                "session_id": "test-session",
                "target_mudra": "pathaka",
                "timestamp": "1.25",
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["frame_width"], 20)
        self.assertEqual(self.analyzers[0].live_target, "Pathaka")

    def test_live_frame_rejects_invalid_numbers_and_mudras(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        encoded, image = cv2.imencode(".jpg", frame)
        self.assertTrue(encoded)

        invalid_number = self.client.post(
            "/api/frame",
            data={
                "frame": (io.BytesIO(image.tobytes()), "frame.jpg"),
                "session_id": "test-session",
                "sa_frequency": "not-a-number",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(invalid_number.status_code, 400)

        encoded, image = cv2.imencode(".jpg", frame)
        invalid_target = self.client.post(
            "/api/frame",
            data={
                "frame": (io.BytesIO(image.tobytes()), "frame.jpg"),
                "session_id": "test-session",
                "target_mudra": "NotAMudra",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(invalid_target.status_code, 400)

    def test_video_upload_is_analyzed_and_temporary_file_removed(self):
        response = self.client.post(
            "/api/video",
            data={
                "video": (io.BytesIO(b"test-video-content"), "practice.mp4"),
                "target_mudra": "pathaka",
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["mudra_target"], "Pathaka")
        self.assertEqual(self.analyzers[0].uploaded_video, b"test-video-content")
        self.assertFalse(os.path.exists(self.analyzers[0].video_path))

    def test_video_upload_rejects_unknown_file_types(self):
        response = self.client.post(
            "/api/video",
            data={"video": (io.BytesIO(b"not a video"), "notes.txt")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.analyzers, [])

    def test_reset_clears_session_state(self):
        response = self.client.post("/api/reset", json={"session_id": "test-session"})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])

    def test_practice_time_is_stored_without_adding_extra_dashboard_modules(self):
        connection = connect_database(self.database_path)
        today = date.today()
        for offset in (0, 1, 2):
            connection.execute(
                """
                INSERT INTO daily_practice(
                    user_id, practice_date, seconds, aramandi_seconds, updated_at
                ) VALUES (1, ?, ?, ?, ?)
                """,
                (
                    (today - timedelta(days=offset)).isoformat(),
                    3600 if offset == 0 else 60,
                    120,
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        connection.commit()
        connection.close()

        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.count(b"Open Module"), 3)

        logged = self.client.post(
            "/api/practice/log",
            json={"seconds": 60, "aramandi_seconds": 10},
        )
        self.assertEqual(logged.status_code, 200)
        connection = connect_database(self.database_path)
        saved = connection.execute(
            "SELECT seconds FROM daily_practice WHERE user_id = 1 AND practice_date = ?",
            (date.today().isoformat(),),
        ).fetchone()
        connection.close()
        self.assertEqual(saved["seconds"], 3660)

    def test_signup_creates_a_student_with_a_hashed_password(self):
        self.client.post("/logout")
        response = self.client.post(
            "/signup",
            data={
                "display_name": "New Student",
                "email": "NEW@example.com",
                "dance_form": "odissi",
                "experience_level": "beginner",
                "password": "a-long-secure-password",
                "confirm_password": "a-long-secure-password",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, "/dashboard")
        connection = connect_database(self.database_path)
        row = connection.execute(
            "SELECT email, password_hash, role FROM users WHERE email = ?",
            ("new@example.com",),
        ).fetchone()
        connection.close()
        self.assertIsNotNone(row)
        self.assertNotEqual(row["password_hash"], "a-long-secure-password")
        self.assertEqual(row["role"], "student")

    def test_signup_cannot_claim_the_configured_admin_email(self):
        self.client.post("/logout")
        self.app.config["ADMIN_EMAIL"] = "reserved.admin@example.com"

        response = self.client.post(
            "/signup",
            data={
                "display_name": "Claimed Admin",
                "email": "reserved.admin@example.com",
                "dance_form": "bharatanatyam",
                "experience_level": "beginner",
                "password": "a-long-secure-password",
                "confirm_password": "a-long-secure-password",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"reserved for the configured administrator", response.data)
        connection = connect_database(self.database_path)
        row = connection.execute(
            "SELECT id FROM users WHERE email = ?",
            ("reserved.admin@example.com",),
        ).fetchone()
        connection.close()
        self.assertIsNone(row)

    def test_password_reset_link_is_one_time_and_changes_password(self):
        self.client.post("/logout")
        with patch("web_app._send_reset_email") as send_email:
            response = self.client.post(
                "/forgot-password",
                data={"email": "student@example.com"},
            )

        self.assertEqual(response.status_code, 302)
        reset_url = send_email.call_args.args[1]
        token = urlparse(reset_url).path.rsplit("/", 1)[-1]
        reset_path = f"/reset-password/{token}"
        response = self.client.post(
            reset_path,
            data={
                "password": "another-secure-password",
                "confirm_password": "another-secure-password",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, "/login")

        used_link = self.client.get(reset_path)
        self.assertEqual(used_link.status_code, 302)
        self.assertIn("/forgot-password", used_link.location)
        login = self.client.post(
            "/login",
            data={
                "email": "student@example.com",
                "password": "another-secure-password",
            },
        )
        self.assertEqual(login.status_code, 302)

    def test_password_reset_response_does_not_disclose_unknown_accounts(self):
        self.client.post("/logout")
        with patch("web_app._send_reset_email") as send_email:
            response = self.client.post(
                "/forgot-password",
                data={"email": "missing@example.com"},
            )

        self.assertEqual(response.status_code, 302)
        send_email.assert_not_called()
        page = self.client.get(response.location)
        self.assertIn(b"If an account matches that email", page.data)

    def test_expired_password_reset_token_is_rejected(self):
        self.client.post("/logout")
        with patch("web_app._send_reset_email") as send_email:
            self.client.post(
                "/forgot-password",
                data={"email": "student@example.com"},
            )
        token = urlparse(send_email.call_args.args[1]).path.rsplit("/", 1)[-1]
        connection = connect_database(self.database_path)
        connection.execute("UPDATE password_reset_tokens SET expires_at = 0")
        connection.commit()
        connection.close()

        response = self.client.get(f"/reset-password/{token}")

        self.assertEqual(response.status_code, 302)
        self.assertIn("/forgot-password", response.location)

    def test_logout_clears_the_authenticated_session(self):
        response = self.client.post("/logout")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, "/")
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

    def test_login_rejects_an_external_next_url(self):
        self.client.post("/logout")

        response = self.client.post(
            "/login?next=//example.com",
            data={
                "email": "student@example.com",
                "password": "secure-test-password",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, "/dashboard")

    def test_student_can_browse_notes_but_cannot_open_admin_page_or_drafts(self):
        admin_client = self.app.test_client()

        self.assertEqual(self.client.get("/notes").status_code, 200)
        empty_library = self.client.get("/notes")
        self.assertIn(b"Your study shelf is ready", empty_library.data)
        self.assertIn(b"All dance forms", empty_library.data)
        self.assertEqual(admin_client.get("/admin/notes").status_code, 302)
        self.assertEqual(self.client.get("/admin/notes").status_code, 403)

        connection = connect_database(self.database_path)
        cursor = connection.execute(
            """
            INSERT INTO study_notes(
                title, dance_form, category, original_filename, stored_filename,
                file_size, uploaded_by, is_published, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Unpublished theory notes",
                "bharatanatyam",
                "theory",
                "notes.pdf",
                "a" * 32 + ".pdf",
                32,
                1,
                0,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        note_id = cursor.lastrowid
        connection.commit()
        connection.close()

        self.assertEqual(self.client.get(f"/notes/{note_id}/download").status_code, 404)

    def test_student_can_filter_published_notes_by_dance_form(self):
        connection = connect_database(self.database_path)
        for title, dance_form in (
            ("Bharatanatyam exam notes", "bharatanatyam"),
            ("Kathak exam notes", "kathak"),
        ):
            connection.execute(
                """
                INSERT INTO study_notes(
                    title, dance_form, category, original_filename, stored_filename,
                    file_size, uploaded_by, is_published, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    dance_form,
                    "exam",
                    "notes.pdf",
                    f"{'a' * 32 if dance_form == 'bharatanatyam' else 'b' * 32}.pdf",
                    32,
                    1,
                    1,
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        connection.commit()
        connection.close()

        all_notes = self.client.get("/notes")
        bharatanatyam_notes = self.client.get("/notes?dance_form=bharatanatyam")
        kathak_notes = self.client.get("/notes?dance_form=kathak")
        invalid_filter = self.client.get("/notes?dance_form=not-a-dance-form")

        self.assertIn(b"Bharatanatyam exam notes", all_notes.data)
        self.assertIn(b"Kathak exam notes", all_notes.data)
        self.assertIn(b"Bharatanatyam exam notes", bharatanatyam_notes.data)
        self.assertNotIn(b"Kathak exam notes", bharatanatyam_notes.data)
        self.assertIn(b"Kathak exam notes", kathak_notes.data)
        self.assertNotIn(b"Bharatanatyam exam notes", kathak_notes.data)
        self.assertEqual(invalid_filter.status_code, 404)

    def test_configured_admin_can_upload_publish_download_and_delete_notes(self):
        self._login_as_admin()
        pdf_bytes = b"%PDF-1.4\nArunodaya exam notes\n%%EOF"

        uploaded = self.client.post(
            "/admin/notes",
            data={
                "title": "Hasta mudras for the exam",
                "description": "A revision guide for practical preparation.",
                "dance_form": "bharatanatyam",
                "category": "exam",
                "published": "y",
                "pdf": (io.BytesIO(pdf_bytes), "exam notes.pdf", "application/pdf"),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(uploaded.status_code, 302)
        connection = connect_database(self.database_path)
        note = connection.execute(
            "SELECT * FROM study_notes WHERE title = ?", ("Hasta mudras for the exam",)
        ).fetchone()
        connection.close()
        self.assertIsNotNone(note)
        self.assertEqual(note["is_published"], 1)
        self.assertNotIn(os.path.join("static", "uploads"), note["stored_filename"])
        stored_path = os.path.join(
            self.app.config["STUDY_NOTES_FOLDER"], note["stored_filename"]
        )
        self.assertTrue(os.path.isfile(stored_path))

        student_page = self.client.get("/notes")
        self.assertIn(b"Hasta mudras for the exam", student_page.data)
        download = self.client.get(f"/notes/{note['id']}/download")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.data, pdf_bytes)
        self.assertIn("attachment", download.headers["Content-Disposition"].lower())
        self.assertEqual(download.headers["X-Content-Type-Options"], "nosniff")
        download.close()

        deleted = self.client.post(f"/admin/notes/{note['id']}/delete")
        self.assertEqual(deleted.status_code, 302)
        self.assertFalse(os.path.exists(stored_path))
        self.assertEqual(self.client.get("/notes").status_code, 200)
        self.assertNotIn(b"Hasta mudras for the exam", self.client.get("/notes").data)

    def test_admin_upload_rejects_non_pdf_and_invalid_pdf_content(self):
        self._login_as_admin()
        base_form = {
            "title": "Revision notes",
            "dance_form": "bharatanatyam",
            "category": "theory",
        }
        wrong_extension = self.client.post(
            "/admin/notes",
            data={
                **base_form,
                "pdf": (io.BytesIO(b"%PDF-1.4"), "notes.txt", "application/pdf"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(wrong_extension.status_code, 200)
        self.assertIn(b"Only PDF files are supported", wrong_extension.data)

        invalid_content = self.client.post(
            "/admin/notes",
            data={
                **base_form,
                "pdf": (io.BytesIO(b"not a PDF file"), "notes.pdf", "application/pdf"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(invalid_content.status_code, 200)
        self.assertIn(b"does not appear to be a valid PDF", invalid_content.data)

        connection = connect_database(self.database_path)
        count = connection.execute("SELECT COUNT(*) FROM study_notes").fetchone()[0]
        connection.close()
        self.assertEqual(count, 0)

    def test_admin_can_unpublish_a_note_and_student_access_is_removed(self):
        self._login_as_admin()
        uploaded = self.client.post(
            "/admin/notes",
            data={
                "title": "Published theory notes",
                "dance_form": "bharatanatyam",
                "category": "theory",
                "published": "y",
                "pdf": (io.BytesIO(b"%PDF-1.4\nnotes\n%%EOF"), "theory.pdf"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(uploaded.status_code, 302)
        connection = connect_database(self.database_path)
        note_id = connection.execute(
            "SELECT id FROM study_notes WHERE title = ?", ("Published theory notes",)
        ).fetchone()["id"]
        connection.close()

        hidden = self.client.post(f"/admin/notes/{note_id}/publish")
        self.assertEqual(hidden.status_code, 302)
        student = self.app.test_client()
        student_login = student.post(
            "/login",
            data={
                "email": "student@example.com",
                "password": "secure-test-password",
            },
        )
        self.assertEqual(student_login.status_code, 302)
        student_notes = student.get("/notes")
        self.assertNotIn(b"Published theory notes", student_notes.data)
        student_notes.close()
        self.assertEqual(
            student.get(f"/notes/{note_id}/download").status_code,
            404,
        )
        self.assertIn(b"Published theory notes", self.client.get("/admin/notes").data)

    def test_profile_can_change_dance_form_and_weekly_goal(self):
        response = self.client.post(
            "/profile",
            data={
                "display_name": "Test Dancer",
                "dance_form": "kathak",
                "experience_level": "intermediate",
                "weekly_goal_minutes": "180",
            },
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Test Dancer", response.data)
        self.assertIn(b"Kathak", response.data)
        connection = connect_database(self.database_path)
        row = connection.execute(
            "SELECT dance_form, weekly_goal_minutes FROM users WHERE id = 1"
        ).fetchone()
        connection.close()
        self.assertEqual((row["dance_form"], row["weekly_goal_minutes"]), ("kathak", 180))

    def test_practice_api_requires_login(self):
        anonymous = self.app.test_client()

        response = anonymous.get("/api/classes")

        self.assertEqual(response.status_code, 401)
        self.assertIn("log in", response.get_json()["error"].lower())

    def test_api_mutations_require_a_csrf_token(self):
        self.app.config["WTF_CSRF_ENABLED"] = True
        rejected = self.client.post(
            "/api/practice/log",
            json={"seconds": 15, "aramandi_seconds": 0},
        )
        self.assertEqual(rejected.status_code, 400)

        page = self.client.get("/dashboard")
        token_match = re.search(
            r'<meta name="csrf-token" content="([^"]+)"', page.get_data(as_text=True)
        )
        self.assertIsNotNone(token_match)
        accepted = self.client.post(
            "/api/practice/log",
            json={"seconds": 15, "aramandi_seconds": 0},
            headers={"X-CSRFToken": token_match.group(1)},
        )
        self.assertEqual(accepted.status_code, 200)


if __name__ == "__main__":
    unittest.main()
