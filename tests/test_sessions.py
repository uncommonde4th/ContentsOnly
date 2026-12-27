"""Small synthetic inventories, real SQLite locks and process termination."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from contentsonly import (Calibration, ConfigurationError, FileAction, OutputConflict,
                          Processor, ProcessorConfig, Profiles, ReadError, Session)
from contentsonly.gui.app import DocumentScannerApp, session_stats
from contentsonly.gui.manual_crop import ManualCropConfig, ManualCropManager


class Sessions(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve(strict=True)
        self.source = self.home / "Вход фото"
        self.source.mkdir()
        self.out = self.home / "result"
        self.db = self.home / "work.db"
        self.config = ProcessorConfig(model="heuristics")
        self.toml = self.home / "user.toml"
        self.toml.write_text('[defaults]\nmodel="heuristics"\njpeg_quality=79\n'
                             '[profiles.book]\njpeg_quality=82\n[profiles.book.calibration]\n'
                             'edge_threshold=70\navg_color=[222,222,222]\n', encoding="utf-8")

    def page(self, name="a.png", review=False):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[100:380, 160:480] = 220
        if review:
            frame[:, :210] = 200
        path = self.source / name
        path.write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        return path

    def create(self):
        return Session.create(self.db, self.source, self.out, self.config)

    def invoke(self, *args, code=0):
        env = dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home),
                   APPDATA=str(self.home), XDG_CONFIG_HOME=str(self.home),
                   CONTENTSONLY_CONFIG=str(self.toml), CONTENTSONLY_MODEL_DIR=str(self.home / "models"),
                   PYTHONPATH=str(SRC), PYTHONUTF8="1", PYTHONNOUSERSITE="1")
        proc = subprocess.run([sys.executable, "-B", *args], cwd=self.home,
                              capture_output=True, env=env, timeout=20)
        self.assertEqual(proc.returncode, code, proc.stderr)
        return json.loads(proc.stdout) if proc.stdout else None

    def test_prefetch_order_and_failure(self):
        self.page()
        (self.source / "b.png").write_bytes(b"broken")
        self.page("c.png")
        with self.create() as session:
            seen = []
            report = session.resume(prefetch=True, on_item=lambda item: seen.append(item.source.name))
            self.assertEqual(seen, ["a.png", "b.png", "c.png"])
            self.assertEqual([item.action for item in report.items],
                             [FileAction.SAVED, FileAction.FAILED, FileAction.SAVED])
            self.assertFalse((self.out / "b.png").exists())

    def test_prefetch_changed_after_decode(self):
        from threading import Event
        from contentsonly.io.files import decode

        self.page()
        second = self.page("b.png")
        ready = Event()

        def read(path, **kwargs):
            image = decode(path, **kwargs)
            if path == second:
                ready.set()
            return image

        def change(item):
            if item.source != second:
                self.assertTrue(ready.wait(5))
                second.write_bytes(b"changed")

        with self.create() as session, patch("contentsonly.sessions.decode", read):
            report = session.resume(prefetch=True, on_item=change)
            self.assertEqual(report.items[1].action, FileAction.FAILED)
            self.assertFalse((self.out / "b.png").exists())

    def test_prefetch_interruption_and_resume(self):
        self.page()
        self.page("b.png")
        with self.create() as session:
            with self.assertRaises(KeyboardInterrupt):
                session.resume(prefetch=True, on_item=Mock(side_effect=KeyboardInterrupt))
            self.assertTrue((self.out / "a.png").exists())
            self.assertFalse((self.out / "b.png").exists())
        with Session(self.db) as session:
            self.assertEqual(session.resume(prefetch=True).saved, 2)
            with patch.object(Processor, "process_file", side_effect=AssertionError), patch(
                "contentsonly.sessions.decode", side_effect=AssertionError
            ):
                self.assertEqual(session.resume(prefetch=True).saved, 2)

    def test_interruption_and_lock(self):
        self.page()
        self.page("b.png")
        with self.create() as session:
            with self.assertRaises(KeyboardInterrupt):
                session.resume(on_item=Mock(side_effect=KeyboardInterrupt))
            self.invoke("-m", "contentsonly", "resume", self.db, "--json", code=7)
        with Session(self.db) as session:
            calls = []
            original = Processor.process_file

            def track(processor, path):
                calls.append(path.name)
                return original(processor, path)

            with patch.object(Processor, "process_file", track):
                self.assertEqual(session.resume().saved, 2)
            self.assertEqual(calls, ["b.png"])

    def crash(self):
        self.page()
        self.invoke("-c", """
from contentsonly import Session, ProcessorConfig
import os
with Session.create("work.db", "Вход фото", "result", ProcessorConfig("heuristics")) as session:
    session._finish = lambda item: os._exit(23)
    session.resume()
""", code=23)

    def test_crash_after_link(self):
        self.crash()
        with Session(self.db) as session, patch.object(Processor, "process_file", side_effect=AssertionError):
            self.assertTrue(session.info()["files"][0]["publishing"])
            self.assertEqual(session.resume().saved, 1)
            self.assertFalse(session.info()["files"][0]["publishing"])

    def test_crash_with_unrelated_target(self):
        self.crash()
        target = self.out / "a.png"
        target.write_bytes(b"other")
        with Session(self.db) as session:
            self.assertEqual(session.resume().items[0].action, FileAction.CONFLICT)
            self.assertEqual(target.read_bytes(), b"other")

    def test_reconcile(self):
        a, b = self.page(), self.page("b.png")
        self.page("c.png")
        self.page("d.png")
        with self.create() as session:
            self.assertEqual(session.resume().saved, 4)
        a.write_bytes(b"changed")
        b.unlink()
        (self.out / "c.png").unlink()
        (self.out / "d.png").write_bytes(b"new")
        self.page("e.png")
        with Session(self.db) as session:
            report = session.resume()
            self.assertEqual([r.action.value for r in report.items],
                             ["failed", "failed", "conflict", "conflict", "saved"])
        self.assertEqual((self.out / "d.png").read_bytes(), b"new")
        self.assertFalse((self.out / "c.png").exists())

    def test_review_and_confirmation(self):
        path = self.page(review=True)
        with self.create() as session:
            proposal = session.resume().review[0]
            key = session.info()["files"][0]["id"]
        with patch.object(Processor, "process_file", side_effect=AssertionError), Session(self.db) as session:
            self.assertEqual(session.resume().review, (proposal,))
            with self.assertRaises(ConfigurationError):
                session.confirm(key, (0, 0, 641, 480))
            session.confirm(key, (1, 2, 600, 450))
            with self.assertRaises(OutputConflict):
                session.confirm(key)
        with Session(self.db) as session:
            row = session.info()["files"][0]
            self.assertEqual(row["decision"], "crop")
            self.assertEqual(row["proposal"]["review_reasons"], list(proposal.review_reasons))
            self.assertEqual(session.resume().review, ())
            self.assertEqual(cv2.imread(str(self.out / path.name)).shape[:2], (448, 599))

    @patch("contentsonly.gui.app.messagebox")
    def test_desktop_full_frame_and_changed_source(self, dialogs):
        path = self.page(review=True)
        with self.create() as session:
            queue = session_stats(session, None)["review"]
        gui = DocumentScannerApp.__new__(DocumentScannerApp)
        manager = gui.manual_crop_manager = ManualCropManager(ManualCropConfig())
        manager.load_review(queue)
        gui.manual_crop_output_var = Mock()
        gui._show_manual = Mock()
        self.assertIsNotNone(manager.get_next_image(), manager.read_errors)
        gui.manual_crop_output_var.get.return_value = str(self.home / "other")
        gui.save_manual_crop(full_frame=True)
        dialogs.showerror.assert_called_once_with("Session", "Use the session output directory")
        self.assertFalse(manager.saved_indices)
        self.assertFalse((self.out / path.name).exists())
        dialogs.reset_mock()
        gui.manual_crop_output_var.get.return_value = str(self.source / ".." / self.out.name)
        gui.save_manual_crop(full_frame=True)
        self.assertEqual(dialogs.mock_calls, [])
        self.assertEqual(manager.saved_indices, {0})
        self.assertEqual(path.read_bytes(), (self.out / path.name).read_bytes())
        with Session(self.db) as session:
            self.assertEqual(session.info()["files"][0]["decision"], "full_frame")
            path.write_bytes(b"other")
            with self.assertRaises(ReadError):
                session.confirm(queue[0]["file_id"])

    def test_profiles(self):
        profiles = Profiles(self.toml)
        self.assertEqual(profiles.resolve().jpeg_quality, 79)
        config = profiles.resolve("book")
        self.assertEqual(config.jpeg_quality, 82)
        self.assertEqual(config.calibration.edge_threshold, 70)
        profiles.save("copy", config)
        self.assertEqual(Profiles(self.toml).resolve("copy"), config)
        with patch.dict(os.environ, CONTENTSONLY_CONFIG=str(self.toml)):
            self.assertEqual(Processor().config, ProcessorConfig())
        with self.assertRaises(ConfigurationError):
            profiles.resolve("nonexistent")
        with self.assertRaises(ConfigurationError):
            profiles.resolve(safe=False)
        with self.assertRaises(ConfigurationError):
            Calibration(avg_color=(1, 2))
        self.assertFalse(self.db.exists())

    def test_cli_frozen_config(self):
        self.page()
        common = ("-m", "contentsonly")
        doc = self.invoke(*common, "batch", self.source.name, "-o", self.out.name, "--profile", "book",
                          "--jpeg-quality", "91", "--session", self.db, "--json")
        self.toml.write_text("invalid", encoding="utf-8")
        resumed = self.invoke(*common, "resume", self.db, "--json", "--report", "export.json")
        self.assertEqual(doc["items"], resumed["items"])
        self.assertEqual(doc["configuration"], resumed["configuration"])
        self.assertEqual(doc["configuration"]["source"], str(self.source.resolve()))
        self.assertEqual(doc["configuration"]["output"], str(self.out.resolve()))
        self.assertEqual(doc["configuration"]["model_dir"], str((self.home / "models").resolve()))
        self.assertEqual(resumed["configuration"]["jpeg_quality"], 91)
        self.assertEqual(resumed["configuration"]["calibration"]["edge_threshold"], 70)
        info = self.invoke(*common, "session", "info", self.db, "--json")
        self.assertEqual(info["id"], resumed["session_id"])
        self.invoke(*common, "resume", "export.json", "--json", code=3)
        self.invoke(*common, "resume", self.db, "--profile", "book", "--json", code=2)

    def test_cli_review_and_conflict_codes(self):
        path = self.page(review=True)
        args = ("-m", "contentsonly")
        create = (*args, "batch", self.source, "-o", self.out, "--session", self.db, "--json")
        self.invoke(*create, "--report", str(self.db) + "-journal", code=7)
        self.assertFalse(self.db.exists())
        doc = self.invoke(*create, code=6)
        self.assertEqual(doc["summary"]["needs_review"], 1)
        self.out.mkdir()
        target = self.out / path.name
        target.write_bytes(b"keep")
        resume = (*args, "resume", self.db, "--json")
        self.invoke(*resume, code=7)
        self.assertEqual(target.read_bytes(), b"keep")
        with Session(self.db) as session:
            self.assertEqual(session.info()["files"][0]["issue"]["action"], "conflict")
        target.unlink()
        self.assertEqual(self.invoke(*resume, code=6)["items"], doc["items"])

    def test_manual_crash_before_and_after_link(self):
        self.page(review=True)
        with self.create() as session:
            session.resume()
            key = session.info()["files"][0]["id"]
            with patch("contentsonly.io.safe_output.os.link", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    session.confirm(key)
        with Session(self.db) as session:
            self.assertEqual(len(session.resume().review), 1)
            with patch.object(session, "_finish", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    session.confirm(key)
        with Session(self.db) as session, patch.object(Processor, "process_file", side_effect=AssertionError):
            self.assertEqual(session.resume().saved, 1)
            self.assertEqual(session.info()["files"][0]["decision"], "full_frame")

    def test_model_paths_are_frozen(self):
        models = self.home / "first"
        with patch.dict(os.environ, CONTENTSONLY_MODEL_DIR=str(models)):
            with self.create():
                pass
        self.page()
        with patch.dict(os.environ, CONTENTSONLY_MODEL_DIR=str(self.home / "second")), Session(self.db) as session:
            self.assertEqual(session.config.model_dir, str(models.resolve()))
            self.assertEqual(session.config.pose_dir, str(models.resolve()))
            self.assertEqual(session.resume().saved, 1)
