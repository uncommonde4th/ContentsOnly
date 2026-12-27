"""Integration tests with real subprocess streams and synthetic document photographs."""
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Timer
import unittest
from unittest.mock import patch

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from contentsonly import FileAction, FileRecord, Status, WriteError
from contentsonly.detectors.registry import BUILTINS
from contentsonly.reports import decision_code, encode, item_data, save_report


class CLI(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())) / "CLI проверка"
        self.home.mkdir()
        self.source = self.home / "Папка снимков"
        self.source.mkdir()
        self.page = self.source / "А лист.png"
        self.output = self.home / "Новый файл.jpg"
        self.report = self.home / "Отчёт.json"
        image = np.zeros((480, 640, 3), np.uint8)
        image[100:380, 160:480] = 220
        self.page.write_bytes(cv2.imencode(".png", image)[1].tobytes())
        self.models = self.home / "models"
        self.models.mkdir()
        self.env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(self.home), str(SRC))),
                        CONTENTSONLY_MODEL_DIR=str(self.models), PYTHONUTF8="1")
        self.env.pop("DISPLAY", None)
        self.env.pop("WAYLAND_DISPLAY", None)
        self.command = [sys.executable, "-B", "-m", "contentsonly"]

    def invoke(self, *args, code=0):
        proc = subprocess.run([*self.command, *args], cwd=self.home, env=self.env, capture_output=True,
                              timeout=45, encoding="utf-8")
        self.assertEqual(proc.returncode, code, (args, proc.stdout, proc.stderr))
        self.assertNotIn("Traceback", proc.stderr)
        if "--json" in args:
            self.assertNotIn("\x1b", proc.stdout)
            return json.loads(proc.stdout, parse_constant=self.fail), proc.stderr
        return proc.stdout, proc.stderr

    def test_help_version_no_gui_or_ml(self):
        (self.home / "sitecustomize.py").write_text("""
import sys
def audit(event, args):
    if event == 'import' and args[0].split('.')[0] in ('torch','tkinter','ultralytics','PySide6'):
        raise RuntimeError(args[0])
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise RuntimeError('network')
sys.addaudithook(audit)
""")
        self.assertIn("contentsonly", self.invoke("--version")[0])
        for command in ([], ["crop"], ["batch"], ["analyze"], ["models"], ["doctor"], ["gui"]):
            self.assertIn("usage:", self.invoke(*command, "--help")[0])
        doc, _ = self.invoke("models", "--json")
        self.assertTrue(all(m["verification"] == "not_run" for m in doc["models"]))
        self.invoke("analyze", self.page, "--model", "heuristics", "--json")

    def test_crop_and_report(self):
        original = self.page.read_bytes()
        doc, err = self.invoke("crop", self.page, "-o", self.output, "--json", "--report", self.report,
                               "--model", "heuristics", "--jpeg-quality", "88", "--verbose")
        self.assertIn("saved", err)
        self.assertEqual(doc, json.loads(self.report.read_text(encoding="utf-8")))
        self.assertTrue(datetime.fromisoformat(doc["started_at"]).tzinfo)
        item = doc["items"][0]
        self.assertEqual((item["action"], item["status"]), ("saved", "cropped"))
        self.assertEqual(item["source_size"], [640, 480])
        self.assertNotIn("mask", item)
        self.assertTrue(self.output.read_bytes().startswith(b"\xff\xd8"))
        self.assertEqual(self.page.read_bytes(), original)
        self.invoke("crop", self.page, "-o", self.output, "--json", code=7)

    def test_invalid_configuration_precedes_inference(self):
        for args in (["--strict"], ["--model", "unknown"], ["--device", "metal"],
                     ["--jpeg-quality", "101"], ["--quiet", "--verbose"], ["--unsafe"]):
            self.invoke("crop", self.page, "-o", self.output, *args, "--json", code=2)
        self.invoke("crop", self.page, "--json", code=2)
        self.invoke("crop", self.page, "-o", "result.txt", "--json", code=2)
        self.invoke("analyze", self.source, "-o", self.output, "--json", code=2)
        self.assertFalse(self.output.exists())

    def test_strict_and_auto_fallback(self):
        doc, _ = self.invoke("analyze", self.page, "--strict", "--model", "seg62", "--json", code=4)
        self.assertFalse(doc["completed"])
        doc, err = self.invoke("analyze", self.page, "--json")
        self.assertEqual(doc["summary"]["saved"], 0)
        self.assertEqual(doc["items"][0]["action"], "not_requested")
        self.assertEqual(doc["items"][0]["model"], "heuristics")
        self.assertEqual(len(doc["items"][0]["fallbacks"]), 2)
        self.assertIn("fallback", err)
        self.assertEqual(self.invoke("analyze", self.page, "--quiet"), ("", ""))

    def test_custom_model_and_diagnostics(self):
        spec = asdict(BUILTINS["pose"])
        spec["name"] = "Example"
        (self.models / "candidate.json").write_text(json.dumps(spec))
        (self.models / "doc_detector.pt").write_bytes(b"bad")
        doc, _ = self.invoke("models", "--model-dir", self.models, "--json")
        self.assertTrue(next(m for m in doc["models"] if m["id"] == "candidate")["files_present"])
        doc, _ = self.invoke("doctor", "--json")
        self.assertTrue(doc["packages"]["cv2"]["present"])
        self.assertTrue(all(m["verification"] == "not_run" for m in doc["models"]))
        doc, _ = self.invoke("doctor", "--verify-models", "--json", code=4)
        self.assertIn("SHA-256", next(m for m in doc["models"] if m["id"] == "candidate")["error"])
        self.invoke("analyze", self.page, "--model", "candidate", "--strict", "--json", code=4)

    def test_batch_and_analyze(self):
        (self.source / "bad.jpg").write_bytes(b"bad")
        nested = self.source / "nested"
        nested.mkdir()
        (nested / "ignored.jpg").write_bytes(b"ignored")
        dst = self.home / "out"
        for cmd, args in (("analyze", []), ("batch", ["-o", dst, "--no-progress"])):
            doc, err = self.invoke(cmd, self.source, *args, "--json", "--quiet", code=5)
            self.assertIn("bad.jpg", err)
            self.assertNotIn("elapsed", err)
            self.assertEqual(doc["summary"]["total"], 2)
            self.assertEqual(doc["summary"]["saved"], int(cmd == "batch"))
            self.assertEqual(doc["summary"]["failed"], 1)
            self.assertEqual(dst.exists(), cmd == "batch")
        self.assertEqual([x.name for x in dst.iterdir()], [self.page.name])
        self.invoke("batch", self.source, "-o", self.source, "--json", code=7)

    def test_empty_corrupt_and_missing(self):
        doc, _ = self.invoke("batch", self.models, "-o", "new", "--json")
        self.assertEqual(doc["summary"]["total"], 0)
        self.assertFalse((self.home / "new").exists())
        self.page.write_bytes(b"broken")
        self.invoke("analyze", self.page, "--json", code=3)
        self.invoke("batch", "missing", "-o", "new", "--json", code=3)

    def test_review_and_unchanged_do_not_publish(self):
        image = np.zeros((480, 640, 3), np.uint8)
        for expected, code in (("unchanged", 0), ("needs_review", 6)):
            self.page.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            doc, _ = self.invoke("crop", self.page, "-o", self.output, "--model", "heuristics", "--json", code=code)
            self.assertEqual(doc["items"][0]["status"], expected)
            self.assertFalse(self.output.exists())
            image[:380, 160:480] = 220

    def test_report_and_source_protection(self):
        weights = self.models / "seg62.pt"
        weights.write_bytes(b"keep")
        self.report.write_bytes(b"saved report")
        original = self.page.read_bytes()
        for path in (weights, self.page, self.report, self.output):
            self.invoke("crop", self.page, "-o", self.output, "--report", path, "--json", code=7)
        self.invoke("crop", self.page, "-o", self.page, "--json", code=7)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.page.read_bytes(), original)
        self.assertEqual(weights.read_bytes(), b"keep")
        self.assertEqual(self.report.read_bytes(), b"saved report")

    def test_report_symlinks(self):
        link = self.home / "link"
        try:
            link.symlink_to(self.source, target_is_directory=True)
            self.report.symlink_to(self.page)
        except OSError as exc:
            self.skipTest(str(exc))
        for path in (link / "unused.json", self.report):
            self.invoke("analyze", self.page, "--report", path, "--json", code=7)

    def test_no_hard_links(self):
        with patch("os.link", side_effect=OSError("unsupported")):
            with self.assertRaisesRegex(WriteError, "hard links"):
                save_report(self.report, {}, self.page, None)
        self.assertFalse(self.report.exists())
        self.assertEqual(list(self.home.glob("*.json")), [])

    def test_streams_and_internal_error(self):
        (self.home / "sitecustomize.py").write_text("""
from contentsonly import Processor
import os
original = Processor.process
def process(self, image):
    print("python message")
    os.write(1, b'native message')
    if os.getenv("FAIL_CLI"):
        raise RuntimeError('simulated failure')
    return original(self, image)
Processor.process = process
""")
        doc, err = self.invoke("analyze", self.page, "--json")
        self.assertTrue(doc["completed"])
        self.assertIn("native message", err)
        self.env["FAIL_CLI"] = "1"
        doc, _ = self.invoke("analyze", self.page, "--json", code=1)
        self.assertIn("simulated failure", doc["error"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux display check")
    def test_no_display(self):
        _, error = self.invoke("gui", code=3)
        self.assertIn("display", error.lower())

    @unittest.skipUnless(os.name == "posix", "POSIX SIGINT")
    def test_interrupt_retains_completed_files(self):
        for index in range(80):
            (self.source / f"{index:03}.png").write_bytes(self.page.read_bytes())
        dst = self.home / "output"
        with subprocess.Popen([*self.command, "batch", self.source, "-o", dst, "--model", "heuristics",
                               "--verbose", "--json", "--report", self.report], cwd=self.home, env=self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            # Bound the initial blocking read as well as shutdown after SIGINT.
            watchdog = Timer(45, proc.kill)
            watchdog.start()
            try:
                first = proc.stderr.readline()
                self.assertIn(b"saved", first)
                proc.send_signal(signal.SIGINT)
                stdout, stderr = proc.communicate(timeout=20)
            finally:
                watchdog.cancel()
                if proc.poll() is None:
                    proc.kill()
            self.assertEqual(proc.returncode, 130, stderr)
        doc = json.loads(stdout)
        self.assertFalse(doc["completed"])
        self.assertEqual(doc, json.loads(self.report.read_bytes()))
        self.assertGreaterEqual(doc["summary"]["saved"], 1)
        for path in dst.iterdir():
            self.assertTrue((self.source / path.name).exists())
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1))

    def test_publication_not_supported(self):
        (self.home / "sitecustomize.py").write_text("""
import os
def denied(*args, **kwargs):
    raise OSError("unsupported")
os.link = denied
""")
        doc, err = self.invoke("crop", self.page, "-o", self.output, "--json", code=3)
        self.assertIn("hard links", err)
        self.assertEqual(doc["items"][0]["status"], "cropped")
        self.assertEqual(doc["items"][0]["action"], "failed")
        self.assertFalse(self.output.exists())
        self.invoke("analyze", self.page, "--report", self.report, "--json", code=3)
        self.assertFalse(self.report.exists())

    def test_priority_and_finite_values(self):
        miss = FileRecord(self.page, FileAction.SKIPPED, Status.NOT_FOUND, confidence=float("nan"))
        review = FileRecord(self.page, FileAction.WITHHELD, Status.NEEDS_REVIEW)
        conflict = FileRecord(self.page, FileAction.CONFLICT)
        error = FileRecord(self.page, FileAction.FAILED)
        self.assertIsNone(json.loads(encode(item_data(miss)))["confidence"])
        self.assertEqual(decision_code([miss]), 0)
        self.assertEqual(decision_code([review, conflict]), 7)
        self.assertEqual(decision_code([review, conflict, error]), 5)
