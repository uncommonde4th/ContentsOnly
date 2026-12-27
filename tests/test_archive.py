"""Offline regression checks for the optional Archive desktop client."""

import os
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from contentsonly import Processor, Result, Session, Status


@unittest.skipUnless(find_spec("PySide6"), "requires the gui extra")
class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from contentsonly.gui.archive import Archive

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Windows TEMP can use a short path while sessions store expanded paths.
        root = Path(tmp.name).resolve(strict=True)
        self.source = root / "Листы"
        self.source.mkdir()
        self.out = root / "out"
        self.out.mkdir()
        self.db = root / "test.db"
        self.original = cv2.imencode(".png", np.full((80, 120, 3), 200, np.uint8))[1].tobytes()
        for name in ("01.png", "02.png"):
            (self.source / name).write_bytes(self.original)
        from PySide6.QtCore import QSettings, QTimer
        from PySide6.QtWidgets import QMessageBox

        # A modal message starts a nested event loop, blocking the test timeout.
        # Allow scheduled clicks first, then fail with the actual dialog text.
        self.unexpected_dialogs = []

        def dismiss_message():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                self.unexpected_dialogs.append((dialog.windowTitle(), dialog.text()))
                dialog.reject()

        timer = QTimer()
        timer.timeout.connect(dismiss_message)
        timer.start(1000)
        self.addCleanup(self.assertEqual, self.unexpected_dialogs, [], "Unexpected Qt dialog")
        self.addCleanup(timer.stop)

        self.window = Archive(QSettings(str(root / "test.ini"), QSettings.IniFormat))
        self.window.show()
        self.addCleanup(self.window.close)
        self.editor = self.window.editor

    def wait(self):
        end = time.monotonic() + 15
        while self.editor.busy or not self.window.options.isEnabled():
            self.assertLess(time.monotonic(), end)
            self.app.processEvents()
            time.sleep(0.005)
        self.assertFalse(self.unexpected_dialogs)
        self.assertIsNone(self.window.batch.error)

    def create(self):
        result = Result(Status.NEEDS_REVIEW, (120, 80), bounds=(5, 6, 110, 70))
        with patch.object(Processor, "process_file", return_value=result) as detector:
            self.window.start(self.db, (self.source, self.out))
            self.wait()
            self.assertEqual(detector.call_count, 2)
        self.assertFalse(list(self.out.iterdir()))
        self.window.show_review()
        self.wait()
        self.assertEqual(self.editor.canvas.bounds, result.bounds)

    def test_full_frame_jpeg_uses_frozen_quality_in_editor_gallery_and_zip(self):
        from zipfile import ZipFile

        source = self.db.parent / "JPEG"
        source.mkdir()
        pixels = np.random.default_rng(42).integers(0, 256, (80, 120, 3), dtype=np.uint8)
        original = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 99])[1].tobytes()
        decoded = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
        expected = cv2.imencode(".jpg", decoded, [cv2.IMWRITE_JPEG_QUALITY, 42])[1].tobytes()
        names = ("01.jpg", "02.JPEG", "03.jpg")
        for name in names:
            (source / name).write_bytes(original)
        self.window.quality.setValue(42)
        proposal = Result(Status.NEEDS_REVIEW, (120, 80), bounds=(5, 6, 110, 70))
        with patch.object(Processor, "process", return_value=proposal):
            self.window.start(self.db, (source, self.out))
            self.wait()
        self.window.quality.setValue(95)
        self.window.show_review()
        self.wait()
        self.editor.full()
        self.editor.confirm()
        self.wait()
        self.window.home()
        selection = self.window.batch.report.items[1:2]
        with patch("contentsonly.gui.archive.approve", return_value=True):
            self.window.gallery_action("full", selection)
        target = self.out / "results.zip"
        with Session(self.db) as session:
            session.export_zip(target, include_originals=True)
        with ZipFile(target) as archive:
            for name in names[:2]:
                self.assertEqual((self.out / name).read_bytes(), expected)
                self.assertEqual(archive.read(name), expected)
            self.assertEqual(archive.read(names[2]), original)
        for name in names:
            self.assertEqual((source / name).read_bytes(), original)

    def test_confirm_resume_and_full_frame(self):
        with patch.object(Processor, "process", side_effect=AssertionError("Repeated detection")):
            self.create()
            self.editor.confirm()
            self.wait()
            self.assertEqual(
                cv2.imdecode(np.frombuffer((self.out / "01.png").read_bytes(), np.uint8), 1).shape[
                    :2
                ],
                (64, 105),
            )
            self.window.home()
            with patch.object(Processor, "process_file") as process:
                self.window.start(self.db)
                self.wait()
                process.assert_not_called()
            self.window.show_review()
            self.wait()
            self.assertEqual(self.editor.files, [self.source / "02.png"])
            self.editor.full()
            self.editor.confirm()
            self.assertEqual((self.out / "02.png").read_bytes(), self.original)
            self.assertFalse(self.editor.queue)
            with Session(self.db) as work:
                self.assertIsNone(work.config.calibration)
                self.assertEqual(
                    [r["decision"] for r in work.info()["files"]],
                    ["crop", "full_frame"],
                )
            for path in self.source.iterdir():
                self.assertEqual(path.read_bytes(), self.original)

    def test_prepared_review_is_reused_and_summary_is_deferred(self):
        self.create()
        e = self.editor
        e.loader.upcoming[2].result(timeout=5)
        with (
            patch("contentsonly.gui.archive_editor.decode", side_effect=AssertionError),
            patch.object(Session, "snapshot", side_effect=AssertionError),
        ):
            e.confirm()
            self.wait()
            self.assertIsNone(e.error)
            self.assertEqual(e.filename.text(), "02.png")
            with Session(self.db) as session:
                self.assertEqual(session.info()["files"][0]["decision"], "crop")
        self.window.home()
        self.assertEqual(self.window.batch.report.saved, 1)

    def test_prefetch_does_not_hide_modified_source(self):
        self.create()
        e = self.editor
        e.loader.upcoming[2].result(timeout=5)
        (self.source / "02.png").write_bytes(self.original + b"changed")
        e.open_index(1)
        self.wait()
        self.assertEqual(str(e.error), "Source changed")
        self.assertFalse(e.save.isEnabled())
        self.assertFalse(list(self.out.iterdir()))

    def test_changed_source_blocks_confirmation(self):
        self.create()
        (self.source / "01.png").write_bytes(self.original + b"changed")
        with patch("contentsonly.gui.archive_ui.QMessageBox.warning") as warning:
            self.editor.confirm()
            warning.assert_called_once()
        self.assertFalse(list(self.out.iterdir()))
        self.assertEqual(len(self.editor.queue), 2)

    def test_paths_and_language(self):
        from contentsonly.gui.archive_dialog import NewSession

        for english in (False, True):
            dialog = NewSession(self.window, self.window.lang)
            src, dest = dialog.fields
            src.setText(str(self.source))
            dialog.suggest()
            self.assertTrue(dialog.run.isEnabled())
            self.assertEqual(Path(dest.text()), self.source.with_name("Листы_cropped"))
            dest.setText(str(self.source))
            self.assertFalse(dialog.run.isEnabled())
            self.assertIn("same" if english else "совпадают", dialog.hint.text())
            dest.setText(str(self.out))
            self.assertTrue(dialog.run.isEnabled())
            self.assertEqual(dialog.paths, (self.source, self.out))
            self.assertFalse(self.db.exists())
            dialog.close()
            self.window.switch()

    def test_resume_draft_after_restart(self):
        from contentsonly.gui.archive import Archive

        self.create()
        e = self.editor
        e.defer()
        self.wait()
        self.assertEqual(e.files[e.index].name, "02.png")
        e.full()
        e.undo()
        self.assertEqual(e.canvas.bounds, (5, 6, 110, 70))
        e.redo()
        self.assertEqual(e.canvas.bounds, (0, 0, 120, 80))
        e.canvas.display(2)
        self.window.switch()
        self.assertIn("Full", e.save.text().title())
        self.window.theme()
        settings = self.window.settings
        settings.sync()
        self.window.close()
        self.window = Archive(settings)
        self.addCleanup(self.window.close)
        self.window.show()
        self.assertTrue(self.window.dark and self.window.lang.en)
        self.assertEqual(self.window.list.count(), 1)
        self.editor = self.window.editor
        self.window.start(self.db)
        self.wait()
        self.window.show_review()
        self.wait()
        self.assertEqual(self.editor.files[self.editor.index].name, "02.png")
        self.assertEqual(self.editor.canvas.bounds, (0, 0, 120, 80))
        self.assertFalse(list(self.out.iterdir()))
        self.editor.reset()
        self.assertEqual(self.editor.canvas.bounds, (5, 6, 110, 70))
        self.window.home()
        self.window.remove()
        self.assertEqual(self.window.list.count(), 0)
        self.assertTrue(self.db.is_file())

    def test_conflict_hint(self):
        self.window.start(self.db, (self.source, self.source))
        end = time.monotonic() + 10
        while not self.window.options.isEnabled():
            self.assertLess(time.monotonic(), end)
            self.app.processEvents()
        self.assertIn("папку", self.window.description.text())
        self.window.switch()
        self.assertIn("output folder", self.window.description.text())
        self.assertFalse(self.db.exists())

    def test_compare_and_keyboard(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.create()
        e = self.editor
        e.canvas.setFocus()
        e.modes[3].click()
        self.assertEqual(e.canvas.pair.pixmap().width(), 105)
        e.modes[1].click()
        QTest.keyClick(e.canvas, Qt.Key_Return)
        self.assertFalse(list(self.out.iterdir()))
        e.modes[0].click()
        QTest.keyClick(e.canvas, Qt.Key_F)
        self.assertEqual(e.canvas.bounds, (0, 0, 120, 80))
        QTest.keyClick(e.canvas, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(e.canvas.bounds, (5, 6, 110, 70))

    def test_view_modes_follow_navigation_and_confirmation(self):
        self.create()
        e = self.editor
        for mode in (2, 1, 0, 3):
            e.modes[mode].click()
            e.open_index(1 - e.index)
            self.wait()
            self.assertEqual(e.canvas.mode, mode)
            self.assertEqual([b.isChecked() for b in e.modes], [i == mode for i in range(4)])
            self.assertEqual(e.save.isEnabled(), mode != 1)
            self.assertEqual(e.canvas.item.pixmap().width(), 105 if mode == 2 else 120)
            self.assertEqual(e.canvas.pair is not None, mode == 3)
        e.confirm()
        self.wait()
        self.assertEqual(e.canvas.mode, 3)
        self.assertEqual(e.canvas.pair.pixmap().width(), 105)

    def test_full_filename_in_header(self):
        name = "Архив_Дело_" + "0123456789_" * 12 + ".png"
        (self.source / "02.png").rename(self.source / name)
        self.create()
        e = self.editor
        e.open_index(1)
        self.wait()
        self.app.processEvents()
        self.assertEqual(e.filename.text(), name)
        self.assertGreaterEqual(e.filename.height(), e.filename.heightForWidth(e.filename.width()))
        self.assertGreater(e.filename.x(), e.name.x())
        self.assertLessEqual(
            e.filename.geometry().bottom(), e.canvas.mapTo(e, e.canvas.rect().topLeft()).y()
        )

    def test_rail_hover_in_both_languages(self):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QEnterEvent
        from PySide6.QtWidgets import QToolTip

        with patch.object(QToolTip, "showText") as tip:
            for button in (
                self.window.browse,
                self.window.toggle,
                self.window.locale,
            ):
                before = button.toolTip()
                self.assertTrue(before)
                self.app.sendEvent(button, QEnterEvent(QPointF(), QPointF(), QPointF()))
                self.assertEqual(tip.call_args.args[1], before)
                self.window.switch()
                self.assertNotEqual(before, button.toolTip())
                self.window.switch()

    def test_start_toggle_and_continue(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        self.create()
        e = self.editor
        self.assertEqual(self.window.review.text(), "Начать проверку")
        self.assertEqual(e.canvas.mode, 3)
        e.canvas.setFocus()
        for mode in (0, 3):
            QTest.keyClick(e.canvas, Qt.Key_X)
            self.assertEqual(e.canvas.mode, mode)
        e.confirm()
        self.wait()
        self.assertEqual(self.window.review.text(), "Продолжить проверку")
        self.window.home()
        self.window.start(self.db)
        self.wait()
        self.assertEqual(self.window.review.text(), "Продолжить проверку")

    def test_bulk_with_draft_and_deferred(self):
        self.create()
        e = self.editor
        e.full()
        e.defer()
        self.wait()
        with patch("contentsonly.gui.archive_editor.approve", return_value=False):
            e.bulk.click()
        self.assertFalse(list(self.out.iterdir()))
        with patch("contentsonly.gui.archive_editor.approve", return_value=True):
            e.bulk.click()
            self.wait()
        self.assertFalse(e.queue)
        self.assertEqual((self.out / "01.png").read_bytes(), self.original)
        self.assertNotEqual((self.out / "02.png").read_bytes(), self.original)
        with Session(self.db) as session:
            self.assertEqual(
                [r["decision"] for r in session.info()["files"]], ["full_frame", "crop"]
            )

    def test_bulk_partial_conflict(self):
        self.create()
        other = self.out / "02.png"
        other.write_bytes(b"existing")
        with (
            patch("contentsonly.gui.archive_editor.approve", return_value=True),
            patch("contentsonly.gui.archive_ui.QMessageBox.warning") as warn,
        ):
            self.editor.bulk.click()
            self.wait()
            warn.assert_called_once()
        self.assertEqual(list(self.editor.queue), [self.source / "02.png"])
        self.assertTrue((self.out / "01.png").is_file())
        self.assertEqual(other.read_bytes(), b"existing")

    def test_session_zip(self):
        from zipfile import ZipFile

        self.create()
        self.editor.confirm()
        self.wait()
        self.window.home()
        target = self.db.with_name("Листы.zip")
        self.assertTrue(self.window.zip_btn.isVisible())
        with (
            patch("contentsonly.gui.archive.approve", side_effect=[False, True]) as ask,
            patch(
                "contentsonly.gui.archive.QFileDialog.getSaveFileName",
                return_value=(str(target), ""),
            ) as picker,
            patch("contentsonly.gui.archive.QMessageBox.information") as success,
        ):
            self.window.zip_btn.click()
            picker.assert_not_called()
            self.assertIn("в исходном виде", ask.call_args.args[2])
            self.window.zip_btn.click()
            success.assert_called_once()
            self.assertEqual(Path(picker.call_args.args[2]), self.out.with_suffix(".zip"))
            self.assertIn("Оригиналов: 1", success.call_args.args[2])
            self.assertIn("MiB", ask.call_args.args[2])
        with ZipFile(target) as archive:
            self.assertEqual(archive.namelist(), ["01.png", "02.png"])
            self.assertEqual(archive.read("01.png"), (self.out / "01.png").read_bytes())
            self.assertEqual(archive.read("02.png"), self.original)
        self.assertFalse((self.out / "02.png").exists())
        self.assertEqual(len(self.editor.queue), 1)
        from contentsonly import OutputConflict, ReadError

        with Session(self.db) as session:
            with self.assertRaises(OutputConflict):
                session.export_zip(target, include_originals=True)
            new = target.with_name("next.zip")
            with self.assertRaises(OutputConflict):
                session.export_zip(new)
            (self.source / "02.png").write_bytes(b"changed")
            with self.assertRaises(ReadError):
                session.export_zip(new, include_originals=True)
            self.assertFalse(new.exists())
            self.assertEqual(list(target.parent.glob("*.zip")), [target])

    def test_gallery_filter_jump_defer_and_export(self):
        from contentsonly.gui.archive_gallery import Gallery
        from zipfile import ZipFile

        self.create()
        self.editor.defer()
        self.wait()
        self.window.home()
        dialog = Gallery(self.window)
        dialog.show()
        self.addCleanup(dialog.reject)
        self.assertEqual(dialog.selected(), [1])
        self.app.processEvents()
        for job in list(dialog.jobs.values()):
            job.result(timeout=3)
        self.app.processEvents()
        self.assertFalse(dialog.icons[0].isNull())
        self.assertGreater(dialog.grid.visualItemRect(dialog.grid.item(0)).height(), 130)
        dialog.filter.setCurrentIndex(4)
        self.assertFalse(dialog.grid.item(0).isHidden())
        self.assertTrue(dialog.grid.item(1).isHidden())
        dialog.number.setValue(2)
        dialog.jump()
        self.assertEqual(dialog.selected(), [1])
        dialog.next_pending()
        self.assertEqual(dialog.selected(), [0])
        dialog.grid.item(1).setSelected(True)
        self.assertEqual(dialog.selected(), [0, 1])
        self.assertTrue(dialog.buttons["confirm"].isEnabled())
        self.assertFalse(dialog.buttons["open"].isEnabled())
        dialog.search.setText("02.PNG")
        self.assertTrue(dialog.grid.item(0).isHidden())
        dialog.grid.item(1).setSelected(True)
        dialog.buttons["export"].click()
        target = self.out / "selected.zip"
        with (
            patch("contentsonly.gui.archive.approve", return_value=True),
            patch("contentsonly.gui.archive.QFileDialog.getSaveFileName", return_value=(str(target), "")),
            patch("contentsonly.gui.archive.QMessageBox.information"),
        ):
            self.window.gallery_action(dialog.action, dialog.selection)
        with ZipFile(target) as z:
            self.assertEqual(z.namelist(), ["02.png"])
            self.assertEqual(z.read("02.png"), self.original)
        self.assertEqual(len(self.editor.queue), 2)

    def test_gallery_saved_auto_edit_and_reset(self):
        result = Result(Status.CROPPED, (120, 80), np.zeros((60, 90, 3), np.uint8), (0, 0, 90, 60))
        with patch.object(Processor, "process_file", return_value=result):
            self.window.start(self.db, (self.source, self.out))
            self.wait()
        b = self.window.batch
        original_result = (self.out / "02.png").read_bytes()
        self.window.gallery_action("open", [b.report.items[1]])
        self.wait()
        self.assertEqual(self.editor.index, 1)
        with patch("contentsonly.gui.archive.approve", return_value=True):
            self.editor.reopen()
            self.wait()
        self.assertEqual(self.editor.files, [self.source / "02.png"])
        self.assertEqual(next(self.out.glob(".contentsonly-*/02.png")).read_bytes(), original_result)
        self.editor.full()
        self.editor.reset()
        self.assertEqual(self.editor.canvas.bounds, result.bounds)
        self.editor.full()
        self.editor.confirm()
        self.wait()
        self.assertEqual((self.out / "02.png").read_bytes(), self.original)
        self.assertEqual((self.out / "01.png").read_bytes(), original_result)

    def test_gallery_changed_output_blocks_group_action(self):
        auto = Result(Status.CROPPED, (120, 80), np.zeros((60, 90, 3), np.uint8), (0, 0, 90, 60))
        with patch.object(Processor, "process_file", return_value=auto):
            self.window.start(self.db, (self.source, self.out))
            self.wait()
        target = self.out / "02.png"
        target.write_bytes(b"external")
        with (
            patch("contentsonly.gui.archive.approve", return_value=True),
            patch("contentsonly.gui.archive_ui.QMessageBox.warning") as warn,
        ):
            self.window.gallery_action("review", self.window.batch.report.items)
            warn.assert_called_once()
        self.assertEqual(target.read_bytes(), b"external")
        self.assertEqual(list(self.editor.queue), [self.source / "01.png"])

    def test_gallery_skipped_review_and_selection_guards(self):
        from contentsonly import ConfigurationError
        with patch.object(Processor, "process_file", return_value=Result(Status.UNCHANGED, (120, 80))):
            self.window.start(self.db, (self.source, self.out))
            self.wait()
        with Session(self.db) as session:
            with self.assertRaises(ConfigurationError):
                session.export_zip(self.out / "test.zip", file_ids={"unknown"})
        self.assertFalse(list(self.out.iterdir()))
        with patch("contentsonly.gui.archive.approve", return_value=True):
            self.window.gallery_action("open", [self.window.batch.report.items[1]])
            self.wait()
        self.assertEqual(self.editor.canvas.bounds, (0, 0, 120, 80))
        self.assertEqual(self.editor.filename.text(), "02.png")

    def test_gallery_group_operations(self):
        self.create()
        self.editor.change((10, 10, 90, 50))
        self.window.home()
        b = self.window.batch
        with patch("contentsonly.gui.archive.approve", return_value=True):
            self.window.gallery_action("confirm", b.report.items[:1])
            self.assertEqual(b.report.items[0].bounds, (10, 10, 90, 50))
            self.assertEqual(len(self.editor.queue), 1)
            self.window.gallery_action("full", b.report.items)
            self.assertEqual(len(self.editor.queue), 0)
            for path in self.source.iterdir():
                self.assertEqual((self.out / path.name).read_bytes(), self.original)
            self.window.gallery_action("review", b.report.items)
            self.assertEqual(len(self.editor.queue), 2)
            self.assertEqual(b.report.items[0].bounds, (5, 6, 110, 70))

    def test_batch_queue_pause_and_remove(self):
        queue = self.window.batches
        second = self.db.parent / "second"
        second.mkdir()
        (second / "p.png").write_bytes(self.original)
        with (
            patch("contentsonly.gui.archive_storage.session_directory", return_value=self.db.parent / "private"),
            patch.object(Processor, "process_file", return_value=Result(Status.UNCHANGED, (120, 80))),
        ):
            queue.enqueue([self.source, second, second])
            queue.begin()
            queue.pause()
            end = time.monotonic() + 10
            while queue.active:
                self.assertLess(time.monotonic(), end)
                self.app.processEvents()
                time.sleep(.005)
            self.assertEqual(len(queue.pending), 1)
            self.assertFalse((self.db.parent / "second_cropped").exists())
            queue.list.setCurrentRow(1)
            queue.drop()
            self.assertFalse(queue.pending)
            self.assertEqual(queue.list.count(), 1)

    def test_background_queue_preserves_foreground_review(self):
        from zipfile import ZipFile

        self.create()
        self.window.home()
        before = self.window.batch
        zip_path = self.source.with_suffix(".zip")
        with ZipFile(zip_path, "w") as archive:
            archive.writestr("a.png", self.original)
        queue = self.window.batches
        store = self.db.parent / "sessions"
        with (
            patch("contentsonly.gui.archive_storage.session_directory", return_value=store),
            patch.object(Processor, "process_file", return_value=Result(Status.UNCHANGED, (120, 80))),
        ):
            queue.enqueue([self.source, zip_path])
            queue.begin()
            self.window.show_review()
            self.wait()
            end = time.monotonic() + 10
            while queue.active:
                self.assertLess(time.monotonic(), end)
                self.app.processEvents()
                time.sleep(.005)
        self.assertEqual(len(self.window.history), 3)
        self.assertIs(before, self.window.batch)
        self.assertEqual(self.editor.filename.text(), "01.png")
        self.assertEqual(len(list(store.glob("*.db"))), 2)
        self.assertTrue(all(queue.list.item(i).text().startswith("✓") for i in range(2)))
        self.assertEqual(len({r["identity"][2] for r in self.window.history}), 3)

    def test_auto_and_unchanged_zip(self):
        from zipfile import ZipFile

        auto = Result(Status.CROPPED, (120, 80), np.zeros((60, 90, 3), np.uint8), (0, 0, 90, 60))
        with patch.object(
            Processor, "process_file", side_effect=[auto, Result(Status.UNCHANGED, (120, 80))]
        ):
            self.window.start(self.db, (self.source, self.out))
            self.wait()
        self.assertTrue(self.window.review.isHidden())
        self.assertTrue(self.window.zip_btn.isVisible())
        target = self.db.with_suffix(".zip")
        with Session(self.db) as session:
            session.export_zip(target)
        with ZipFile(target) as archive:
            self.assertEqual(archive.read("01.png"), (self.out / "01.png").read_bytes())
            self.assertEqual(archive.read("02.png"), self.original)

    def test_bulk_default_button_cancels(self):
        from PySide6.QtCore import QTimer

        self.create()
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().defaultButton().click())
        self.editor.bulk.click()
        self.assertEqual(len(self.editor.queue), 2)
        self.assertFalse(list(self.out.iterdir()))

    def test_quick_open_gallery_and_edit_saved(self):
        self.create()
        e = self.editor
        e.full()
        e.confirm()
        self.wait()
        e.confirm()
        self.wait()
        self.assertIn("Обрезано: 1", self.window.folder_info.text())
        self.assertIn("Оригиналов: 1", self.window.folder_info.text())
        self.assertIn(str(self.out), self.window.folder_info.text())
        with (
            patch.object(Session, "resume", side_effect=AssertionError),
            patch("contentsonly.sessions.digest", side_effect=AssertionError),
        ):
            self.window.latest()
            self.wait()
        with (
            patch("contentsonly.gui.archive.approve", return_value=True),
            patch.object(Processor, "process_file", side_effect=AssertionError),
        ):
            self.assertFalse(hasattr(self.window, "undo_btn"))
            self.window.gallery_action("open", [self.window.batch.report.items[1]])
            self.wait()
            e.reopen_btn.click()
            self.wait()
            self.assertEqual(e.files, [self.source / "02.png"])
            self.assertFalse((self.out / "02.png").exists())
            e.full()
            e.confirm()
            self.wait()
            self.window.saved_btn.click()
            self.wait()
            self.assertEqual(e.files, [self.source / "01.png", self.source / "02.png"])
            self.assertEqual(e.canvas.bounds, (0, 0, 120, 80))
            e.reopen_btn.click()
            self.wait()
            self.assertEqual(e.canvas.bounds, (0, 0, 120, 80))
            e.reset()
            e.confirm()
            self.wait()
        self.assertNotEqual((self.out / "01.png").read_bytes(), self.original)
        self.assertEqual((self.out / "02.png").read_bytes(), self.original)
        self.assertEqual(len(list(self.out.glob(".contentsonly-*/*.png"))), 2)

    def test_reopen_refuses_modified_result(self):
        self.create()
        self.editor.confirm()
        self.wait()
        self.window.home()
        target = self.out / "01.png"
        target.write_bytes(b"external")
        with (
            patch("contentsonly.gui.archive.approve", return_value=True),
            patch("contentsonly.gui.archive_ui.QMessageBox.warning") as warn,
        ):
            self.window.gallery_action("review", self.window.batch.report.items[:1])
            warn.assert_called_once()
        self.assertEqual(target.read_bytes(), b"external")

    def test_quick_reopen_keeps_cached_proposals_for_same_session(self):
        result = Result(Status.NEEDS_REVIEW, (120, 80), bounds=(5, 6, 110, 70))
        with patch.object(Processor, "process", return_value=result):
            self.window.start(self.db, (self.source, self.out))
            self.wait()
        cache = self.window.batch.cache
        self.assertEqual(len(cache.entries), 2)
        self.window.latest()
        self.wait()
        self.assertIs(self.window.batch.cache, cache)
        self.window.show_review()
        self.wait()
        self.editor.open_index(1)
        self.wait()
        self.assertEqual(self.editor.loader.upcoming[0], self.source / "01.png")
        with patch("contentsonly.sessions.decode", side_effect=AssertionError):
            self.editor.confirm()
            self.wait()
        self.assertTrue((self.out / "02.png").is_file())
        self.assertEqual(len(cache.entries), 1)

    def test_cached_batch_does_not_decode_or_infer_again(self):
        result = Result(Status.NEEDS_REVIEW, (120, 80), bounds=(5, 6, 110, 70))
        with patch.object(Processor, "process", return_value=result) as process:
            self.window.start(self.db, (self.source, self.out))
            self.wait()
            self.window.show_review()
            self.wait()
            with (
                patch("contentsonly.gui.archive_editor.approve", return_value=True),
                patch("contentsonly.sessions.decode", side_effect=AssertionError),
            ):
                self.editor.bulk.click()
                self.assertEqual(self.window.pages.currentIndex(), 0)
                self.wait()
            self.assertEqual(process.call_count, 2)
            self.assertEqual(self.window.batch.report.saved, 2)
            self.assertEqual(len(self.window.batch.cache.entries), 0)

    def test_interrupted_reopen_recovers_on_refresh(self):
        self.create()
        self.editor.confirm()
        self.wait()
        with Session(self.db) as session:
            row = session.info()["files"][0]
            with (
                patch.object(session, "_restore_review", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                session.reopen(row["id"], row["output_sha256"])
        with (
            Session(self.db) as session,
            patch.object(Processor, "process_file", side_effect=AssertionError),
        ):
            self.assertEqual(len(session.resume().review), 2)
            self.assertIsNone(session.last_confirmation())

    def managed_session(self):
        store = self.db.parent / "private"
        storage = patch("contentsonly.gui.archive_storage.session_directory", return_value=store)
        storage.start()
        self.addCleanup(storage.stop)
        result = Result(Status.NEEDS_REVIEW, (120, 80), bounds=(5, 6, 110, 70))
        with (
            patch("contentsonly.gui.archive.NewSession") as dialog,
            patch.object(Processor, "process_file", return_value=result),
        ):
            dialog.return_value.exec.return_value = True
            dialog.return_value.paths = (self.source, self.out)
            self.window.create()
            self.wait()
        path = self.window.batch.path
        self.assertEqual(path.parent, store)
        self.assertTrue(path.is_file())
        self.assertFalse(list(self.db.parent.glob("*.db")))
        return path

    def test_zip_picker_and_session(self):
        from zipfile import ZipFile
        from contentsonly.gui.archive_dialog import NewSession, SourcePicker

        archive = self.db.with_name("Дело 1.ZIP")
        with ZipFile(archive, "w") as z:
            for folder in ("a", "b"):
                z.writestr(folder + "/01.png", self.original)
            z.writestr("notes.txt", "skip")
        original = archive.read_bytes()
        dialog = NewSession(self.window, self.window.lang)
        picker = SourcePicker(dialog, self.window.lang, str(self.source))
        picker.choose_folder.click()
        self.assertEqual(Path(picker.folder), self.source)
        picker = SourcePicker(dialog, self.window.lang, str(archive.parent))
        picker.selectFile(archive.name)
        picker.accept()
        self.assertEqual(picker.result(), 1)
        dialog.fields[0].setText(picker.selectedFiles()[0])
        self.assertEqual(Path(dialog.fields[1].text()), archive.with_name("Дело 1_cropped"))
        self.assertTrue(dialog.run.isEnabled())
        self.source = archive
        db = self.managed_session()
        root = self.window.batch.source
        self.assertEqual(sorted(p.name for p in root.glob("*.png")), ["01.png", "01_2.png"])
        self.assertEqual(self.window.heading.text(), archive.name)
        self.window.show_review()
        self.wait()
        self.assertEqual(self.editor.name.toolTip(), archive.name)
        self.editor.confirm()
        self.wait()
        self.window.home()
        with patch.object(Processor, "process_file", side_effect=AssertionError), patch(
            "contentsonly.gui.archive_zip.extract", side_effect=AssertionError
        ):
            self.window.latest()
            self.wait()
        self.assertEqual(len(self.editor.queue), 1)
        self.assertEqual(self.window.heading.text(), archive.name)
        with patch("contentsonly.gui.archive.approve", return_value=True):
            self.window.forget.click()
        self.assertFalse(root.exists())
        self.assertFalse(db.exists())
        self.assertTrue((self.out / "01.png").exists())
        self.assertEqual(archive.read_bytes(), original)

    def test_zip_rejects_bad_inputs_and_cleans_up(self):
        from zipfile import ZipFile, ZipInfo
        from contentsonly.gui import archive_zip

        archive = self.db.with_suffix(".zip")
        link = ZipInfo("link.png")
        link.create_system = 3
        link.external_attr = 0o120777 << 16

        def extract(cancel=False):
            archive_zip.extract(self.db, archive, lambda *args: None, lambda: cancel)

        archive.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Invalid ZIP"):
            extract()
        for name in ("../outside.png", "C:\\bad.png", "/bad.png", link, "notes.txt"):
            with ZipFile(archive, "w") as z:
                z.writestr(name, self.original)
            with self.assertRaises(ValueError):
                extract()
            self.assertFalse(self.db.with_suffix(".input").exists())
        self.assertFalse(self.db.with_name("outside.png").exists())
        with ZipFile(archive, "w") as z:
            z.writestr("1.png", self.original)
        with patch.object(archive_zip, "MAX_TOTAL", 1), self.assertRaises(ValueError):
            extract()
        with self.assertRaises(InterruptedError):
            extract(True)
        self.assertFalse(self.db.with_suffix(".input").exists())
        damaged = archive.read_bytes().replace(self.original, b"!" + self.original[1:])
        archive.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "Invalid ZIP"):
            extract()
        self.assertFalse(self.db.with_suffix(".input").exists())

    def test_zip_delete_protects_user_files(self):
        from zipfile import ZipFile
        from contentsonly import OutputConflict
        from contentsonly.gui.archive_storage import delete_session

        self.source = self.db.with_suffix(".zip")
        with ZipFile(self.source, "w") as archive:
            archive.writestr("a.png", self.original)
        path = self.managed_session()
        root = self.window.batch.source

        def stop(current, total):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            delete_session(path, self.window.history[0]["identity"], progress=stop)
        self.assertTrue(path.exists())
        self.assertEqual((root / "a.png").read_bytes(), self.original)
        for name in ("extra.png", "a.png"):
            (root / name).write_bytes(b"edited")
            with self.assertRaises(OutputConflict):
                delete_session(path, self.window.history[0]["identity"])
            self.assertEqual((root / name).read_bytes(), b"edited")
            self.assertTrue(path.exists())
            (root / name).unlink()

    def test_private_session_delete_and_cancel(self):
        path = self.managed_session()
        self.window.show_review()
        self.wait()
        self.editor.confirm()
        self.wait()
        self.editor.full()
        cache_key = self.editor.loader.key
        key = self.editor.draft_key()
        self.window.home()
        self.assertTrue(self.window.settings.contains(key))
        for _ in range(2):
            entry = self.window.list.item(0)
            for text in [
                entry.text(),
                entry.toolTip(),
                self.window.heading.toolTip(),
                self.window.description.toolTip(),
            ]:
                self.assertNotIn(".db", text)
                self.assertNotIn(path.stem, text)
            self.window.switch()
        with patch("contentsonly.gui.archive.approve", side_effect=[False, True]):
            self.window.forget.click()
            self.assertTrue(path.exists())
            self.assertEqual(self.window.list.count(), 1)
            self.window.forget.click()
        self.assertFalse(path.exists())
        self.assertFalse(self.window.settings.contains(key))
        self.assertNotIn(cache_key, self.editor.edits)
        self.assertNotIn(cache_key, self.editor.loader.cache)
        self.assertEqual(self.window.list.count(), 0)
        self.assertFalse(self.window.editor.queue)
        self.assertIsNone(self.window.batch)
        self.assertTrue(self.window.review.isHidden())
        self.assertTrue((self.out / "01.png").exists())
        self.assertEqual((self.source / "02.png").read_bytes(), self.original)

    def test_private_session_rejects_busy_or_replaced(self):
        path = self.managed_session()
        with (
            patch("contentsonly.gui.archive.approve", return_value=True),
            patch("contentsonly.gui.archive_ui.QMessageBox.warning") as warn,
        ):
            with Session(path):
                self.window.remove()
            self.assertEqual(warn.call_count, 1)
            path.rename(self.db)
            with Session.create(path, self.source, self.out):
                pass
            self.window.remove()
            self.assertEqual(warn.call_count, 2)
            self.assertTrue(path.exists())
            self.assertTrue(self.db.exists())
            self.assertEqual(self.window.list.count(), 1)

    def test_recent_sessions_are_not_evicted(self):
        self.managed_session()
        from contentsonly.gui.archive import Archive
        from contentsonly.gui.archive_storage import new_session_path

        result = Result(Status.UNCHANGED, (120, 80))
        with patch.object(Processor, "process_file", return_value=result):
            for _ in range(12):
                self.window.start(new_session_path(), (self.source, self.out))
                self.wait()
        self.assertEqual(self.window.list.count(), 13)
        other = Archive(self.window.settings)
        self.addCleanup(other.close)
        self.assertEqual(other.list.count(), 13)
        active = self.window.batch
        oldest = Path(self.window.history[-1]["path"])
        self.window.list.setCurrentRow(12)
        with patch("contentsonly.gui.archive.approve", return_value=True):
            self.window.remove()
        self.assertIs(self.window.batch, active)
        self.assertFalse(oldest.exists())
        self.assertTrue(active.path.exists())

    def test_private_session_rejects_symbolic_link(self):
        path = self.managed_session()
        path.rename(self.db)
        try:
            path.symlink_to(self.db)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        with (
            patch("contentsonly.gui.archive.approve", return_value=True),
            patch("contentsonly.gui.archive_ui.QMessageBox.warning") as warn,
        ):
            self.window.remove()
            warn.assert_called_once()
        self.assertTrue(path.is_symlink())
        self.assertTrue(self.db.is_file())
        self.assertEqual(self.window.list.count(), 1)

    def test_repeat_source_continue_or_create(self):
        from PySide6.QtCore import QTimer

        original_session = self.managed_session()
        self.window.show_review()
        self.wait()
        self.editor.confirm()
        self.wait()
        self.window.home()
        previous = (self.out / "01.png").read_bytes()
        first = self.source.with_name("Листы_cropped")
        first.mkdir()
        first.with_name("Листы_cropped_2").touch()
        free = first.with_name("Листы_cropped_3")

        def choose_new():
            dialog = self.app.activeModalWidget()
            dialog.fields[0].setText(str(self.source))
            dialog.run.click()

        with patch.object(
            Processor, "process_file", return_value=Result(Status.UNCHANGED, (120, 80))
        ) as process:
            QTimer.singleShot(0, choose_new)
            self.window.create()
            self.wait()
            self.assertEqual(process.call_count, 2)
        self.assertEqual(self.window.batch.output, free)
        self.assertTrue(free.is_dir())
        self.assertNotEqual(self.window.batch.path, original_session)
        self.assertEqual(len(self.window.history), 2)
        self.assertEqual((self.out / "01.png").read_bytes(), previous)

        def continue_first():
            dialog = self.app.activeModalWidget()
            dialog.fields[0].setText(str(self.source))
            dialog.sessions.setCurrentIndex(1)
            dialog.resume_button.click()

        with (
            patch.object(Processor, "process_file", side_effect=AssertionError),
            patch.object(Session, "create", side_effect=AssertionError),
        ):
            QTimer.singleShot(0, continue_first)
            self.window.create()
            self.wait()
        self.assertEqual(self.window.batch.path, original_session)
        self.assertEqual(self.window.batch.report.saved, 1)
        self.assertEqual(len(self.editor.queue), 1)
        self.assertEqual(len(self.window.history), 2)
        self.assertFalse(first.with_name("Листы_cropped_4").exists())

    def test_reserved_destination_and_other_source(self):
        from contentsonly.gui.archive_dialog import NewSession

        reserved = self.source.with_name("Листы_cropped")
        with patch.object(
            Processor, "process_file", return_value=Result(Status.UNCHANGED, (120, 80))
        ):
            self.window.start(self.db, (self.source, reserved))
            self.wait()
        self.assertFalse(reserved.exists())
        for english in (False, True):
            dialog = NewSession(self.window, self.window.lang)
            source, output = dialog.fields
            source.setText(str(self.source))
            self.assertFalse(dialog.previous.isHidden())
            self.assertEqual(dialog.sessions.count(), 1)
            self.assertNotIn(".db", dialog.sessions.currentText())
            self.assertEqual(
                dialog.run.text(), "Create new session" if english else "Создать новую сессию"
            )
            self.assertEqual(Path(output.text()), self.source.with_name("Листы_cropped_2"))
            output.setText(str(reserved))
            self.assertFalse(dialog.run.isEnabled())
            self.assertTrue(dialog.resume_button.isEnabled())
            source.setText(str(self.out))
            self.assertTrue(dialog.previous.isHidden())
            self.assertEqual(dialog.sessions.count(), 0)
            dialog.reject()
            self.window.switch()

    def test_suggested_output_taken_while_dialog_open(self):
        from contentsonly.gui.archive_dialog import NewSession

        dialog = NewSession(self.window, self.window.lang)
        dialog.fields[0].setText(str(self.source))
        original = Path(dialog.fields[1].text())
        original.mkdir()
        dialog.accept()
        self.assertEqual(dialog.result(), 0)
        self.assertEqual(Path(dialog.fields[1].text()), original.with_name("Листы_cropped_2"))
        self.assertFalse(Path(dialog.fields[1].text()).exists())
        self.assertIn("занята", dialog.hint.text())
        dialog.reject()

    def test_preferences_roundtrip_and_validation(self):
        from contentsonly.gui.archive_preferences import Preferences
        from contentsonly.gui.archive_dialog import NewSession

        w = self.window
        dialog = Preferences(w)
        dialog.suffix.setText("../bad")
        dialog.accept()
        self.assertFalse(dialog.result())
        dialog.suffix.setText("_done")
        dialog.quality.setValue(88)
        dialog.cache.setValue(32)
        dialog.mode.setCurrentIndex(0)
        dialog.shortcut.setCurrentText("V")
        dialog.inspect(True)
        self.assertIn("models", dialog.report)
        dialog.accept()
        other = type(w)(w.settings)
        self.addCleanup(other.close)
        self.assertEqual(other.quality.value(), 88)
        self.assertEqual(other.editor.compare_shortcut.key().toString(), "V")
        batch = NewSession(other, other.lang)
        batch.fields[0].setText(str(self.source))
        self.assertTrue(batch.fields[1].text().endswith("_done"))

    def test_automatic_zip_never_replaces_existing_file(self):
        from zipfile import ZipFile

        self.create()
        self.window.settings.setValue("auto_zip", True)
        existing = self.out.with_suffix(".zip")
        existing.write_bytes(b"keep")
        self.editor.confirm()
        self.wait()
        self.assertFalse((existing.parent / "out_2.zip").exists())
        with patch("contentsonly.gui.archive.QMessageBox.information"):
            self.editor.confirm()
            self.wait()
        self.assertEqual(existing.read_bytes(), b"keep")
        with ZipFile(existing.parent / "out_2.zip") as archive:
            self.assertEqual(sorted(archive.namelist()), ["01.png", "02.png"])

    def test_primary_gui_and_shortcut_hint(self):
        from PySide6.QtWidgets import QPushButton

        from contentsonly.cli import main

        self.assertNotIn("✎", [b.text() for b in self.window.findChildren(QPushButton)])
        for expected in ("Сравнить", "Compare"):
            self.assertIn(expected, self.editor.mode_hint.text())
            self.assertIn("X", self.editor.mode_hint.text())
            self.window.switch()
        with (
            patch.dict(os.environ, DISPLAY=":0"),
            patch("contentsonly.gui.archive.main", return_value=0) as start,
        ):
            self.assertEqual(main(["gui", "--session", str(self.db)]), 0)
            start.assert_called_once_with(self.db, None, None)

    def test_portable_storage(self):
        import sys

        from contentsonly.gui.archive_storage import desktop_settings, new_session_path

        exe = self.db.parent / "Моя программа" / "ContentsOnly-GUI"
        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "executable", str(exe)),
        ):
            settings = desktop_settings()
            settings.setValue("language", "en")
            settings.sync()
            self.assertTrue((exe.parent / "data/settings.ini").is_file())
            self.assertEqual(new_session_path().parent, exe.parent / "data/sessions")
