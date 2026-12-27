"""Qt Widgets desktop application."""

import json
import logging
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QSpinBox,
    QStackedWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from contentsonly import Processor, ProcessorConfig, Profiles, Session, Status
from contentsonly.sessions import ReviewCache

from . import archive_zip
from .archive_dialog import NewSession
from .archive_gallery import Gallery
from .archive_queue import BatchQueue
from .archive_preferences import Preferences, number, valid_suffix
from .archive_editor import Editor
from .archive_storage import delete_session, desktop_settings, managed, new_session_path
from .archive_tasks import SessionProgress, Worker, approve
from .archive_ui import PICKER_OPTIONS, Language, button, label, logo, thumbnail


class Batch(QThread):
    """Own the SQLite connection and detector exclusively in the worker."""

    created = Signal()
    progress = Signal(int, int, str)

    def __init__(self, path, folders, expected, config):
        super().__init__()
        self.expected = expected
        self.config = config
        self.path = path
        self.folders = folders
        self.origin = folders[0] if folders else None
        self.error = None
        self.report = None
        self.quick = False
        self.cache = ReviewCache()

    def snapshot(self, work):
        self.report = work.snapshot()
        self.session_id = work.id
        self.rows = {row["name"]: row for row in work.info()["files"]}

    def advance(self, current, total, path):
        self.progress.emit(current, total, Path(path).name)
        if self.isInterruptionRequested():
            raise InterruptedError("stopped")

    def open_session(self):
        if not self.folders:
            return Session(self.path)
        source, output = self.folders
        if not archive_zip.is_zip(source):
            return Session.create(self.path, source, output, self.config)
        root = archive_zip.extract(self.path, source, self.advance, self.isInterruptionRequested)
        try:
            return Session.create(self.path, root, output, self.config)
        except Exception:
            archive_zip.remove_snapshot(root)
            raise

    def run(self):
        try:
            with self.open_session() as work:
                if self.expected and self.expected != (
                    work.id,
                    work.source,
                    work.destination,
                ):
                    raise ValueError("replaced")
                self.session_id = work.id
                self.created_at = (
                    datetime.fromisoformat(work.created_at)
                    .astimezone()
                    .strftime("%Y-%m-%d %H:%M:%S")
                )
                self.source = work.source
                self.origin = self.origin.resolve() if self.origin else self.source
                self.output = work.destination
                self.config = work.config
                if not self.quick:
                    self.created.emit()
                    work._review_cache = self.cache
                    work.resume(progress=self.advance, prefetch=True)
                self.snapshot(work)
        except Exception as exc:
            logging.getLogger(__name__).debug("Archive operation failed", exc_info=True)
            self.error = exc.with_traceback(None)


class Archive(QWidget):
    def __init__(self, settings=None, config=None):
        super().__init__()
        self.settings = settings or desktop_settings()
        folder = self.settings.value("model_dir", "")
        self.defaults_config = config or ProcessorConfig(
            model_dir=folder if isinstance(folder, str) and Path(folder).is_absolute() else None
        )
        self.lang = t = Language(self.settings.value("language") == "en")
        self.dark = self.dark_mode()
        QApplication.styleHints().colorSchemeChanged.connect(self.follow_system)
        try:
            self.history = json.loads(self.settings.value("recent", "[]"))
            self.history = [
                r
                for r in self.history
                if isinstance(r, dict)
                and all(isinstance(r.get(k), str) for k in ("path", "source", "stats"))
            ]
        except (ValueError, TypeError):
            self.history = []
        self.batch = None
        self.setWindowTitle("ContentsOnly · Archive")
        self.resize(QSize(1360, 840).boundedTo(self.screen().availableGeometry().size()))
        if self.settings.contains("geometry"):
            from PySide6.QtCore import QByteArray
            geometry = self.settings.value("geometry")
            if isinstance(geometry, QByteArray):
                self.restoreGeometry(geometry)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        rail = QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(78)
        tools = QVBoxLayout(rail)
        tools.setContentsMargins(14, 22, 14, 24)
        tools.setSpacing(16)
        root.addWidget(rail)
        self.mark = QLabel()
        self.mark.setAlignment(Qt.AlignCenter)
        tools.addWidget(self.mark)
        tools.addSpacing(20)
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        home = QWidget()
        self.pages.addWidget(home)
        self.editor = Editor(self.home, t, self.settings)
        self.pages.addWidget(self.editor)
        self.writer = None
        self.editor.bulk_requested.connect(self.save_queue)
        self.editor.reopen_requested.connect(self.reopen)
        self.summary_pending = False
        self.editor.confirmed.connect(self.confirmed)
        self.editor.loader.finished.connect(self.ready)

        def tool(icon, fn, ru, en):
            w = button(tools, icon, fn, "tool")
            w.installEventFilter(self)
            return t.bind(w, ru, en, True)

        tool("⌂", self.home, "Мои сессии", "My sessions")
        self.browse = tool(
            "▦", self.editor.choose, "Просмотр папки без записи", "Read-only folder preview"
        )
        tools.addStretch()
        self.prefs = tool("⚙", self.preferences, "Настройки", "Settings")
        self.toggle = tool("", self.theme, "Сменить тему", "Switch theme")
        self.locale = tool("", self.switch, "Переключить язык", "Switch language")
        body = QVBoxLayout(home)
        body.setContentsMargins(48, 38, 48, 38)
        body.setSpacing(24)
        self.options = QWidget()
        body.addWidget(self.options)
        header = QHBoxLayout(self.options)
        t.bind(label(header, "", "title"), "Мои сессии", "My sessions")
        header.addStretch()
        self.queue_btn = button(header, "", self.open_batches)
        self.batches = BatchQueue(self, Batch)
        t.bind(button(header, "", self.editor.choose), "Просмотр папки", "Browse folder")
        t.bind(button(header, "", self.create, "primary"), "+  Новая обработка", "+  New batch")
        card = QWidget()
        card.setObjectName("card")
        body.addWidget(card, 4)
        hero = QHBoxLayout(card)
        hero.setContentsMargins(24, 22, 32, 22)
        hero.setSpacing(32)
        self.cover = QLabel()
        self.cover.setAlignment(Qt.AlignCenter)
        self.cover.setObjectName("cover")
        self.cover.setFixedWidth(300)
        self.cover.setMinimumHeight(174)
        hero.addWidget(self.cover)
        info = QVBoxLayout()
        hero.addLayout(info, 1)
        self.kicker = label(info, "", "accent")
        self.heading = label(info, "", "heading")
        self.description = label(info)
        self.folder_info = label(info, "", "muted")
        self.folder_info.hide()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        info.addWidget(self.bar)
        self.bar.hide()
        self.summary = label(info, "", "muted")
        self.details = t.bind(
            button(info, "", self.show_details, "link"), "Показать подробности", "Show details"
        )
        self.details.hide()
        self.stop = t.bind(
            button(info, "", self.cancel), "Остановить после снимка", "Stop after current image"
        )
        self.stop.hide()
        actions = QHBoxLayout()
        info.addLayout(actions)
        self.gallery_btn = t.bind(button(actions, "", self.gallery), "Галерея", "Gallery")
        self.review = button(actions, "", self.show_review, "primary")
        self.zip_btn = t.bind(
            button(actions, "", self.create_zip), "Создать архив .zip", "Create .zip archive"
        )
        actions.addStretch()
        self.tools = QWidget()
        info.addWidget(self.tools)
        secondary = QHBoxLayout(self.tools)
        secondary.setContentsMargins(0, 0, 0, 0)
        self.saved_btn = t.bind(
            button(secondary, "", self.show_saved, "link"), "Подтверждённые", "Confirmed"
        )
        t.bind(
            button(secondary, "", self.refresh, "link"),
            "Сверить и продолжить",
            "Refresh and resume",
        )
        secondary.addStretch()
        self.review.hide()
        self.zip_btn.hide()
        self.tools.hide()
        self.gallery_btn.hide()
        self.folder_info.hide()
        self.resume_btn = button(info, "", self.latest, "primary")
        info.setAlignment(self.resume_btn, Qt.AlignLeft)
        bottom = QHBoxLayout()
        body.addLayout(bottom, 5)
        bottom.setSpacing(28)
        left = QVBoxLayout()
        bottom.addLayout(left, 5)
        row = QHBoxLayout()
        left.addLayout(row)
        t.bind(label(row, "", "heading"), "Недавние сессии", "Recent sessions")
        self.empty = t.bind(
            label(left, "", "muted"),
            "Здесь появятся последние открытые сессии.",
            "Recently opened sessions will appear here.",
        )
        self.list = QListWidget()
        self.list.setIconSize(QSize(84, 56))
        self.list.setAlternatingRowColors(False)
        self.list.itemActivated.connect(
            lambda item: self.resume(self.history[self.list.row(item)]["path"])
        )
        left.addWidget(self.list)
        actions = QHBoxLayout()
        left.addLayout(actions)
        self.open_recent = t.bind(
            button(actions, "", self.selected), "Открыть выбранную", "Open selected"
        )
        self.forget = button(actions, "", self.remove)
        self.list.currentRowChanged.connect(self.removal_label)
        self.defaults = QWidget()
        self.defaults.setObjectName("card")
        bottom.addWidget(self.defaults, 3)
        opts = QVBoxLayout(self.defaults)
        opts.setContentsMargins(24, 20, 24, 20)
        t.bind(label(opts, "", "heading"), "Новые сессии", "New sessions")
        self.model = QComboBox()
        self.model.addItem("", "auto")
        for key, m in Processor.from_config(self.defaults_config).available_detectors().items():
            self.model.addItem(m.name if key != "heuristics" else "OpenCV", key)
        if config and self.model.findData(config.model) < 0:
            self.model.addItem(config.model, config.model)
        self.model.setCurrentIndex(
            max(
                0,
                self.model.findData(
                    config.model if config else self.settings.value("model", "auto")
                ),
            )
        )
        self.model.currentIndexChanged.connect(
            lambda: self.settings.setValue("model", self.model.currentData())
        )
        self.quality = QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setButtonSymbols(QSpinBox.NoButtons)
        self.quality.setSuffix(" %")
        self.quality.setValue(
            config.jpeg_quality if config else number(self.settings, "quality", 95, 1, 100)
        )
        self.quality.valueChanged.connect(lambda n: self.settings.setValue("quality", n))
        self.quality.valueChanged.connect(self.quality_hint)
        self.quality_hint()
        for ru, en, w in [
            ("Детектор", "Detector", self.model),
            ("Качество JPEG", "JPEG quality", self.quality),
        ]:
            t.bind(label(opts, "", "muted"), ru, en)
            opts.addWidget(w)
        t.bind(
            label(opts, "", "muted"),
            f"{self.defaults_config.device.upper()}   ·   Защита оригиналов включена",
            f"{self.defaults_config.device.upper()}   ·   Original files protected",
        )
        self.apply_theme()
        self.translate()
        QShortcut(
            "F11",
            self,
            activated=lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen(),
        )

    def eventFilter(self, obj, event):
        # Explain unavailable actions too, e.g. review before a batch has run.
        if event.type() == QEvent.Enter:
            QToolTip.showText(
                obj.mapToGlobal(QPoint(obj.width() + 4, obj.height() // 2)), obj.toolTip(), obj
            )
        elif event.type() in (QEvent.Leave, QEvent.MouseButtonPress, QEvent.Hide):
            QToolTip.hideText()
        return super().eventFilter(obj, event)

    @property
    def output_suffix(self):
        value = self.settings.value("suffix", "_cropped")
        return value if isinstance(value, str) and valid_suffix(value) else "_cropped"

    def dark_mode(self):
        theme = self.settings.value("theme")
        if theme == "system":
            return QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
        return theme == "dark"

    def follow_system(self):
        if self.settings.value("theme") == "system":
            self.dark = self.dark_mode()
            self.apply_theme()

    def quality_hint(self):
        self.quality.setSuffix(" %  ⚠" if self.quality.value() < 60 else " %")
        self.quality.setToolTip(self.lang(
            "Низкое качество JPEG может сделать мелкий текст нечитаемым.",
            "Low JPEG quality can make small text difficult to read."
        ) if self.quality.value() < 60 else "")

    def preferences(self):
        if self.running() or self.editor.busy:
            return
        dialog = Preferences(self)
        try:
            if not dialog.exec():
                return
            self.defaults_config = replace(self.defaults_config, model_dir=dialog.folder.text() or None,
                                           pose_dir=None)
            self.model.blockSignals(True)
            self.model.clear()
            for i in range(dialog.model.count()):
                self.model.addItem(dialog.model.itemText(i), dialog.model.itemData(i))
            self.model.setCurrentIndex(dialog.model.currentIndex())
            self.model.blockSignals(False)
            self.quality.setValue(dialog.quality.value())
            if self.lang.en != bool(dialog.language.currentIndex()):
                self.lang.switch()
            self.dark = self.dark_mode()
            self.apply_theme()
            self.translate()
        finally:
            dialog.deleteLater()

    def switch(self):
        self.lang.switch()
        self.settings.setValue("language", "en" if self.lang.en else "ru")
        self.translate()

    def translate(self):
        t = self.lang
        self.locale.setText(t("RU", "EN"))
        self.model.setItemText(0, t("Автовыбор", "Automatic"))
        self.batches.translate()
        self.editor.apply_preferences()
        self.quality_hint()
        self.editor.translate()
        self.refresh_history()
        if self.writer:
            self.write_progress(self.bar.value(), self.bar.maximum())
        elif self.running():
            self.kicker.setText(t("ОБРАБОТКА", "PROCESSING"))
        elif self.batch:
            self.render()
        else:
            self.welcome()

    def cover_image(self, path=None):
        pix = thumbnail(path, 300, 194) if path else self.mark.pixmap()
        self.cover.setPixmap(pix if not pix.isNull() else self.mark.pixmap())

    def welcome(self):
        t = self.lang
        self.resume_btn.show()
        self.summary.clear()
        if self.history:
            record = self.history[0]
            self.kicker.setText(t("ПОСЛЕДНЯЯ СЕССИЯ", "LAST SESSION"))
            self.heading.setText(Path(record["source"]).name)
            self.description.setText(
                record["stats"] or t("Откройте для продолжения", "Open to resume")
            )
            self.resume_btn.setText(t("→   Открыть сессию", "→   Open session"))
            self.cover_image(record.get("image"))
        else:
            self.cover_image()
            self.kicker.setText("CONTENTSONLY   /   ARCHIVE")
            self.heading.setText(t("Начало работы", "Getting started"))
            self.description.setText(
                t(
                    "Создайте сессию для обработки или откройте папку без записи файлов.",
                    "Start a batch or browse a folder without writing files.",
                )
            )
            self.resume_btn.setText(
                t("→   Выбрать папку или ZIP", "→   Select a folder or ZIP")
            )

    def latest(self):
        if self.history:
            for row in self.history:
                if not self.batches.active or row["path"] != str(self.batches.active.path):
                    self.resume(row["path"])
                    break
        else:
            self.create()

    def selected(self):
        if self.list.currentRow() >= 0:
            self.resume(self.history[self.list.currentRow()]["path"])

    def removal_label(self, index):
        if 0 <= index < len(self.history):
            if managed(Path(self.history[index]["path"])):
                self.forget.setText(self.lang("Удалить сессию", "Delete session"))
            else:
                self.forget.setText(self.lang("Убрать из списка", "Remove from list"))

    def remove(self):
        i = self.list.currentRow()
        if i < 0 or self.running() or self.editor.busy:
            return
        row = self.history[i]
        path = Path(row["path"])
        t = self.lang
        if self.batches.active and path == self.batches.active.path:
            return
        if managed(path):
            if not approve(
                self,
                t("Удалить сессию?", "Delete session?"),
                self.list.currentItem().toolTip()
                + "\n\n"
                + t(
                    "Прогресс проверки и черновики будут удалены. Оригиналы, результаты и архивы останутся на диске.",
                    "Review progress and drafts will be deleted. Originals, results and archives will stay on disk.",
                ),
                t("Удалить", "Delete"),
            ):
                return
            try:
                identity = row.get("identity")
                if path.with_suffix(".input").is_dir():
                    def remove_copies(progress):
                        delete_session(path, identity, progress=progress)

                    title = t("Проверка распакованных файлов", "Checking extracted files")
                    error = SessionProgress(self, title, path, None, remove_copies).run()
                    if isinstance(error, InterruptedError):
                        return
                    if error:
                        t.warn(self, error)
                        return
                    session_id = identity[0]
                else:
                    session_id = delete_session(path, identity)
            except (OSError, ValueError) as exc:
                t.warn(self, exc)
                return
            self.settings.remove(f"review/{session_id}")
        identity = row.get("identity")
        if isinstance(identity, list) and len(identity) == 3:
            self.editor.forget_session(identity[0])
        self.history.remove(row)
        if self.batch and self.batch.path == path:
            self.batch = None
            self.review.hide()
            self.tools.hide()
            self.gallery_btn.hide()
            self.zip_btn.hide()
            self.folder_info.hide()
            self.details.hide()
            self.heading.setToolTip("")
            self.description.setToolTip("")
            self.summary.setToolTip("")
            self.ready()
        self.refresh_history()
        self.settings.sync()
        if not self.batch:
            self.welcome()

    def refresh_history(self):
        index = self.list.currentRow()
        self.list.clear()
        self.settings.setValue("recent", json.dumps(self.history))
        for row in self.history:
            name = Path(row["source"]).name
            identity = row.get("identity")
            output = identity[2] if isinstance(identity, list) and len(identity) == 3 else ""
            stamp = row.get("created", "")
            caption = f"{name}     {row['stats']}   {stamp}".rstrip()
            if output:
                caption += f"\n→ {Path(output).name}"
            item = QListWidgetItem(caption)
            item.setToolTip(
                (row["source"] + (f"\n→ {output}" if output else "") + f"\n{stamp}").rstrip()
            )
            if row.get("image"):
                item.setIcon(QIcon(thumbnail(row["image"], 84, 56)))
            if self.batches.active and row["path"] == str(self.batches.active.path):
                item.setFlags(Qt.NoItemFlags)
            self.list.addItem(item)
        if self.history:
            self.list.setCurrentRow(max(0, min(index, len(self.history) - 1)))
        self.empty.setVisible(not self.history)
        self.open_recent.setVisible(bool(self.history))
        self.forget.setVisible(bool(self.history))

    def started(self):
        self.kicker.setText(self.lang("ОБРАБОТКА", "PROCESSING"))
        self.heading.setText(self.batch.origin.name)
        self.remember(initial=True)

    def remember(self, initial=False, background=None):
        batch = background or self.batch
        row = {"path": str(batch.path), "source": str(batch.origin), "stats": ""}
        previous = next((x for x in self.history if x["path"] == row["path"]), None)
        if previous:
            row = previous.copy()
        row["created"] = batch.created_at
        row["identity"] = [batch.session_id, str(batch.source), str(batch.output)]
        if not initial and batch.report and not batch.error:
            report = batch.report
            saved = report.saved
            row["stats"] = f"{saved} / {len(report.items)}"
            if report.items:
                row["image"] = str(report.items[0].source)
        self.history = [row] + [x for x in self.history if x["path"] != row["path"]]
        self.refresh_history()
        self.list.setCurrentRow(0)
        if initial:
            self.settings.sync()

    def enable(self, enabled):
        for w in (
            self.prefs,
            self.tools,
            self.options,
            self.open_recent,
            self.forget,
            self.list,
            self.defaults,
            self.browse,
            self.resume_btn,
        ):
            w.setEnabled(enabled)
        self.gallery_btn.setEnabled(enabled)
        self.review.setEnabled(enabled)
        self.zip_btn.setEnabled(enabled and self.can_export())

    def confirmed(self):
        # The decision is durable. Refresh the full report only when it becomes visible.
        self.summary_pending = True
        self.review.setText(self.lang("Продолжить проверку", "Continue review"))

    def home(self):
        self.pages.setCurrentIndex(0)
        self.editor.cancel_thumbnails()
        self.editor.loader.discard()
        if self.summary_pending:
            self.update_queue()
            self.auto_export()
        self.ready()

    def ready(self):
        self.enable(not self.editor.busy and not self.running())

    def running(self):
        return self.writer is not None or (self.batch is not None and self.batch.isRunning())

    def open_batches(self):
        self.batches.show()
        self.batches.raise_()
        self.batches.activateWindow()

    def create(self):
        dialog = NewSession(self, self.lang)
        choice = dialog.exec()
        if choice == NewSession.RESUME:
            self.resume(dialog.resume_path)
        elif choice:
            try:
                path = new_session_path()
            except OSError as exc:
                self.lang.warn(self, exc)
                return
            self.start(path, dialog.paths)

    def resume(self, path):
        if self.batches.active and Path(path) == self.batches.active.path:
            self.open_batches()
            return
        t = self.lang
        try:
            with Session(path) as work:
                expected = work.id, work.source, work.destination
                config = work.config
        except Exception as exc:
            logging.getLogger(__name__).exception("Opening session failed")
            t.warn(self, exc)
            return
        if any(
            row.get("identity") == [work.id, str(work.source), str(work.destination)]
            and row["path"] == str(path)
            for row in self.history
        ):
            self.start(Path(path), expected=expected, quick=True)
            return
        if managed(Path(path)):
            t.warn(self, "replaced")
            return
        dialog = QMessageBox(self)
        dialog.setTextFormat(Qt.PlainText)
        dialog.setWindowTitle(t("Открыть сессию?", "Open session?"))
        dialog.setText(
            t("Исходники", "Source")
            + f"  {expected[1]}\n"
            + t("Результаты", "Output")
            + f"  {expected[2]}\n{config.model}  ·  JPEG {config.jpeg_quality}%\n\n"
            + t(
                "Открывайте только доверенные сессии.",
                "Only open trusted sessions.",
            )
        )
        yes = dialog.addButton(t("Открыть", "Open"), QMessageBox.AcceptRole)
        dialog.addButton(t("Отмена", "Cancel"), QMessageBox.RejectRole)
        dialog.exec()
        if dialog.clickedButton() == yes:
            self.start(Path(path), expected=expected, quick=True)

    def refresh(self):
        b = self.batch
        self.start(b.path, expected=(b.session_id, b.source, b.output))

    def batch_config(self):
        model = self.model.currentData()
        return replace(
            self.defaults_config,
            model=model,
            jpeg_quality=self.quality.value(),
            strict=self.defaults_config.strict and model != "auto",
            device="cpu" if model == "heuristics" else self.defaults_config.device,
        )

    def start(self, path, folders=None, expected=None, quick=False):
        if self.running() or self.editor.busy:
            return
        self.summary_pending = False
        self.editor.release_images()
        self.editor.cache = None
        self.editor.queue.clear()
        self.editor.pending = []
        self.enable(False)
        self.review.hide()
        self.zip_btn.hide()
        self.tools.hide()
        self.gallery_btn.hide()
        self.folder_info.hide()
        self.resume_btn.hide()
        self.details.hide()
        self.stop.show()
        self.stop.setEnabled(True)
        source = folders[0] if folders else expected[1] if expected else None
        if not folders:
            source = next((Path(r["source"]) for r in self.history if r["path"] == str(path)), source)
        self.heading.setText(source.name if source else self.lang("Сессия", "Session"))
        self.heading.setToolTip(str(source) if source else "")
        self.description.setToolTip("")
        self.kicker.setText(self.lang("ОБРАБОТКА", "PROCESSING"))
        self.description.setText(self.lang("Проверка файлов…", "Checking files…"))
        self.summary.clear()
        self.summary.setToolTip("")
        self.cover_image()
        self.bar.reset()
        self.bar.setRange(0, 0)
        self.bar.show()
        config = self.batch_config()
        previous = self.batch
        self.batch = Batch(path, folders, expected, config)
        self.batch.cache.remaining = number(self.settings, "cache", 192, 0, 1024) * 1024**2
        if quick and previous and previous.report and previous.path == path and expected == (
            previous.session_id, previous.source, previous.output
        ):
            self.batch.cache = previous.cache
        self.batch.origin = source
        if folders and archive_zip.is_zip(source):
            self.kicker.setText(self.lang("РАСПАКОВКА ZIP", "EXTRACTING ZIP"))
        self.batch.quick = quick
        if quick:
            self.stop.hide()
            self.bar.hide()
            self.description.setText(self.lang("Открытие сессии…", "Opening session…"))
        self.batch.progress.connect(self.progress)
        self.batch.created.connect(self.started)
        self.batch.finished.connect(self.finished)
        self.batch.start()

    def cancel(self):
        self.stop.setEnabled(False)
        if self.writer:
            self.writer.requestInterruption()
        else:
            self.batch.requestInterruption()

    def progress(self, current, total, name):
        self.bar.setRange(0, total)
        self.bar.setValue(current)
        self.description.setText(f"{current} / {total}     {name}")

    def finished(self):
        self.stop.hide()
        self.bar.hide()
        b = self.batch
        if not b.error:
            self.editor.source_name = b.origin.name
            self.editor.cache = b.cache
            self.editor.set_queue(b.path, b.session_id, b.report.review, b.rows)
            self.remember()
            self.cover_image(self.history[0].get("image"))
        self.render()
        self.ready()

    def save_queue(self, plan):
        b = self.batch
        self.completed = []

        def save(session, progress):
            session._review_cache = b.cache
            for path, file_id, bounds, key in plan:
                session.confirm(file_id, bounds)
                self.completed.append((path, key))
                progress(len(self.completed), len(plan))

        self.writer = Worker(b.path, b.session_id, save)
        self.writer.advanced.connect(self.write_progress)
        self.writer.finished.connect(self.written)
        self.home()
        self.stop.show()
        self.stop.setEnabled(True)
        self.bar.show()
        self.write_progress(0, len(plan))
        self.writer.start()

    def write_progress(self, current, total):
        self.bar.setRange(0, total)
        self.bar.setValue(current)
        self.description.setText(self.lang("Сохранение", "Saving") + f"  {current} / {total}")

    def written(self):
        error = self.writer.error
        self.writer.wait()
        self.writer = None
        self.bar.hide()
        self.stop.hide()
        for path, key in self.completed:
            self.settings.remove(key)
            pair = self.editor.queue.pop(path, None)
            if pair:
                self.settings.remove(self.editor.prefix + "deferred/" + pair[1]["id"])
        del self.editor.pending[: len(self.completed)]
        self.update_queue()
        self.ready()
        if not error:
            self.auto_export()
        if error and not isinstance(error, InterruptedError):
            self.lang.warn(self, error)

    def update_queue(self, *, rebuild=False):
        try:
            with Session(self.batch.path) as work:
                if work.id != self.batch.session_id:
                    raise ValueError("replaced")
                self.batch.snapshot(work)
                if rebuild:
                    b = self.batch
                    self.editor.set_queue(b.path, b.session_id, b.report.review, b.rows)
                self.summary_pending = False
        except Exception as exc:
            logging.getLogger(__name__).debug("Session refresh failed", exc_info=True)
            self.lang.warn(self, exc)
            return
        self.remember()
        self.render()

    def render(self):
        t = self.lang
        b = self.batch
        if b.error:
            self.kicker.setText(t("ОСТАНОВЛЕНО", "STOPPED"))
            self.description.setText(t.message(b.error))
            self.description.setToolTip("")
            self.summary.clear()
            return
        r = b.report
        if r is None:
            return
        self.kicker.setText(t("ТЕКУЩАЯ СЕССИЯ", "CURRENT SESSION"))
        self.heading.setText(b.origin.name)
        self.heading.setToolTip(str(b.origin))
        count = len(self.editor.queue)
        saved = r.saved
        self.description.setText(
            t(
                f"{saved} из {len(r.items)} сохранено   ·   {count} на проверке",
                f"{saved} of {len(r.items)} saved   ·   {count} to review",
            )
        )
        details = [
            f"{i.source.name} — {t.message(i.action.value)}"
            + (
                " · " + t.message(i.diagnostics[-1].message)
                if i.diagnostics and i.diagnostics[-1].message
                else ""
            )
            for i in r.items
            if i.action.value in ("conflict", "failed", "skipped")
        ]
        models = ", ".join(sorted({i.model for i in r.items if i.model})) or "—"
        models += f"   ·   JPEG {b.config.jpeg_quality}%" + (" ⚠" if b.config.jpeg_quality < 60 else "")
        switches = {t.message(d.code) for i in r.items for d in i.fallbacks}
        self.summary.setText(
            models
            + "   ·   "
            + t(
                f"Ошибок: {r.failed}   ·   Пропусков и конфликтов: {len(details) - r.failed}",
                f"Errors: {r.failed}   ·   Skips and conflicts: {len(details) - r.failed}",
            )
            + (
                "\n" + t("Резервный детектор: ", "Fallback: ") + ", ".join(sorted(switches))
                if switches
                else ""
            )
        )
        self.summary.setToolTip("\n".join(details[:50]))
        self.details.setVisible(bool(details or switches))
        self.details_text = "\n".join(
            details
            + [f"{i.source.name} — {t.message(d.code)}" for i in r.items for d in i.fallbacks]
        )
        started = any(row["decision"] for row in b.rows.values())
        self.review.setText(
            t("Продолжить проверку", "Continue review")
            if started
            else t("Начать проверку", "Start review")
        )
        self.gallery_btn.setVisible(bool(r.items))
        self.tools.show()
        self.saved_btn.setVisible(
            any(item.output and b.rows[item.source.name]["decision"] for item in r.items)
        )
        self.folder_info.show()
        self.folder_info.setToolTip(str(b.output))
        self.folder_info.setText(
            t("Папка назначения", "Destination") + f"  {b.output}\n" + self.totals()
        )
        self.zip_btn.setVisible(bool(r.items))
        self.zip_btn.setEnabled(self.can_export())
        self.review.setVisible(bool(count))

    def gallery(self):
        if self.running() or self.editor.busy or not self.batch or not self.batch.report or not self.batch.report.items:
            return
        dialog = Gallery(self)
        try:
            if dialog.exec():
                self.gallery_action(dialog.action, dialog.selection)
        finally:
            dialog.deleteLater()

    def gallery_action(self, action, items):
        b, e, t = self.batch, self.editor, self.lang
        if action == "export":
            self.create_zip(selection=items)
            return
        if action == "open":
            item = items[0]
            row = b.rows[item.source.name]
            if item.status == Status.NEEDS_REVIEW:
                self.settings.setValue(e.prefix + "current", row["id"])
                self.show_review()
            elif not item.output:
                self.reopen(row["id"])
            else:
                saved = {i.source: (i, b.rows[i.source.name]) for i in b.report.items if i.output}
                self.pages.setCurrentWidget(e)
                e.view_saved(saved, list(saved).index(item.source))
            return
        title = {
            "confirm": t("Подтвердить выбранные рамки?", "Confirm selected frames?"),
            "full": t("Сохранить полные кадры?", "Save full frames?"),
            "review": t("Вернуть на проверку?", "Return to review?"),
        }[action]
        message = t("Выбрано снимков", "Selected images") + f"  {len(items)}\n"
        if action == "confirm":
            message += t("Будут применены черновики или предложения модели. Возможна потеря полей.",
                         "Drafts or proposed crops will be saved. Margins may be lost.")
        else:
            message += t("Готовые результаты переместятся в резервную папку.",
                         "Existing results will be moved to a backup folder.")
        if not approve(self, title, message, t("Продолжить", "Continue")):
            return
        plan = []
        try:
            for item in items:
                row = b.rows[item.source.name]
                bounds = None
                if action == "confirm":
                    w, h = item.source_size
                    bounds = e.read_draft(e.draft_key(row), item.bounds, w, h)
                    if bounds == (0, 0, w, h):
                        bounds = None
                plan.append((item, row, bounds))
        except ValueError as exc:
            t.warn(self, exc)
            return
        completed = []

        def apply(session, progress):
            if session.snapshot() != b.report:
                raise ValueError("Decision changed")
            session._review_cache = b.cache
            for index, (item, row, bounds) in enumerate(plan, 1):
                if item.status != Status.NEEDS_REVIEW:
                    session.reopen(row["id"], row["output_sha256"])
                if action != "review":
                    session.confirm(row["id"], bounds)
                completed.append(row)
                progress(index, len(plan))

        error = SessionProgress(self, title, b.path, b.session_id, apply).run()
        for row in completed:
            key = e.draft_key(row)
            self.settings.remove(e.prefix + "deferred/" + row["id"])
            if action == "review" and row["record"]["bounds"]:
                self.settings.setValue(key, json.dumps(row["record"]["bounds"]))
            else:
                self.settings.remove(key)
        self.update_queue(rebuild=True)
        if not error:
            self.auto_export()
        if error and not isinstance(error, InterruptedError):
            t.warn(self, error)

    def show_saved(self):
        b = self.batch
        saved = {
            item.source: (item, b.rows[item.source.name])
            for item in b.report.items
            if item.output and b.rows[item.source.name]["decision"]
        }
        if saved:
            self.pages.setCurrentWidget(self.editor)
            self.editor.view_saved(saved)

    def reopen(self, file_id):
        b = self.batch
        t = self.lang
        row = next(r for r in b.rows.values() if r["id"] == file_id)
        if not approve(
            self,
            t("Вернуть на проверку?", "Return to review?"),
            row["name"]
            + "\n"
            + t(
                "Результат будет перемещён в резервную папку. Рамку можно исправить и подтвердить заново.",
                "The saved file will move to a backup folder. Edit the frame and confirm again.",
            ),
            t("Вернуть на проверку", "Return to review"),
        ):
            return
        try:
            with Session(b.path) as session:
                if session.id != b.session_id:
                    raise ValueError("replaced")
                item = session.reopen(file_id, row["output_sha256"])
                b.snapshot(session)
        except Exception as exc:
            logging.getLogger(__name__).debug("Reopening decision failed", exc_info=True)
            t.warn(self, exc)
            return
        e = self.editor
        e.queue[item.source] = (item, b.rows[item.source.name])
        e.pending = [item.source] + [path for path in (e.pending or e.queue) if path != item.source]
        bounds = row["record"]["bounds"] or item.bounds
        if self.pages.currentWidget() == e and e.saved_items and e.files[e.index] == item.source and e.canvas.bounds:
            bounds = e.canvas.bounds
        self.settings.setValue(e.draft_key(row), json.dumps(bounds))
        self.settings.setValue(e.prefix + "current", file_id)
        self.remember()
        self.render()
        self.show_review()

    def totals(self, *, archive=False, size=None, selection=None):
        t = self.lang
        entries = [
            item
            for item in (self.batch.report.items if selection is None else selection)
            if item.output or (archive and item.action.value in ("withheld", "skipped"))
        ]
        crops = sum(item.status == Status.CROPPED for item in entries)
        originals = len(entries) - crops
        if size is None:
            try:
                size = sum((item.output or item.source).stat().st_size for item in entries)
            except OSError:
                return t(
                    "Файл недоступен. Выполните сверку.", "File unavailable. Refresh the session."
                )
        return (
            t(
                f"Обрезано: {crops}  ·  Оригиналов: {originals}",
                f"Cropped: {crops}  ·  Originals: {originals}",
            )
            + f"  ·  {size / 1048576:.2f} MiB"
        )

    def can_export(self):
        return bool(self.batch and self.batch.report) and not any(
            item.action.value in ("failed", "conflict") for item in self.batch.report.items
        )

    def auto_export(self):
        if (self.settings.value("auto_zip", False, type=bool) and not self.editor.queue
                and self.can_export() and not self.summary_pending
                and all(i.output or i.status == Status.UNCHANGED for i in self.batch.report.items)):
            self.create_zip(automatic=True)

    def create_zip(self, *, selection=None, automatic=False):
        t = self.lang
        batch = self.batch
        title = self.zip_btn.text()
        entries = batch.report.items if selection is None else selection
        ids = None if selection is None else {batch.rows[i.source.name]["id"] for i in entries}
        pending = any(i.status in (Status.NOT_FOUND, Status.NEEDS_REVIEW) for i in entries)
        preview = t("Оценка для ZIP", "ZIP estimate") + "  ·  " + self.totals(archive=True, selection=selection)
        if pending:
            preview += "\n\n" + t(
                "Непроверенные файлы будут добавлены в архив в исходном виде.",
                "Unreviewed files will be included in their original form.",
            )
        target = batch.output.parent / (batch.output.name + ".zip")
        if automatic:
            if pending:
                return
            base = target.stem
            index = 1
            while target.exists() or target.is_symlink():
                index += 1
                target = target.with_name(f"{base}_{index}.zip")
        else:
            if not approve(self, title, preview, t("Продолжить", "Continue")):
                return
            name, _ = QFileDialog.getSaveFileName(
                self, title, str(target), "ZIP (*.zip)",
                options=PICKER_OPTIONS | QFileDialog.DontConfirmOverwrite,
            )
            if not name:
                return
            target = Path(name if name.lower().endswith(".zip") else name + ".zip")

        def export(session, progress):
            if session.snapshot() != batch.report:
                raise ValueError("Decision changed")
            session.export_zip(target, include_originals=pending, progress=progress, file_ids=ids)

        error = SessionProgress(self, title, batch.path, batch.session_id, export).run()
        if error is None:
            QMessageBox.information(
                self,
                title,
                t("Архив создан.", "Archive created.")
                + "\n"
                + str(target)
                + "\n"
                + self.totals(archive=True, selection=selection, size=target.stat().st_size),
            )
        elif not isinstance(error, InterruptedError):
            t.warn(self, error)

    def show_details(self):
        from PySide6.QtWidgets import QDialog, QPlainTextEdit

        dialog = QDialog(self)
        dialog.setWindowTitle(self.lang("Подробности обработки", "Batch details"))
        dialog.resize(640, 420)
        layout = QVBoxLayout(dialog)
        content = QPlainTextEdit(self.details_text)
        content.setReadOnly(True)
        layout.addWidget(content)
        button(layout, self.lang("Закрыть", "Close"), dialog.accept)
        dialog.exec()

    def show_review(self):
        if not self.editor.queue or self.editor.busy or self.running():
            return
        self.pages.setCurrentWidget(self.editor)
        self.editor.review()

    def closeEvent(self, event):
        if self.batches.active or self.batches.pending:
            t = self.lang
            if not approve(self, t("Остановить очередь?", "Stop the queue?"),
                           t("Ожидающие задания будут удалены. Начатые сессии останутся.",
                             "Waiting jobs will be discarded. Started sessions will remain."),
                           t("Остановить", "Stop")):
                event.ignore()
                return
            self.batches.cancel_waiting()
            if self.batches.active:
                self.batches.active.requestInterruption()
                event.ignore()
                self.open_batches()
                return
        if self.running():
            self.cancel()
            event.ignore()
            self.description.setText(
                self.lang(
                    "Остановка… Закройте окно после завершения.",
                    "Stopping… Close this window when finished.",
                )
            )
            return
        self.batches.hide()
        if not self.isFullScreen():
            self.settings.setValue("geometry", self.saveGeometry())
        self.settings.sync()
        self.editor.loader.wait()
        self.editor.stop_previews()
        super().closeEvent(event)

    def theme(self):
        self.dark = not self.dark
        self.settings.setValue("theme", "dark" if self.dark else "light")
        self.apply_theme()

    def apply_theme(self):
        bg, panel, fg, muted, accent, ink, edge = (
            (
                "#19231f",
                "#23312c",
                "#f9f3e7",
                "#bdcbc0",
                "#9edab8",
                "#16362b",
                "#384a40",
            )
            if self.dark
            else (
                "#f2eee5",
                "#fffdf7",
                "#253d35",
                "#646c61",
                "#175845",
                "#ffffff",
                "#dcdacf",
            )
        )
        pix = logo(accent, ink)
        self.mark.setPixmap(pix.scaled(44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.setWindowIcon(QIcon(pix))
        if not self.batch and not self.history:
            self.cover_image()
        self.toggle.setText("☼" if self.dark else "☾")
        compact = self.screen().availableGeometry().height() < 900
        font_size = 13 if compact else 15
        padding = 6 if compact else 10
        self.setStyleSheet(f"""
            Archive,QDialog,QMessageBox {{background:{bg}}}
            QWidget {{color:{fg};font:{font_size}px 'Adwaita Sans','Segoe UI';}}
            #card,#rail,QComboBox,QSpinBox,QLineEdit,QComboBox QAbstractItemView {{background:{panel};border:1px solid {edge};border-radius:14px}}
            QFileDialog, QFileDialog QToolButton, QFileDialog QHeaderView::section,
            QFileDialog QMenu, QFileDialog QAbstractItemView, QPlainTextEdit {{
                background:{panel};color:{fg};alternate-background-color:{bg};
                selection-background-color:{accent};selection-color:{ink};
            }}
            QFileDialog QAbstractItemView::item:selected, QFileDialog QMenu::item:selected,
            QFileDialog QToolButton:hover {{background:{accent};color:{ink}}}
            QFileDialog QToolButton:disabled {{color:{muted}}}
            QFileDialog QLineEdit {{selection-background-color:{accent};selection-color:{ink}}}
            QToolTip {{color:{fg};background:{panel};border:1px solid {edge};padding:5px}}
            QTabWidget::pane,QPlainTextEdit {{background:{panel};border:1px solid {edge}}}
            QTabBar::tab {{background:{bg};padding:8px}}
            QTabBar::tab:selected {{color:{accent};background:{panel}}}
            #rail {{border-radius:0}}
            #cover {{background:{bg};border-radius:12px}}
            #title {{font:36px 'DejaVu Serif','Georgia'}}
            #heading {{font:22px 'DejaVu Serif','Georgia'}}
            #muted {{color:{muted};font-size:14px}}
            #accent {{color:{accent};font-size:13px;font-weight:600}}
            QPushButton,QLineEdit,QSpinBox,QComboBox {{background:{panel};padding:{padding}px;border:1px solid {edge};border-radius:9px}}
            QPushButton#link,QPushButton#tool {{background:transparent;border:1px solid transparent;color:{accent}}}
            QPushButton#tool {{font-size:23px;padding:8px}}
            QComboBox::drop-down {{border:0;width:24px}}
            QPushButton#link:checked {{background:{accent};color:{ink}}}
            QPushButton#primary,QProgressBar::chunk {{background:{accent};color:{ink};font-weight:600}}
            QPushButton:checked {{background:{accent};color:{ink}}}
            QPushButton:hover,QPushButton:focus,QLineEdit:focus {{border-color:{accent}}}
            QPushButton:disabled {{color:{muted};background:{edge}}}
            QListWidget,QGraphicsView {{background:transparent;border:0}}
            QListWidget::item {{padding:9px;border-bottom:1px solid {edge}}}
            QListWidget::item:selected {{background:{panel};color:{fg};border-radius:8px}}
            QProgressBar {{background:{edge};border:none;text-align:center}}
        """)


def main(session=None, config=None, profile=None, *, smoke=False) -> int:
    """Run the same Qt client from Python, the CLI and both native launchers."""
    from PySide6.QtGui import QImageReader

    if session:
        with Session(session) as work:
            expected = work.id, work.source, work.destination
    options = None
    if not session and not smoke:
        profiles = Profiles(config)
        if config or profile or profiles.defaults:
            options = profiles.resolve(profile)
    for name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/qt/" in os.getenv(name, "").replace("\\", "/"):
            os.environ.pop(name)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    win = Archive(config=options)
    win.show()
    if smoke:
        app.processEvents()
        formats = {bytes(fmt) for fmt in QImageReader.supportedImageFormats()}
        if not win.isVisible() or win.mark.pixmap().isNull() or not {b"jpeg", b"png"} <= formats:
            raise RuntimeError("Qt desktop resource check failed")
        win.close()
        win.settings.sync()
        return 0
    if session:
        win.start(Path(session).absolute(), expected=expected, quick=True)
    elif win.history and win.settings.value("restore", False, type=bool):
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, win.latest)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
