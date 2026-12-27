"""Sequential background batches independent of the active review session."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QLabel,
    QListView, QListWidget, QTreeView, QVBoxLayout,
)

from contentsonly.io.files import EXTENSIONS
from contentsonly.io.safe_output import images
from .archive_dialog import SourcePicker, free_output
from .archive_storage import new_session_path
from .archive_ui import button
from .archive_zip import is_zip


class BatchQueue(QDialog):
    """Keep waiting jobs in memory and persist every started session."""

    def __init__(self, window, factory):
        super().__init__(window)
        self.window = window
        self.factory = factory
        self.active = None
        self.pending = []
        self.paused = True
        self.lang = t = window.lang
        self.resize(820, 460)
        layout = QVBoxLayout(self)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(self.open_session)
        layout.addWidget(self.list)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.add = button(row, "", self.pick)
        self.remove = button(row, "", self.drop)
        self.start = button(row, "", self.begin, "primary")
        self.stop = button(row, "", self.pause)
        self.hide_btn = button(row, "", self.hide)
        self.translate()

    def translate(self):
        t = self.lang
        self.setWindowTitle(t("Очередь обработки", "Batch queue"))
        self.note.setText(t(
            "Для каждого дела создаётся сессия и отдельная папка рядом с источником. Двойной щелчок открывает готовое дело. "
            "Можно скрыть окно и проверять готовые дела. Ожидающие задания не сохраняются после выхода.",
            "Each source starts a new session with a separate output folder beside it. "
            "Double-click a completed batch to review it. Waiting jobs are lost on exit."
        ))
        self.add.setText(t("Добавить папки или ZIP", "Add folders or ZIPs"))
        self.remove.setText(t("Убрать", "Remove"))
        self.start.setText(t("Запустить", "Start"))
        self.stop.setText(t("Пауза после дела", "Pause after batch"))
        self.hide_btn.setText(t("Скрыть", "Hide"))
        self.update_controls()

    def update_controls(self):
        self.start.setEnabled(bool(self.pending) and self.paused)
        self.stop.setEnabled(not self.paused)
        self.window.queue_btn.setText(self.lang("Очередь", "Queue") + (
            f" ({len(self.pending) + int(bool(self.active))})" if self.pending or self.active else ""
        ))

    def open_session(self, item):
        path = item.data(Qt.UserRole)
        if path and Path(path).is_file() and not self.window.editor.busy and not self.window.running():
            self.window.home()
            self.window.resume(path)
            self.hide()

    def pick(self):
        picker = SourcePicker(self, self.lang, "")
        picker.setFileMode(QFileDialog.ExistingFiles)
        for view in picker.findChildren(QAbstractItemView):
            if isinstance(view, (QTreeView, QListView)) and view.objectName() in ("listView", "treeView"):
                view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        if picker.exec():
            paths = picker.selectedFiles()
            if picker.folder and not any(Path(p).is_dir() for p in paths):
                paths = [picker.folder]
            self.enqueue([Path(p) for p in paths])

    def enqueue(self, paths):
        config = self.window.batch_config()
        for source in paths:
            if source not in [job[0] for job in self.pending] and (
                not self.active or source != self.active.folders[0]
            ):
                self.list.addItem("○   " + source.name)
                item = self.list.item(self.list.count() - 1)
                item.setToolTip(str(source))
                self.pending.append((source, config, item))
        self.update_controls()

    def drop(self):
        item = self.list.currentItem()
        for index, job in enumerate(self.pending):
            if job[2] is item:
                self.pending.pop(index)
                self.list.takeItem(self.list.currentRow())
                break
        self.update_controls()

    def cancel_waiting(self):
        for _, _, item in self.pending:
            self.list.takeItem(self.list.row(item))
        self.pending.clear()
        self.pause()

    def pause(self):
        self.paused = True
        self.update_controls()

    def begin(self):
        self.paused = False
        self.update_controls()
        self.advance()

    def advance(self):
        if self.active or self.paused:
            return
        while self.pending:
            source, config, item = self.pending.pop(0)
            try:
                if not is_zip(source) and not images(source, EXTENSIONS):
                    raise ValueError("empty")
                reserved = {Path(row["identity"][2]) for row in self.window.history
                            if isinstance(row.get("identity"), list) and len(row["identity"]) == 3
                            and isinstance(row["identity"][2], str)}
                dest = free_output(source, reserved, self.window.output_suffix)
                path = new_session_path()
                dest.mkdir()
            except (OSError, ValueError, RuntimeError) as exc:
                item.setText(f"✗   {source.name}   ·   {self.lang.message(exc)}")
                continue
            self.current = item
            item.setToolTip(f"{source}\n→ {dest}")
            item.setText("●   " + source.name)
            self.active = self.factory(path, (source, dest), None, config)
            self.active.cache.remaining = 0
            self.active.created.connect(self.created)
            self.active.progress.connect(self.progress)
            self.active.finished.connect(self.finished_batch)
            self.active.start()
            self.update_controls()
            return
        self.pause()

    def created(self):
        self.window.remember(initial=True, background=self.active)

    def progress(self, current, total, name):
        self.current.setText(f"●   {self.active.origin.name}     {current} / {total}")

    def finished_batch(self):
        batch = self.active
        batch.wait()
        self.active = None
        if hasattr(batch, "session_id"):
            self.current.setData(Qt.UserRole, str(batch.path))
        if batch.error:
            self.window.refresh_history()
            self.current.setText(f"✗   {batch.origin.name}   ·   {self.lang.message(batch.error)}")
        else:
            report = batch.report
            self.window.remember(background=batch)
            if not self.window.batch:
                self.window.welcome()
            issues = sum(i.action.value in ("failed", "conflict") for i in report.items)
            self.current.setText(
                f"{'!' if issues else '✓'}   {batch.origin.name}   ·   {len(report.items)}   ·   "
                + self.lang(f"Проверить {len(report.review)}, ошибок {issues}",
                            f"Review {len(report.review)}, errors {issues}")
            )
        self.update_controls()
        self.advance()
