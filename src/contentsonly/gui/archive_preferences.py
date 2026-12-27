"""Desktop preferences for future jobs and offline model inspection."""

import json
from importlib.metadata import version
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from contentsonly import Processor
from contentsonly.inspection import inspect_models
from contentsonly.io.safe_output import publish
from .archive_storage import session_directory
from .archive_ui import PICKER_OPTIONS, button, thumbnail_image


def number(settings, key, default, low, high):
    try:
        value = int(settings.value(key, default))
        if low <= value <= high:
            return value
    except (ValueError, TypeError, OverflowError):
        pass
    return default


def valid_suffix(value):
    return bool(value.strip()) and len(value) <= 64 and not value.endswith((" ", ".")) and not any(
        c in '\\/:*?"<>|' or ord(c) < 32 for c in value
    )


class Preferences(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.lang = t = owner.lang
        settings = owner.settings
        self.setWindowTitle(t("Настройки", "Settings"))
        self.resize(690, 500)
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)

        def tab(title):
            page = QWidget()
            tabs.addTab(page, title)
            return QFormLayout(page)

        general = tab(t("Общие", "General"))
        self.language = QComboBox()
        self.language.addItems(["Русский", "English"])
        self.language.setCurrentIndex(int(t.en))
        general.addRow(t("Язык", "Language"), self.language)
        self.theme = QComboBox()
        self.theme.addItems([t("Светлая", "Light"), t("Тёмная", "Dark"), t("Системная", "System")])
        self.theme.setCurrentIndex(2 if settings.value("theme") == "system" else int(owner.dark))
        general.addRow(t("Тема", "Theme"), self.theme)
        self.restore = QCheckBox(t("Открывать последнюю сессию при запуске", "Open last session at startup"))
        self.restore.setChecked(settings.value("restore", False, type=bool))
        general.addRow(self.restore)
        self.cache = QSpinBox()
        self.cache.setRange(0, 1024)
        self.cache.setSuffix(" MiB")
        self.cache.setValue(number(settings, "cache", 192, 0, 1024))
        general.addRow(t("Кэш предложений", "Proposal cache"), self.cache)
        button_row = QHBoxLayout()
        button(button_row, t("Очистить кэш в памяти", "Clear memory cache"), self.clear_cache)
        general.addRow(button_row)
        self.storage = QLabel()
        general.addRow(self.storage)
        self.usage()

        jobs = tab(t("Новые сессии", "New sessions"))
        self.folder = QLineEdit(str(owner.defaults_config.model_dir or ""))
        self.folder.setPlaceholderText(t("Автоматический поиск", "Automatic discovery"))
        self.folder.setClearButtonEnabled(True)
        path = QHBoxLayout()
        path.addWidget(self.folder)
        button(path, "…", self.browse)
        jobs.addRow(t("Каталог моделей", "Model directory"), path)
        self.model = QComboBox()
        self.model.addItem(owner.model.itemText(0), "auto")
        self.populate(owner.model.currentData())
        self.folder.editingFinished.connect(lambda: self.populate(self.model.currentData()))
        jobs.addRow(t("Детектор", "Detector"), self.model)
        self.quality = QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setValue(owner.quality.value())
        self.quality.setSuffix(" %")
        jobs.addRow(t("Качество JPEG", "JPEG quality"), self.quality)
        self.suffix = QLineEdit(owner.output_suffix)
        jobs.addRow(t("Суффикс папки", "Output suffix"), self.suffix)
        self.zip = QCheckBox(t("Создавать ZIP после проверки всех кадров", "Create ZIP after completing review"))
        self.zip.setChecked(settings.value("auto_zip", False, type=bool))
        jobs.addRow(self.zip)
        edit = tab(t("Редактор", "Editor"))
        self.mode = QComboBox()
        self.mode.addItems([w.text() for w in owner.editor.modes])
        self.mode.setCurrentIndex(number(settings, "mode", 3, 0, 3))
        edit.addRow(t("Начальный вид", "Initial view"), self.mode)
        self.color = QComboBox()
        for name, color in [(t("Зелёный", "Green"), "#46e09c"), (t("Жёлтый", "Yellow"), "#ffcc33"),
                            (t("Красный", "Red"), "#ff5252"), (t("Голубой", "Blue"), "#29bcff")]:
            self.color.addItem(name, color)
        self.color.setCurrentIndex(number(settings, "color", 0, 0, 3))
        edit.addRow(t("Цвет рамки", "Frame color"), self.color)
        self.width_box = QSpinBox()
        self.width_box.setRange(1, 6)
        self.width_box.setValue(number(settings, "stroke", 1, 1, 6))
        edit.addRow(t("Толщина, пикс.", "Width, px"), self.width_box)
        self.shortcut = QComboBox()
        self.shortcut.addItems(["X", "V", "F6", "F7"])
        self.shortcut.setCurrentText(settings.value("compare_key", "X"))
        edit.addRow(t("Рамка ↔ Сравнить", "Frame ↔ Compare"), self.shortcut)
        self.back = QCheckBox(t("После подтверждения вернуться к сессиям", "Return to sessions after confirmation"))
        self.back.setChecked(settings.value("back", False, type=bool))
        edit.addRow(self.back)

        diagnostics = tab(t("Диагностика", "Diagnostics"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        diagnostics.addRow(self.details)
        controls = QHBoxLayout()
        button(controls, t("Проверить SHA-256", "Check SHA-256"), lambda: self.inspect(True))
        button(controls, t("Экспорт JSON", "Export JSON"), self.export)
        diagnostics.addRow(controls)
        self.inspect(False)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.error = QLabel()
        actions.addWidget(self.error, 1)
        button(actions, t("Отмена", "Cancel"), self.reject)
        button(actions, t("Применить", "Apply"), self.accept, "primary")

    def usage(self):
        cache = self.owner.editor.cache
        used = sum(data.nbytes for _, data in cache.entries.values()) if cache else 0
        try:
            root = session_directory()
            size = sum(p.stat().st_size for p in root.glob("*.db") if not p.is_symlink())
            size_label = f"{size / 1048576:.1f} MiB"
        except OSError:
            size_label = "—"
        self.storage.setText(self.lang("Базы сессий", "Session databases") + f"  {size_label}   ·   "
                             + self.lang("Кэш", "Cache") + f"  {used / 1048576:.1f} MiB")

    def clear_cache(self):
        thumbnail_image.cache_clear()
        if self.owner.editor.cache:
            self.owner.editor.cache.entries.clear()
            self.owner.editor.cache.remaining = self.cache.value() * 1024**2
        self.usage()

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, self.windowTitle(), self.folder.text(),
                                                  options=PICKER_OPTIONS | QFileDialog.ShowDirsOnly)
        if folder:
            self.folder.setText(folder)
            self.populate(self.model.currentData())

    def populate(self, selected):
        folder = self.folder.text()
        if folder and not Path(folder).is_absolute():
            return
        processor = Processor(model_dir=folder or None)
        while self.model.count() > 1:
            self.model.removeItem(1)
        for key, spec in processor.available_detectors().items():
            self.model.addItem(spec.name if key != "heuristics" else "OpenCV", key)
        self.model.setCurrentIndex(max(0, self.model.findData(selected)))
        if hasattr(self, "details"):
            self.inspect(False)

    def inspect(self, verify):
        processor = Processor(model_dir=self.folder.text() or None)
        info = inspect_models(processor)
        lines = [f"ContentsOnly {version('contentsonly')}  ·  CPU", info["model_dir"]]
        for model in info["models"]:
            state = self.lang("найдено", "present")
            if not model["files_present"]:
                state = self.lang("нет весов", "missing weights")
            elif model["missing_dependencies"]:
                state = self.lang("нет", "missing") + " " + ", ".join(model["missing_dependencies"])
            if verify and model["files"] and model["files_present"]:
                try:
                    processor.registry.checked_files(model["id"])
                    model["sha256_ok"] = True
                except (OSError, ValueError):
                    model["sha256_ok"] = False
                state += "  SHA-256 " + ("✓" if model["sha256_ok"] else "✗")
            lines.append(f"{model['name']}  ·  {model['runtime']}  ·  {state}")
        self.details.setPlainText("\n".join(lines))
        self.report = {"version": version("contentsonly"), "models": info["models"]}
        batch = self.owner.batch
        if batch and batch.report:
            from collections import Counter
            items = batch.report.items
            self.report["session"] = {
                "models": Counter(i.model or "unknown" for i in items),
                "runtime": Counter(i.runtime or "unknown" for i in items),
                "jpeg_quality": batch.config.jpeg_quality,
                "diagnostics": Counter(d.code for i in items for d in i.diagnostics),
            }

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, self.windowTitle(), "diagnostics.json",
                                              "JSON (*.json)", options=PICKER_OPTIONS)
        if path:
            try:
                publish(Path(path), set(), False, lambda tmp: tmp.write_text(
                    json.dumps(self.report, indent=2), encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self.lang.warn(self, exc)

    def accept(self):
        folder = self.folder.text()
        if folder and (not Path(folder).is_absolute() or not Path(folder).is_dir()):
            self.error.setText(self.lang("Проверьте каталог моделей.", "Check model directory."))
            return
        if not valid_suffix(self.suffix.text()):
            self.error.setText(self.lang("Недопустимый суффикс.", "Invalid suffix."))
            return
        self.populate(self.model.currentData())
        settings = self.owner.settings
        for key, value in dict(
            model_dir=folder, model=self.model.currentData(), quality=self.quality.value(),
            theme=["light", "dark", "system"][self.theme.currentIndex()],
            language=["ru", "en"][self.language.currentIndex()], restore=self.restore.isChecked(),
            cache=self.cache.value(), suffix=self.suffix.text(), auto_zip=self.zip.isChecked(),
            mode=self.mode.currentIndex(), color=self.color.currentIndex(), stroke=self.width_box.value(),
            compare_key=self.shortcut.currentText(), back=self.back.isChecked(),
        ).items():
            settings.setValue(key, value)
        settings.sync()
        super().accept()
