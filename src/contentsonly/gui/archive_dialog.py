"""Review all paths together before creating a session."""

from itertools import count
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from contentsonly.io.files import EXTENSIONS
from contentsonly.io.safe_output import images

from .archive_zip import is_zip
from .archive_ui import PICKER_OPTIONS, button, label


def free_output(source, reserved, suffix="_cropped"):
    """Suggest a sibling without reusing a file, link or session destination."""
    base = (source.stem if is_zip(source) else source.name) + suffix
    for number in count(1):
        candidate = source.with_name(base if number == 1 else f"{base}_{number}")
        if (
            not candidate.is_symlink()
            and not candidate.exists()
            and candidate.resolve() not in reserved
        ):
            return candidate


class SourcePicker(QFileDialog):
    """Navigate folders normally and accept either a directory or a ZIP."""

    def __init__(self, parent, language, initial):
        super().__init__(parent)
        self.setOption(QFileDialog.DontUseNativeDialog)
        self.setWindowTitle(language("Папка или ZIP", "Folder or ZIP"))
        if initial:
            path = Path(initial).expanduser()
            self.setDirectory(str(path.parent if path.is_file() else path))
        self.setFileMode(QFileDialog.ExistingFile)
        self.setNameFilter("ZIP (*.[zZ][iI][pP])")
        self.setLabelText(QFileDialog.Accept, language("Открыть", "Open"))
        self.setLabelText(QFileDialog.Reject, language("Отмена", "Cancel"))
        self.folder = None
        buttons = self.findChild(QDialogButtonBox)
        self.choose_folder = buttons.addButton(
            language("Выбрать папку", "Select folder"), QDialogButtonBox.ActionRole
        )
        self.choose_folder.clicked.connect(self.accept_folder)

    def accept_folder(self):
        selected = self.selectedFiles()
        current = self.directory().absolutePath()
        self.folder = selected[0] if selected and Path(selected[0]).is_dir() else current
        QDialog.accept(self)


class NewSession(QDialog):
    RESUME = 2

    def __init__(self, parent, language):
        super().__init__(parent)
        self.lang = t = language
        self.setWindowTitle(t("Новая обработка", "New batch"))
        self.resize(640, 320)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(12)
        self.history = parent.history
        self.reserved = set()
        for row in self.history:
            identity = row.get("identity")
            if isinstance(identity, list) and len(identity) == 3 and isinstance(identity[2], str):
                self.reserved.add(Path(identity[2]))
        self.source = None
        self.fields = []
        for i, title in enumerate(
            [
                t("Папка или ZIP-архив", "Folder or ZIP archive"),
                t(
                    "Папка результатов · создаётся автоматически",
                    "Output folder · created automatically",
                ),
            ]
        ):
            label(layout, title)
            row = QHBoxLayout()
            layout.addLayout(row)
            field = QLineEdit()
            self.fields.append(field)
            row.addWidget(field)
            button(row, t("Выбрать", "Browse"), lambda _, i=i: self.pick(i))
            if i == 0:
                self.previous = QWidget()
                layout.addWidget(self.previous)
                options = QVBoxLayout(self.previous)
                options.setContentsMargins(0, 0, 0, 0)
                label(
                    options,
                    t("Для этого источника уже есть сессия", "This source already has a session"),
                    "accent",
                )
                self.sessions = QComboBox()
                self.sessions.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                options.addWidget(self.sessions)
                self.resume_button = button(
                    options, t("Продолжить сессию", "Continue session"), self.resume, "primary"
                )
                self.previous.hide()
        self.fields[0].textChanged.connect(self.suggest)
        self.fields[1].textChanged.connect(self.validate)
        self.hint = label(layout, "", "muted")
        self.run = button(layout, t("Начать обработку", "Start processing"), self.accept, "primary")
        self.validate()

    def pick(self, i):
        t = self.lang
        field = self.fields[i]
        if not i:
            picker = SourcePicker(self, t, field.text())
            if picker.exec():
                field.setText(picker.folder or picker.selectedFiles()[0])
            return
        value = QFileDialog.getExistingDirectory(
            self,
            t("Результаты", "Output"),
            field.text(),
            options=PICKER_OPTIONS | QFileDialog.ShowDirsOnly,
        )
        if value:
            field.setText(value)

    def resume(self):
        if self.sessions.currentData():
            self.resume_path = self.sessions.currentData()
            self.done(self.RESUME)

    def show_sessions(self, source):
        self.sessions.clear()
        self.source = source
        if source:
            for row in self.history:
                if Path(row["source"]) != source or not Path(row["path"]).is_file():
                    continue
                identity = row.get("identity")
                output = identity[2] if isinstance(identity, list) and len(identity) == 3 else ""
                text = "   ·   ".join(
                    str(value) for value in (row.get("created"), row["stats"], output) if value
                )
                self.sessions.addItem(text or source.name, row["path"])
        existing = self.sessions.count() > 0
        self.previous.setVisible(existing)
        self.resume_button.setDefault(existing)
        self.run.setDefault(not existing)
        self.run.setText(
            self.lang("Создать новую сессию", "Create new session")
            if existing
            else self.lang("Начать обработку", "Start processing")
        )
        self.run.setObjectName("" if existing else "primary")
        self.run.style().unpolish(self.run)
        self.run.style().polish(self.run)

    def suggest(self):
        try:
            src = Path(self.fields[0].text()).expanduser()
            source = src.resolve() if src.is_absolute() and (src.is_dir() or is_zip(src)) else None
            if source != self.source:
                self.show_sessions(source)
            field = self.fields[1]
            if (
                source
                and src.name
                and (not field.text() or field.text() == field.property("suggested"))
            ):
                path = str(free_output(src, self.reserved, self.parent().output_suffix))
                field.setProperty("suggested", path)
                field.setText(path)
        except (OSError, RuntimeError) as exc:
            self.show_sessions(None)
            self.run.setEnabled(False)
            self.hint.setText(self.lang.message(exc))
            return
        self.validate()

    def check(self):
        t = self.lang
        if not all(f.text().strip() for f in self.fields):
            return t(
                "Выберите папку или ZIP-архив. Папку результатов можно изменить.",
                "Choose a folder or ZIP archive. You can change the output folder.",
            )
        paths = [Path(f.text()).expanduser() for f in self.fields]
        if not all(p.is_absolute() for p in paths):
            return t("Укажите полные пути.", "Use absolute paths.")
        src, dest = paths
        if not src.is_dir() and not is_zip(src):
            return t("Выберите папку или ZIP-архив.", "Choose a folder or ZIP archive.")
        if src.resolve() == dest.resolve():
            return t(
                "Папки совпадают. Выберите другую папку для результатов.",
                "Source and output are the same. Choose a different output folder.",
            )
        if dest.resolve() in self.reserved:
            return t(
                "Эта папка назначена другой сессии. Выберите другую папку.",
                "This folder belongs to another session. Choose a different folder.",
            )
        if dest.exists() and not dest.is_dir():
            return t(
                "Вместо папки результатов выбран файл.", "The output must be a folder, not a file."
            )
        if self.sessions.count() and dest.is_dir() and any(dest.iterdir()):
            return t(
                "Для новой сессии выберите пустую папку.",
                "Choose an empty folder for the new session.",
            )
        self.paths = (src, dest)
        return ""

    def validate(self):
        try:
            error = self.check()
        except (OSError, RuntimeError) as exc:
            error = self.lang.message(exc)
        self.run.setEnabled(not error)
        self.hint.setText(
            error
            or self.lang(
                "Существующие файлы не будут заменены.", "Existing files will not be overwritten."
            )
        )

    def name_taken(self):
        self.hint.setText(
            self.lang("Папка уже занята. Проверьте новое имя.", "Folder taken. Check the new name.")
        )

    def accept(self):
        previous = self.fields[1].text()
        self.suggest()
        if previous != self.fields[1].text():
            self.name_taken()
            return
        if not self.run.isEnabled():
            return
        try:
            if not is_zip(self.paths[0]) and not images(self.paths[0], EXTENSIONS):
                self.hint.setText(self.lang.message("empty"))
                return
            if self.fields[1].text() == self.fields[1].property("suggested"):
                self.paths[1].mkdir()
        except FileExistsError:
            self.suggest()
            self.name_taken()
            return
        except OSError as exc:
            self.hint.setText(self.lang.message(exc))
            return
        super().accept()
