"""Shared controls and translations for the Archive desktop."""

import sys
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton

from contentsonly import ModelError, OutputConflict, ReadError

# Linux portals use the desktop theme, independently of the Archive palette.
PICKER_OPTIONS = (
    QFileDialog.DontUseNativeDialog if sys.platform.startswith("linux") else QFileDialog.Option(0)
)


MESSAGES = {
    "Decision changed": (
        "Решение изменилось. Откройте сессию заново.",
        "Decision changed. Reopen the session.",
    ),
    "Refresh required": ("Выполните сверку для продолжения.", "Refresh to resume."),
    "Choose a new ZIP file": (
        "Выберите новое имя архива. Перезапись запрещена.",
        "Choose a new archive name. Overwriting is disabled.",
    ),
    "Unresolved session file": (
        "В сессии есть ошибки или конфликты. Проверьте подробности и выполните сверку.",
        "Resolve session errors or conflicts and refresh.",
    ),
    "File changed during export": (
        "Файл изменился при создании архива.",
        "A file changed during export.",
    ),
    "Originals require confirmation": (
        "Очередь изменилась. Откройте сессию заново.",
        "The queue changed. Reopen the session.",
    ),
    "Invalid draft": (
        "Проверьте черновики рамок перед подтверждением.",
        "Check draft frames before confirming.",
    ),
    "Invalid or conflicting session output directory": (
        "Выберите отдельную папку результатов. Она не должна совпадать с исходной папкой.",
        "Choose a separate output folder, different from the source folder.",
    ),
    "Session already exists": (
        "Не удалось создать сессию. Повторите попытку.",
        "Cannot create session. Please retry.",
    ),
    "Session in use": (
        "Сессия уже открыта в другом окне. Закройте его и повторите попытку.",
        "Session in use. Close the other window and retry.",
    ),
    "Unavailable or unsafe session": (
        "Сессия недоступна или её небезопасно открывать.",
        "Session unavailable or unsafe to open.",
    ),
    "Unsupported ContentsOnly session": (
        "Формат сессии не поддерживается.",
        "Unsupported session format.",
    ),
    "Invalid session metadata": ("Повреждены сведения о сессии.", "Invalid session metadata."),
    "Session directory redirected": (
        "Путь к папке сессии изменился.",
        "A session directory has been redirected.",
    ),
    "Cannot read session": (
        "Не удалось прочитать данные сессии.",
        "Cannot read session data.",
    ),
    "Cannot open session": ("Не удалось открыть сессию.", "Cannot open session."),
    "Source changed": (
        "Исходник изменился. Проверьте файл и откройте сессию заново.",
        "Source changed. Check the file and reopen the session.",
    ),
    "Source missing or linked": (
        "Исходник удалён или заменён ссылкой.",
        "Source missing or linked.",
    ),
    "Output already exists": (
        "Результат уже существует. Перезапись запрещена.",
        "Output already exists. Overwriting is disabled.",
    ),
    "Saved output missing or modified": (
        "Сохранённый результат удалён или изменён.",
        "Saved output missing or modified.",
    ),
    "File is not awaiting review": (
        "Снимок уже не в очереди. Откройте сессию заново.",
        "Image no longer awaiting review. Reopen the session.",
    ),
    "Invalid crop size": (
        "Ширина и высота должны быть не меньше двух пикселей.",
        "Both dimensions must be at least two pixels.",
    ),
    "Cannot decode": ("Не удалось декодировать снимок.", "Cannot decode image."),
    "stopped": (
        "Обработка остановлена. Для продолжения откройте сессию.",
        "Processing stopped. Reopen the session to resume.",
    ),
    "replaced": ("Сессия изменилась. Откройте её заново.", "Session changed. Reopen it."),
    "Snapshot changed": (
        "В распакованной папке есть новые или изменённые файлы. Удаление отменено.",
        "The extracted folder contains new or changed files. Deletion cancelled.",
    ),
    "Invalid ZIP": ("ZIP повреждён или формат сжатия не поддерживается.", "Damaged ZIP or unsupported compression."),
    "Unsafe ZIP": ("ZIP содержит небезопасные или зашифрованные файлы.", "Unsafe or encrypted ZIP entries."),
    "Empty ZIP": ("В ZIP нет поддерживаемых снимков.", "No supported images in ZIP."),
    "ZIP limit": ("Превышен лимит ZIP или мало места на диске.", "ZIP exceeds limits or available disk space."),
    "empty": ("В папке нет поддерживаемых снимков.", "No supported images in this folder."),
    "frame_edge": ("Проверьте края разворота", "Check the page edges"),
    "possible_text_outside": ("За рамкой возможны штрихи", "Possible strokes outside the frame"),
    "multiple_predictions": ("Обнаружено несколько областей", "Multiple regions detected"),
    "multiple_regions": ("Проверьте все страницы", "Check all pages"),
    "detector_disagreement": (
        "Детекторы предлагают разные границы",
        "Detectors disagree on the boundary",
    ),
    "uncertain_background": ("Неясная граница фона", "Uncertain background boundary"),
    "missing_document": ("Нет надёжной рамки", "No reliable frame"),
    "unreliable_prediction": ("Проверьте предложение модели", "Check the proposed crop"),
    "cropped": ("Предложена обрезка", "Crop proposed"),
    "not_found": ("Документ не найден", "Document not found"),
    "unchanged": ("Полный кадр", "Full frame"),
    "needs_review": ("Требуется проверка", "Review needed"),
    "failed": ("Ошибка обработки", "Processing failed"),
    "conflict": ("Конфликт файлов", "File conflict"),
    "skipped": ("Пропуск", "Skipped"),
    "model_unavailable": ("Модель недоступна", "Model unavailable"),
    "inference_error": ("Ошибка модели", "Inference error"),
    "model_miss": ("Модель не нашла документ", "Model missed document"),
}


class Language:
    def __init__(self, en=False):
        self.en = en
        self.bindings = []

    def __call__(self, ru, en):
        return en if self.en else ru

    def bind(self, widget, ru, en, tip=False):
        setter = widget.setToolTip if tip else widget.setText
        self.bindings.append((setter, ru, en))
        setter(self(ru, en))
        return widget

    def switch(self):
        self.en = not self.en
        for setter, ru, en in self.bindings:
            setter(self(ru, en))

    def message(self, exc):
        code = str(exc).split(":", 1)[0]
        if code.startswith("Cannot decode "):
            code = "Cannot decode"
        if code in MESSAGES:
            return self(*MESSAGES[code])
        for kind, pair in [
            (
                PermissionError,
                (
                    "Нет прав доступа. Проверьте разрешения папки.",
                    "Access denied. Check folder permissions.",
                ),
            ),
            (FileNotFoundError, ("Файл не найден.", "File not found.")),
            (
                OutputConflict,
                (
                    "Конфликт путей. Проверьте исходники и результаты.",
                    "Path conflict. Check the source and output.",
                ),
            ),
            (
                ModelError,
                ("Проверьте доступность модели и её файлов.", "Check the model and its files."),
            ),
            (ReadError, ("Не удалось прочитать файл.", "Unable to read file.")),
            (OSError, ("Не удалось выполнить файловую операцию.", "File operation failed.")),
        ]:
            if isinstance(exc, kind):
                return self(*pair)
        return self(
            "Не удалось выполнить операцию. Проверьте параметры.",
            "Operation failed. Check your settings.",
        )

    def warn(self, parent, exc):
        QMessageBox.warning(parent, self("Ошибка", "Error"), self.message(exc))


def thumbnail(path, width, height):
    try:
        changed = Path(path).stat().st_mtime_ns
    except OSError:
        return QPixmap()
    return QPixmap.fromImage(thumbnail_image(str(path), width, height, changed))


@lru_cache(maxsize=48)
def thumbnail_image(path, width, height, changed):
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    if reader.size().isValid():
        reader.setScaledSize(reader.size().scaled(width, height, Qt.KeepAspectRatio))
    return reader.read()


def label(layout, value="", style=""):
    w = QLabel(value)
    w.setTextFormat(Qt.PlainText)
    w.setWordWrap(True)
    w.setObjectName(style)
    layout.addWidget(w)
    return w


def button(layout, value, callback, style=""):
    w = QPushButton(value)
    w.setObjectName(style)
    w.clicked.connect(callback)
    layout.addWidget(w)
    return w


def logo(accent, ink):
    pix = QPixmap(96, 96)
    pix.fill(Qt.transparent)
    with QPainter(pix) as p:
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(accent))
        p.drawRoundedRect(0, 0, 96, 96, 22, 22)
        p.setPen(QPen(QColor(ink), 5, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawRect(36, 36, 24, 24)
        for x, y in [(19, 19), (77, 19), (77, 77), (19, 77)]:
            p.drawLine(x, y, x + (18 if x < 48 else -18), y)
            p.drawLine(x, y, x, y + (18 if y < 48 else -18))
    return pix
