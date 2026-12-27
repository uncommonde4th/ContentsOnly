"""Modal confirmations and background operations on the active session."""

import logging

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QDialog, QMessageBox, QProgressBar, QVBoxLayout

from contentsonly import Session

from .archive_ui import button, label


def approve(parent, title, text, action):
    box = QMessageBox(QMessageBox.Warning, title, text, parent=parent)
    box.setTextFormat(Qt.PlainText)
    yes = box.addButton(action, QMessageBox.AcceptRole)
    cancel = box.addButton(parent.lang("Отмена", "Cancel"), QMessageBox.RejectRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    return box.clickedButton() is yes


class Worker(QThread):
    advanced = Signal(int, int)

    def __init__(self, path, session_id, operation):
        super().__init__()
        self.path = path
        self.session_id = session_id
        self.operation = operation
        self.error = None

    def advance(self, current, total):
        self.advanced.emit(current, total)
        if self.isInterruptionRequested():
            raise InterruptedError("stopped")

    def run(self):
        try:
            if self.session_id is None:
                # Storage maintenance must own and close its connection before unlinking.
                self.operation(self.advance)
                return
            with Session(self.path) as session:
                if session.id != self.session_id:
                    raise ValueError("replaced")
                self.operation(session, self.advance)
        except Exception as exc:
            logging.getLogger(__name__).debug("Session operation failed", exc_info=True)
            self.error = exc.with_traceback(None)


class SessionProgress(QDialog):
    def __init__(self, parent, title, path, session_id, operation):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        label(layout, title)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        layout.addWidget(self.bar)
        self.stop = button(layout, parent.lang("Остановить", "Stop"), self.reject)
        self.worker = Worker(path, session_id, operation)
        self.worker.advanced.connect(self.advance)
        self.worker.finished.connect(self.accept)

    def advance(self, current, total):
        self.bar.setRange(0, total)
        self.bar.setValue(current)

    def reject(self):
        self.stop.setEnabled(False)
        self.worker.requestInterruption()

    def run(self):
        QTimer.singleShot(0, self.worker.start)
        self.exec()
        self.worker.wait()
        error = self.worker.error
        self.deleteLater()
        return error
