"""Folder preview and operator review of persisted proposals."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QSizePolicy,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from contentsonly import Processor, Session
from contentsonly.io.files import EXTENSIONS, decode
from contentsonly.io.safe_output import images
from contentsonly.sessions import digest

from .archive_tasks import approve
from .archive_preferences import number
from .archive_ui import PICKER_OPTIONS, button, label, thumbnail_image


class Filename(QLabel):
    """Wrap even an uninterrupted filename without widening the window."""

    flags = Qt.AlignCenter | Qt.TextWrapAnywhere

    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def heightForWidth(self, width):
        metrics = self.fontMetrics()
        return (
            metrics.boundingRect(0, 0, max(width, 1), 10000, self.flags, self.text()).height() + 4
        )

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setPen(self.palette().windowText().color())
            painter.drawText(self.rect(), self.flags, self.text())


def display_image(data):
    """Convert to the native display format outside the GUI thread."""
    h, w = data.shape[:2]
    raw = QImage(data.data, w, h, data.strides[0], QImage.Format_BGR888)
    return raw.convertToFormat(QImage.Format_RGB32)


def verified_image(path, sha):
    return display_image(decode(path, expected_sha=sha))


class Loader(QThread):
    upcoming = None

    def discard(self):
        if self.upcoming:
            self.upcoming[2].cancel()
            self.upcoming = None

    def run(self):
        try:
            upcoming, self.upcoming = self.upcoming, None
            if self.proposal:
                item, row = self.proposal
                sha = row["sha256"]
                if upcoming and upcoming[:2] == (self.path, sha):
                    image = upcoming[2].result()
                else:
                    image = verified_image(self.path, sha)
                w, h = image.width(), image.height()
                if item.output and (
                    item.output.is_symlink()
                    or not item.output.is_file()
                    or digest(item.output) != row["output_sha256"]
                ):
                    raise ValueError("Saved output missing or modified")
                if item.source_size != (w, h) or self.path.is_symlink() or digest(self.path) != sha:
                    raise ValueError("Source changed")
                self.cache[self.key] = (
                    item.bounds,
                    (item.model, item.status.value, item.review_reasons),
                )
            else:
                data = decode(self.path)
                h, w = data.shape[:2]
                image = display_image(data)
            if not self.proposal and self.key not in self.cache:
                if not hasattr(self, "processor"):
                    self.processor = Processor()
                result = self.processor.process(data)
                info = result.model, result.status.value, result.review_reasons
                self.cache[self.key] = (result.bounds or (0, 0, w, h), info)
            self.image = image
        except Exception as exc:
            logging.getLogger(__name__).debug("Archive operation failed", exc_info=True)
            self.error = exc.with_traceback(None)


class Canvas(QGraphicsView):
    changed = Signal()
    zoomed = Signal()
    edited = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.drag = None
        self.bounds = None
        self.mode = 0
        self.pair = None
        self.frame_color = "#46e09c"
        self.stroke = 1
        self.shade = True
        self.show_proposal = True
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumSize(400, 280)

    def load(self, image, bounds):
        self.scene().clear()
        self.drag = None
        self.bounds = bounds
        self.pair = None
        self.original = QPixmap.fromImage(image)
        self.item = self.scene().addPixmap(self.original)
        self.item.setTransformationMode(Qt.SmoothTransformation)
        self.display(self.mode)

    def display(self, mode):
        if not self.bounds:
            return
        self.drag = None
        self.mode = mode
        l, t, r, b = self.bounds
        self.item.setPixmap(self.original.copy(l, t, r - l, b - t) if mode == 2 else self.original)
        if self.pair is not None:
            self.scene().removeItem(self.pair)
            self.pair = None
        area = self.item.boundingRect()
        if mode == 3:
            self.pair = self.scene().addPixmap(self.original.copy(l, t, r - l, b - t))
            self.pair.setTransformationMode(Qt.SmoothTransformation)
            self.pair.setPos(area.width() * 1.04, t)
            area = area.united(self.pair.sceneBoundingRect())
        self.setSceneRect(area)
        self.fit()
        self.viewport().update()

    def zoom(self, factor):
        if not self.bounds:
            return
        if factor == 0:
            self.resetTransform()
        elif self.transform().m11() * factor <= 12 or factor < 1:
            self.scale(factor, factor)
        if (
            self.sceneRect().width() * self.transform().m11() < self.width() - 6
            and self.sceneRect().height() * self.transform().m11() < self.height() - 6
            and factor < 1
            and factor != 0
        ):
            self.fit()
        self.zoomed.emit()

    def fit(self):
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self.zoomed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.scene():
            self.fit()

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)

    def drawForeground(self, painter, rect):
        if not self.bounds or self.mode:
            return
        l, t, r, b = self.bounds
        if self.shade:
            path = QPainterPath()
            path.addRect(self.sceneRect())
            path.addRect(QRectF(l, t, r - l, b - t))
            painter.fillPath(path, QColor(0, 0, 0, 140))
        if self.show_proposal and self.proposal and self.proposal != self.bounds:
            x, y, right, bottom = self.proposal
            painter.setPen(QPen(QColor("#25caff"), 0, Qt.DashLine))
            painter.drawRect(QRectF(x, y, right - x, bottom - y))
        pen = QPen(QColor(self.frame_color), self.stroke)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawRect(QRectF(l, t, r - l, b - t))
        radius = 5 / self.transform().m11()
        for x in (l, (l + r) / 2, r):
            for y in (t, (t + b) / 2, b):
                if x in (l, r) or y in (t, b):
                    painter.fillRect(
                        QRectF(x - radius, y - radius, 2 * radius, 2 * radius),
                        QColor("white"),
                    )

    def mousePressEvent(self, event):
        if not self.bounds:
            return
        point = self.mapToScene(event.pos())
        l, t, r, b = self.bounds
        tol = 10 / self.transform().m11()
        x, y = point.x(), point.y()
        if event.button() == Qt.MiddleButton:
            self.drag = ("pan", event.pos())
        elif (
            not self.mode
            and event.button() == Qt.LeftButton
            and l - tol <= x <= r + tol
            and t - tol <= y <= b + tol
        ):
            edge = "l" if abs(x - l) < tol else "r" if abs(x - r) < tol else ""
            edge += "t" if abs(y - t) < tol else "b" if abs(y - b) < tol else ""
            self.drag = (edge, point, self.bounds)

    def mouseMoveEvent(self, event):
        if not self.drag:
            if self.bounds and self.mode == 0:
                point = self.mapToScene(event.pos())
                x, y = point.x(), point.y()
                l, t, r, b = self.bounds
                tol = 10 / self.transform().m11()
                near_x = min(abs(x - l), abs(x - r)) < tol
                near_y = min(abs(y - t), abs(y - b)) < tol
                cursor = Qt.ArrowCursor
                if l - tol <= x <= r + tol and t - tol <= y <= b + tol:
                    cursor = Qt.SizeAllCursor
                    if near_x:
                        cursor = Qt.SizeHorCursor
                    if near_y:
                        cursor = Qt.SizeVerCursor
                    if near_x and near_y:
                        cursor = (
                            Qt.SizeFDiagCursor
                            if (x < (l + r) / 2) == (y < (b + t) / 2)
                            else Qt.SizeBDiagCursor
                        )
                self.viewport().setCursor(cursor)
            return
        if self.drag[0] == "pan":
            delta = event.pos() - self.drag[1]
            for bar, step in [
                (self.horizontalScrollBar(), delta.x()),
                (self.verticalScrollBar(), delta.y()),
            ]:
                bar.setValue(bar.value() - step)
            self.drag = ("pan", event.pos())
            return
        edge, start, (l, t, r, b) = self.drag
        delta = self.mapToScene(event.pos()) - start
        dx, dy = round(delta.x()), round(delta.y())
        w, h = int(self.sceneRect().width()), int(self.sceneRect().height())
        if not edge:
            dx, dy = max(-l, min(w - r, dx)), max(-t, min(h - b, dy))
            self.bounds = l + dx, t + dy, r + dx, b + dy
        else:
            if "l" in edge:
                l = max(0, min(r - 1, l + dx))
            if "t" in edge:
                t = max(0, min(b - 1, t + dy))
            if "r" in edge:
                r = min(w, max(l + 1, r + dx))
            if "b" in edge:
                b = min(h, max(t + 1, b + dy))
            self.bounds = l, t, r, b
        self.viewport().update()
        self.changed.emit()

    def mouseReleaseEvent(self, event):
        if self.drag and len(self.drag) == 3 and self.drag[2] != self.bounds:
            self.edited.emit(self.drag[2])
        self.drag = None


class Editor(QWidget):
    thumbnail_ready = Signal(int, int, QImage)
    confirmed = Signal()
    bulk_requested = Signal(object)
    reopen_requested = Signal(str)

    def __init__(self, home, language, settings):
        self.settings = settings
        super().__init__()
        self.lang = t = language
        self.home = home
        self.saved_items = {}
        self.source_name = ""
        self.queue = {}
        self.files = []
        self.index = 0
        self.reviewing = False
        self.preview_pool = ThreadPoolExecutor(max_workers=1)
        self.thumb_pool = ThreadPoolExecutor(max_workers=1)
        self.thumb_jobs = []
        self.generation = 0
        self.thumbnail_ready.connect(self.show_thumbnail)
        self.cache = None
        self.loader = Loader(self)
        self.loader.cache = {}
        self.loader.finished.connect(self.loaded)
        self.edits = {}
        self.busy = False
        self.error = None
        self.info = None
        self.pending = []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(26, 12, 10, 12)
        layout.setSpacing(22)
        center = QVBoxLayout()
        layout.addLayout(center, 1)
        top = QHBoxLayout()
        center.addLayout(top)
        self.name = label(top, "", "heading")
        self.name.setFixedWidth(180)
        self.filename = Filename()
        top.addWidget(self.filename, 1)
        navigation = QHBoxLayout()
        nav = QWidget()
        nav.setLayout(navigation)
        navigation.setContentsMargins(0, 0, 0, 0)
        nav.setFixedWidth(180)
        top.addWidget(nav)

        def control(row, ru, en, key, fn, style=""):
            btn = t.bind(button(row, "", fn, style), ru, en)
            btn.setToolTip(key)
            shortcut = QShortcut(key, self, activated=fn, context=Qt.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            return btn

        control(navigation, "‹", "‹", "Left", lambda: self.open_index(self.index - 1), "link")
        self.counter = label(navigation)
        self.counter.setAlignment(Qt.AlignCenter)
        t.bind(self.counter, "Ctrl+G · Перейти по номеру   F8 · Следующий на проверку",
               "Ctrl+G · Go to number   F8 · Next pending", True)
        QShortcut("Ctrl+G", self, activated=self.jump, context=Qt.WidgetWithChildrenShortcut)
        QShortcut("F8", self, activated=self.next_pending, context=Qt.WidgetWithChildrenShortcut)
        control(navigation, "›", "›", "Right", lambda: self.open_index(self.index + 1), "link")
        card = QWidget()
        card.setObjectName("card")
        center.addWidget(card, 1)
        viewport = QVBoxLayout(card)
        self.canvas = Canvas()
        self.canvas.changed.connect(self.remember)
        self.canvas.edited.connect(self.record)
        self.canvas.edited.connect(self.persist)
        self.canvas.zoomed.connect(self.zoom_label)
        viewport.addWidget(self.canvas, 1)
        toolbar = QHBoxLayout()
        viewport.addLayout(toolbar)
        self.modes = []
        for i, (ru, en, key) in enumerate(
            [
                ("Рамка", "Frame", "E"),
                ("Оригинал", "Original", "O"),
                ("Результат", "Result", "P"),
                ("Сравнить", "Compare", "C"),
            ]
        ):
            mode = control(toolbar, ru, en, key, self.mode_action(i), "link")
            mode.setCheckable(True)
            if i in (0, 3):
                t.bind(
                    mode,
                    f"{key}  ·  X переключает рамку и сравнение",
                    f"{key}  ·  X toggles Frame and Compare",
                    True,
                )
            self.modes.append(mode)
        toggle = QShortcut(
            "X", self, activated=self.toggle_compare, context=Qt.WidgetWithChildrenShortcut
        )
        self.compare_shortcut = toggle
        toggle.setAutoRepeat(False)
        toolbar.addStretch()
        control(toolbar, "−", "−", "-", lambda: self.canvas.zoom(1 / 1.2), "link")
        self.scale = control(toolbar, "100%", "100%", "1", lambda: self.canvas.zoom(0), "link")
        control(toolbar, "+", "+", "+", lambda: self.canvas.zoom(1.2), "link")
        control(toolbar, "Вписать", "Fit", "0", self.canvas.fit, "link")
        strip = QHBoxLayout()
        center.addLayout(strip)
        self.thumbs = []
        for i in range(7):
            item = QToolButton()
            item.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            item.setFixedSize(90, 83)
            item.setIconSize(QSize(84, 56))
            item.clicked.connect(lambda _, btn=item: self.open_index(btn.index))
            self.thumbs.append(item)
            strip.addWidget(item)
        panel = QWidget()
        panel.setObjectName("card")
        scroll = QScrollArea()
        scroll.setFixedWidth(294)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
        side = QVBoxLayout(panel)
        side.setContentsMargins(20, 18, 20, 18)
        side.setSpacing(9)
        self.kicker = label(side, "", "accent")
        self.status = label(side)
        t.bind(label(side, "", "heading"), "Слои", "Layers")
        for attr, ru, en in [
            ("show_proposal", "Исходная рамка", "Initial frame"),
            ("shade", "Затемнить фон", "Dim background"),
        ]:
            check = t.bind(QCheckBox(), ru, en)
            check.setChecked(True)
            check.toggled.connect(lambda value, key=attr: self.layer(key, value))
            side.addWidget(check)
        t.bind(label(side, "", "heading"), "Снимок", "Image")
        self.size = label(side, "", "muted")
        side.addStretch()
        edits = QHBoxLayout()
        side.addLayout(edits)
        control(edits, "↶", "↶", "Ctrl+Z", self.undo)
        control(edits, "↷", "↷", "Ctrl+Shift+Z", self.redo)
        control(edits, "Сбросить  R", "Reset  R", "R", self.reset)
        self.mode_hint = label(side, "", "muted")
        self.notice = label(side, "", "muted")
        self.save = control(side, "", "", "Return", self.confirm, "primary")
        control(side, "Весь кадр   F", "Full frame   F", "F", self.full)
        self.defer_btn = control(side, "Отложить   S", "Defer   S", "S", self.defer)
        self.bulk = t.bind(button(side, "", self.confirm_all), "Подтвердить все", "Confirm all")
        self.reopen_btn = t.bind(
            button(side, "", self.reopen, "primary"), "Исправить рамку", "Edit frame"
        )
        control(side, "К сессиям   Esc", "Sessions   Esc", "Escape", home, "link")

    def apply_preferences(self):
        from PySide6.QtGui import QKeySequence
        key = self.settings.value("compare_key", "X")
        if key not in ("X", "V", "F6", "F7"):
            key = "X"
        self.compare_shortcut.setKey(QKeySequence(key))
        self.mode_hint.setText(key + self.lang("   Рамка ↔ Сравнить", "   Frame ↔ Compare"))
        for index, primary in [(0, "E"), (3, "C")]:
            self.modes[index].setToolTip(primary + "  ·  " + self.mode_hint.text())
        colors = ["#46e09c", "#ffcc33", "#ff5252", "#29bcff"]
        self.canvas.frame_color = colors[number(self.settings, "color", 0, 0, 3)]
        self.canvas.stroke = number(self.settings, "stroke", 1, 1, 6)
        self.canvas.viewport().update()

    def jump(self):
        if self.files and not self.busy:
            number, accepted = QInputDialog.getInt(
                self, self.lang("Перейти", "Go to"), self.lang("Номер снимка", "Image number"),
                self.index + 1, 1, len(self.files)
            )
            if accepted:
                self.open_index(number - 1)

    def next_pending(self):
        if self.busy or not self.queue:
            return
        if self.reviewing:
            self.open_index((self.index + 1) % len(self.files))
        else:
            self.review()

    def toggle_compare(self):
        if not self.busy and self.canvas.bounds and not self.canvas.drag:
            self.modes[0 if self.canvas.mode == 3 else 3].click()

    def mode_action(self, mode):
        def display():
            self.canvas.display(mode)
            self.zoom_label()

        return display

    def layer(self, key, value):
        setattr(self.canvas, key, value)
        self.canvas.viewport().update()

    def zoom_label(self):
        for i, mode in enumerate(getattr(self, "modes", [])):
            mode.setChecked(self.canvas.mode == i)
        if hasattr(self, "save") and self.reviewing and self.canvas.bounds and self.info:
            self.save.setEnabled(self.canvas.mode != 1 and not self.busy)
        if hasattr(self, "scale"):
            self.scale.setText(f"{self.canvas.transform().m11() * 100:.0f}%")

    def translate(self):
        t = self.lang
        self.reopen_btn.setEnabled(not self.busy and bool(self.info))
        self.bulk.setEnabled(not self.busy and bool(self.info))
        saved_title = t("РЕЗУЛЬТАТ", "RESULT")
        if self.saved_items and self.files and self.saved_items[self.files[self.index]][1]["decision"]:
            saved_title = t("ПОДТВЕРЖДЕНО", "CONFIRMED")
        self.kicker.setText(
            t("РУЧНАЯ ПРОВЕРКА", "MANUAL REVIEW")
            if self.reviewing
            else (saved_title if self.saved_items else t("ПРОСМОТР", "PREVIEW"))
        )
        self.notice.setText(
            t("Enter сохраняет результат", "Enter saves the result")
            if self.reviewing
            else t("Просмотр без записи", "Read-only preview")
        )
        if self.error:
            self.status.setText(t.message(self.error))
        elif self.busy:
            self.status.setText(t("Открываю снимок…", "Opening image…"))
        elif self.info:
            _, status, reasons = self.info
            self.status.setText(t.message(status) + "\n" + "\n".join(t.message(r) for r in reasons))
            self.remember()
        self.zoom_label()

    def record(self, old):
        self.past.append(old)
        self.future.clear()

    def change(self, bounds):
        c = self.canvas
        if c.mode:
            c.display(0)
        c.bounds = bounds
        c.viewport().update()
        self.remember()
        self.persist()

    def undo(self):
        if self.canvas.bounds and self.past:
            self.future.append(self.canvas.bounds)
            self.change(self.past.pop())

    def redo(self):
        if self.canvas.bounds and self.future:
            self.past.append(self.canvas.bounds)
            self.change(self.future.pop())

    def draft_key(self, row=None):
        if row is None:
            row = self.queue[self.files[self.index]][1]
        return self.prefix + "drafts/" + row["id"] + "-" + row["sha256"]

    def persist(self):
        if not self.reviewing or not self.files or not self.canvas.bounds:
            return
        if self.canvas.bounds == self.canvas.proposal:
            self.settings.remove(self.draft_key())
        else:
            self.settings.setValue(self.draft_key(), json.dumps(self.canvas.bounds))

    def restored(self, bounds):
        if self.saved_items:
            return bounds
        if not self.reviewing:
            return self.edits.get(self.loader.key, bounds)
        try:
            return self.read_draft(
                self.draft_key(), bounds, self.loader.image.width(), self.loader.image.height()
            )
        except ValueError:
            return bounds

    def read_draft(self, key, bounds, width, height):
        if not self.settings.contains(key):
            return bounds
        try:
            candidate = json.loads(self.settings.value(key))
            if (
                isinstance(candidate, list)
                and len(candidate) == 4
                and all(type(n) is int for n in candidate)
            ):
                left, top, right, bottom = candidate
                if 0 <= left < right <= width and 0 <= top < bottom <= height:
                    return tuple(candidate)
        except (ValueError, TypeError):
            pass
        raise ValueError("Invalid draft")

    def defer(self):
        if not self.busy and self.reviewing and len(self.files) > 1:
            self.settings.setValue(self.prefix + "deferred/" + self.queue[self.files[self.index]][1]["id"], True)
            self.files.append(self.files.pop(self.index))
            self.open_index(self.index if self.index < len(self.files) - 1 else 0)

    def forget_session(self, session_id):
        for cache in (self.edits, self.loader.cache):
            for key in list(cache):
                if key[0] == session_id:
                    del cache[key]
        if getattr(self, "session_id", None) != session_id:
            return
        self.set_queue(None, None, (), {})
        self.files = []
        self.saved_items.clear()
        self.reviewing = False
        self.cache = self.info = self.error = None
        self.past, self.future = [], []
        self.release_images()
        self.loader.proposal = None

    def set_queue(self, path, session_id, items, rows):
        self.loader.discard()
        self.pending = []
        self.session_path = path
        self.session_id = session_id
        self.prefix = f"review/{session_id}/"
        self.queue = {item.source: (item, rows[item.source.name]) for item in items}

    def view_saved(self, items, index=0):
        self.saved_items = items
        self.reviewing = False
        self.canvas.mode = number(self.settings, "mode", 3, 0, 3)
        self.files = list(items)
        self.open_index(index)

    def reopen(self):
        if self.saved_items and not self.busy:
            self.reopen_requested.emit(self.saved_items[self.files[self.index]][1]["id"])

    def review(self):
        self.saved_items = {}
        self.reviewing = True
        self.canvas.mode = number(self.settings, "mode", 3, 0, 3)
        self.files = self.pending or sorted(
            self.queue, key=lambda p: self.settings.contains(self.prefix + "deferred/" + self.queue[p][1]["id"])
        )
        current = self.settings.value(self.prefix + "current")
        pos = next(
            (i for i, file in enumerate(self.files) if self.queue[file][1]["id"] == current), 0
        )
        self.open_index(pos)

    def confirm_all(self):
        if not self.reviewing or self.busy or self.canvas.drag or not self.info or not self.files:
            return
        t = self.lang
        count = len(self.files)
        title = self.bulk.text()
        if not approve(
            self,
            title,
            t(
                f"Подтвердить все оставшиеся снимки ({count}), включая отложенные? "
                "Будут сохранены ваши рамки и остальные предложения модели. "
                "Они могут срезать часть документа.",
                f"Confirm all remaining images ({count}), including deferred ones? "
                "Your edits and all remaining proposals will be saved. "
                "They may cut off document content.",
            ),
            title,
        ):
            return
        plan = []
        try:
            for path in self.files:
                item, row = self.queue[path]
                w, h = item.source_size
                key = self.draft_key(row)
                bounds = (
                    self.canvas.bounds
                    if path == self.files[self.index]
                    else self.read_draft(key, item.bounds, w, h)
                )
                if bounds is None:
                    raise ValueError("Invalid draft")
                plan.append((path, row["id"], None if bounds == (0, 0, w, h) else bounds, key))
        except ValueError as exc:
            t.warn(self, exc)
            return
        self.bulk_requested.emit(plan)

    def confirm(self):
        if self.canvas.mode == 1:
            return
        if (
            self.canvas.drag
            or not self.reviewing
            or self.busy
            or not self.canvas.bounds
            or not self.files
        ):
            return
        path = self.files[self.index]
        item, row = self.queue[path]
        w, h = item.source_size
        bounds = self.canvas.bounds
        try:
            with Session(self.session_path) as session:
                if session.id != self.session_id:
                    raise ValueError("replaced")
                session._review_cache = self.cache
                session.confirm(row["id"], None if bounds == (0, 0, w, h) else bounds)
        except Exception as exc:
            logging.getLogger(__name__).debug("Archive operation failed", exc_info=True)
            self.lang.warn(self, exc)
            return
        self.settings.remove(self.draft_key())
        self.settings.remove(self.prefix + "deferred/" + row["id"])
        del self.queue[path]
        self.files.pop(self.index)
        self.confirmed.emit()
        if self.files and not self.settings.value("back", False, type=bool):
            self.open_index(min(self.index, len(self.files) - 1))
        else:
            self.home()

    def choose(self):
        if self.busy:
            return
        folder = QFileDialog.getExistingDirectory(
            self,
            self.lang("Открыть папку снимков", "Open image folder"),
            options=PICKER_OPTIONS | QFileDialog.ShowDirsOnly,
        )
        if not folder:
            return
        try:
            files = images(Path(folder), EXTENSIONS)
            if not files:
                raise ValueError("empty")
        except (OSError, ValueError) as exc:
            self.lang.warn(self, exc)
            return
        self.parentWidget().setCurrentWidget(self)
        self.reviewing = False
        self.saved_items = {}
        self.files = files
        self.open_index(0)

    def release_images(self):
        self.cancel_thumbnails()
        self.loader.discard()
        self.clear_canvas()

    def clear_canvas(self):
        self.canvas.bounds = self.canvas.drag = None
        self.canvas.scene().clear()
        self.canvas.original = self.canvas.pair = None

    def cancel_thumbnails(self):
        self.generation += 1
        for job in self.thumb_jobs:
            job.cancel()
        self.thumb_jobs.clear()

    def stop_previews(self):
        self.cancel_thumbnails()
        self.loader.discard()
        self.preview_pool.shutdown(wait=True, cancel_futures=True)
        self.thumb_pool.shutdown(wait=True, cancel_futures=True)

    def read_thumbnail(self, generation, slot, path):
        try:
            image = thumbnail_image(str(path), 84, 56, path.stat().st_mtime_ns)
        except OSError:
            return
        self.thumbnail_ready.emit(generation, slot, image)

    def show_thumbnail(self, generation, slot, image):
        if generation == self.generation:
            self.thumbs[slot].setIcon(QIcon(QPixmap.fromImage(image)))

    def prepare_next(self):
        if not self.reviewing or len(self.files) < 2:
            return
        # Confirming the last entry moves back to the previous remaining file.
        following = self.index + 1 if self.index + 1 < len(self.files) else self.index - 1
        path = self.files[following]
        item, row = self.queue[path]
        if not item.source_size or not row["sha256"]:
            return
        w, h = item.source_size
        if w * h * 4 <= 64 * 1024**2:
            sha = row["sha256"]
            future = self.preview_pool.submit(verified_image, path, sha)
            self.loader.upcoming = path, sha, future

    def open_index(self, index):
        if self.busy or not 0 <= index < len(self.files):
            return
        self.past, self.future = [], []
        self.info = self.error = None
        self.reopen_btn.setVisible(bool(self.saved_items))
        self.save.setVisible(self.reviewing)
        self.bulk.setVisible(self.reviewing)
        self.save.setText(self.lang("Подтвердить", "Confirm"))
        self.defer_btn.setVisible(self.reviewing)
        self.defer_btn.setEnabled(len(self.files) > 1)
        if self.reviewing:
            self.pending = self.files
        self.save.setEnabled(False)
        self.index = index
        path = self.files[index]
        title = self.source_name if self.reviewing or self.saved_items else ""
        title = title or path.parent.name
        self.name.setText(
            self.name.fontMetrics().elidedText(title, Qt.ElideRight, self.name.width())
        )
        self.name.setToolTip(title)
        self.counter.setText(f"{index + 1} / {len(self.files)}")
        self.filename.setText(path.name)
        self.filename.setToolTip(path.name)
        self.clear_canvas()
        self.cancel_thumbnails()
        self.size.clear()
        self.status.clear()
        self.translate()
        for (slot, btn), n in zip(
            enumerate(self.thumbs),
            range(max(0, min(index - 3, len(self.files) - 7)), len(self.files) + 7),
        ):
            btn.setVisible(n < len(self.files))
            if n >= len(self.files):
                continue
            btn.index = n
            btn.setIcon(QIcon())
            self.thumb_jobs.append(self.thumb_pool.submit(
                self.read_thumbnail, self.generation, slot, self.files[n]
            ))
            btn.setToolTip(self.files[n].name)
            btn.setText(self.files[n].stem.split("_")[-1][-6:])
            btn.setStyleSheet(
                "background:transparent;font-size:12px;border-radius:6px;border:2px solid "
                + ("#389a70" if n == index else "transparent")
            )
        try:
            stat = path.stat()
        except OSError as exc:
            self.error = exc
            self.translate()
            return
        if self.reviewing or self.saved_items:
            self.settings.setValue(self.prefix + "last_viewed", path.name)
        if self.reviewing:
            self.settings.setValue(self.prefix + "current", self.queue[path][1]["id"])
        self.loader.proposal = self.queue[path] if self.reviewing else self.saved_items.get(path)
        self.loader.key = (
            (self.session_id if self.reviewing or self.saved_items else None),
            path,
            stat.st_size,
            stat.st_mtime_ns,
        )
        if self.loader.upcoming and self.loader.upcoming[0] != path:
            self.loader.discard()
        self.loader.path = path
        self.loader.error = None
        self.busy = True
        self.translate()
        self.loader.start()

    def loaded(self):
        self.busy = False
        if self.loader.error:
            self.error = self.loader.error
            self.translate()
            return
        key = self.loader.key
        bounds, info = self.loader.cache[key]
        self.canvas.proposal = bounds
        self.canvas.load(self.loader.image, self.restored(bounds))
        self.loader.image = None
        self.info = info
        if self.isVisible():
            self.prepare_next()
        self.translate()

    def remember(self):
        l, t, r, b = self.canvas.bounds
        width, height = self.canvas.original.width(), self.canvas.original.height()
        tr = self.lang
        if self.reviewing:
            whole = (l, t, r, b) == (0, 0, width, height)
            self.save.setText(
                tr("Сохранить весь кадр  ↵", "Save full frame  ↵")
                if whole
                else tr("Подтвердить  ↵", "Confirm crop  ↵")
            )
        if self.reviewing:
            self.notice.setText(
                tr("Черновик · Enter для записи", "Draft · Enter to save")
                if self.canvas.bounds != self.canvas.proposal
                else tr("Enter сохраняет результат", "Enter saves the result")
            )
        self.size.setText(
            tr("Оригинал", "Original")
            + f"     {width} × {height}\n"
            + tr("Результат", "Output")
            + f"     {r - l} × {b - t}\n"
            + str(self.info[0] or "—")
        )
        if not self.saved_items:
            self.edits[self.loader.key] = self.canvas.bounds

    def reset(self):
        if self.canvas.bounds:
            self.record(self.canvas.bounds)
            self.change(self.canvas.proposal)

    def full(self):
        if self.canvas.bounds:
            self.record(self.canvas.bounds)
            self.change((0, 0, self.canvas.original.width(), self.canvas.original.height()))
