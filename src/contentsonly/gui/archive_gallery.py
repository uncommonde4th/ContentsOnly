"""Filter and act on the stored session inventory without running detection."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
    QListView, QListWidget, QListWidgetItem, QSpinBox, QStyledItemDelegate, QVBoxLayout,
)

from contentsonly import Status
from .archive_ui import button, thumbnail_image


class ThumbnailDelegate(QStyledItemDelegate):
    """Schedule only visible thumbnails and keep pixmaps on the GUI thread."""

    def __init__(self, gallery):
        super().__init__(gallery.grid)
        self.gallery = gallery

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        gallery = self.gallery
        row = index.row()
        if row in gallery.icons:
            gallery.icons.move_to_end(row)
            option.icon = gallery.icons[row]
            option.features |= option.ViewItemFeature.HasDecoration
            option.decorationSize = gallery.grid.iconSize()
        elif row not in gallery.jobs and not gallery.closed:
            gallery.jobs[row] = gallery.pool.submit(gallery.read_icon, row)


class Gallery(QDialog):
    loaded = Signal(int, QImage)

    def __init__(self, window):
        super().__init__(window)
        self.lang = t = window.lang
        self.setWindowTitle(t("Галерея результатов", "Result gallery"))
        self.resize(1060, 710)
        self.action = None
        self.records = window.batch.report.items
        self.states = []
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.jobs = {}
        self.icons = OrderedDict()
        self.closed = False
        self.loaded.connect(self.show_icon)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        self.filter = QComboBox()
        self.filter.addItems([
            t("Все", "All"), t("Автоматически", "Automatic"), t("На проверке", "To review"),
            t("Подтверждены", "Confirmed"), t("Отложены", "Deferred"),
            t("Полный кадр", "Full frame"), t("Ошибки", "Errors")
        ])
        top.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText(t("Поиск по имени файла", "Find by filename"))
        top.addWidget(self.search, 1)
        self.number = QSpinBox()
        self.number.setPrefix("№ ")
        self.number.setRange(1, len(self.records))
        top.addWidget(self.number)
        button(top, t("Перейти", "Go"), self.jump)
        button(top, t("Следующий на проверку", "Next pending"), self.next_pending)
        self.grid = QListWidget()
        self.delegate = ThumbnailDelegate(self)
        self.grid.setItemDelegate(self.delegate)
        self.grid.setViewMode(QListView.IconMode)
        self.grid.setSpacing(3)
        self.grid.setResizeMode(QListView.Adjust)
        self.grid.setMovement(QListView.Static)
        self.grid.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.grid.setIconSize(QSize(184, 130))
        self.grid.setGridSize(QSize(205, 194))
        self.grid.setUniformItemSizes(True)
        self.grid.setTextElideMode(Qt.ElideMiddle)
        layout.addWidget(self.grid)
        self.count = QLabel()
        layout.addWidget(self.count)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.buttons = {}
        for key, title in [
            ("open", t("Открыть", "Open")),
            ("confirm", t("Подтвердить", "Confirm")),
            ("full", t("Полный кадр", "Keep originals")),
            ("review", t("На проверку", "Return to review")),
            ("export", t("Экспорт ZIP", "Export ZIP")),
            ("folder", t("Показать папку", "Show folder")),
        ]:
            btn = button(row, title, lambda _, k=key: self.choose(k))
            self.buttons[key] = btn
        for index, record in enumerate(self.records):
            info = window.batch.rows[record.source.name]
            states = {0}
            if record.action.value in ("failed", "conflict"):
                states.add(6)
            elif record.status == Status.NEEDS_REVIEW:
                states.add(2)
                if window.settings.contains(window.editor.prefix + "deferred/" + info["id"]):
                    states.add(4)
            else:
                if record.status != Status.NOT_FOUND:
                    states.add(3 if info["decision"] else 1)
                if record.status == Status.UNCHANGED:
                    states.add(5)
            self.states.append(states)
            state = self.filter.itemText(max(states))
            if record.status == Status.NOT_FOUND:
                state = t("Не найдено", "Not found")
            caption = f"{index+1}  ·  {state}"
            item = QListWidgetItem(caption + "\n" + record.source.name)
            item.setSizeHint(QSize(201, 192))
            item.setToolTip(record.source.name + "\n" + caption)
            self.grid.addItem(item)
        self.buttons["review"].setToolTip(t("Сохранённые файлы переместятся в резервную папку",
                                             "Saved files will move to a backup folder"))
        self.filter.currentIndexChanged.connect(self.apply_filter)
        self.search.textChanged.connect(self.apply_filter)
        self.grid.itemSelectionChanged.connect(self.update_buttons)
        self.grid.itemDoubleClicked.connect(lambda _: self.choose("open"))
        self.apply_filter()
        last = window.settings.value(window.editor.prefix + "last_viewed")
        for index, record in enumerate(self.records):
            if last == record.source.name:
                self.number.setValue(index + 1)
                self.jump()
                break

    def read_icon(self, index):
        record = self.records[index]
        path = record.output or record.source
        try:
            image = thumbnail_image(str(path), 184, 130, path.stat().st_mtime_ns)
        except OSError:
            image = QImage()
        self.loaded.emit(index, image)

    def show_icon(self, index, image):
        self.jobs.pop(index, None)
        self.icons[index] = QIcon(QPixmap.fromImage(image))
        if len(self.icons) > 128:
            self.icons.popitem(last=False)
        self.grid.update(self.grid.model().index(index, 0))

    def done(self, result):
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        super().done(result)

    def apply_filter(self):
        for index, job in list(self.jobs.items()):
            if job.cancel():
                del self.jobs[index]
        self.grid.clearSelection()
        query = self.search.text().casefold()
        for i, record in enumerate(self.records):
            visible = self.filter.currentIndex() in self.states[i] and query in record.source.name.casefold()
            item = self.grid.item(i)
            item.setHidden(not visible)

        self.update_buttons()

    def selected(self):
        return sorted(self.grid.row(item) for item in self.grid.selectedItems() if not item.isHidden())

    def update_buttons(self):
        selected = self.selected()
        valid = bool(selected) and all(6 not in self.states[i] for i in selected)
        for key, btn in self.buttons.items():
            btn.setEnabled(valid)
        self.buttons["folder"].setEnabled(len(selected) == 1)
        self.buttons["open"].setEnabled(valid and len(selected) == 1)
        self.buttons["confirm"].setEnabled(valid and all(2 in self.states[i] for i in selected))
        self.buttons["review"].setEnabled(valid and all(2 not in self.states[i] for i in selected))
        self.count.setText(self.lang("Выбрано", "Selected") + f"  {len(selected)} / {len(self.records)}    ·    Ctrl / Shift")

    def jump(self):
        self.filter.setCurrentIndex(0)
        self.search.clear()
        self.grid.setCurrentRow(self.number.value() - 1, self.grid.selectionModel().SelectionFlag.ClearAndSelect)
        self.grid.scrollToItem(self.grid.currentItem())

    def next_pending(self):
        for step in range(1, len(self.records) + 1):
            index = (self.grid.currentRow() + step) % len(self.records)
            if 2 in self.states[index]:
                self.number.setValue(index + 1)
                self.jump()
                return
        self.filter.setCurrentIndex(2)

    def choose(self, key):
        if not self.buttons[key].isEnabled():
            return
        self.selection = [self.records[i] for i in self.selected()]
        if key == "folder":
            item = self.selection[0]
            QDesktopServices.openUrl(QUrl.fromLocalFile(str((item.output or item.source).parent)))
            return
        self.action = key
        self.accept()
