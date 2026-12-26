import logging
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from pathlib import Path
import threading
from copy import deepcopy
from queue import Empty, SimpleQueue
import cv2
from PIL import Image, ImageTk
import numpy as np

# Импортируем наши модули
from contentsonly import Calibration, ProcessorConfig, Profiles, Session
from contentsonly.reports import summarize
from contentsonly.io.safe_output import images, run_batch
from contentsonly.gui.calibration import CalibrationManager, CalibrationConfig
from contentsonly.image_processor import CalibratedImageProcessor, ProcessingConfig
from contentsonly.detectors.registry import Registry
from contentsonly.gui.manual_crop import ManualCropManager, ManualCropConfig

COPY_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


REVIEW_MESSAGES = {
    "multiple_predictions": "несколько объектов модели",
    "multiple_regions": "несколько областей",
    "detector_disagreement": "расхождение рамок",
    "frame_edge": "край кадра",
    "possible_text_outside": "возможен текст за рамкой",
    "uncertain_background": "неясные границы листа",
    "missing_document": "нет надёжной рамки",
    "unreliable_prediction": "ошибка детектора",
}


def session_stats(session, progress):
    """Adapt persisted decisions to the existing desktop review queue."""
    report = session.resume(progress=progress)
    stats = summarize(report.items)
    files = {f["name"]: f for f in session.info()["files"]}
    stats["processed"] = stats["saved"]
    stats["review"] = [
        dict(path=str(item.source), bounds=item.bounds, source_size=item.source_size,
             model=item.model, reasons=item.review_reasons, session=session.path,
             file_id=files[item.source.name]["id"], sha=files[item.source.name]["sha256"])
        for item in report.review]
    stats["issues"] = [dict(file=item.source.name, reason=str(item.diagnostics))
                       for item in report.items if item.action in ("conflict", "failed")]
    stats["fallbacks"] = [dict(message=d.message, code=d.code) for item in report.items for d in item.fallbacks]
    return stats


class DocumentScannerApp:
    def __init__(self, config=None, profile=None, *, restoring=False):
        self.profiles = None if restoring else Profiles(config)
        self.profile = profile
        self.profile_settings = self.profiles.resolve(profile) if self.profiles else ProcessorConfig()
        self.processing = False
        self.review_batches = []
        self.processing_config = ProcessingConfig()
        self.calibration_config = CalibrationConfig()
        self.calibration_manager = CalibrationManager(self.calibration_config)
        self.current_calibration_image = None

        # Ручная обрезка
        self.manual_crop_config = ManualCropConfig()
        self.manual_crop_manager = ManualCropManager(self.manual_crop_config, self.calibration_config, self.calibration_manager)
        self.manual_crop_manager.processing_config = self.processing_config
        self.current_manual_crop_image = None

        self.setup_gui()
        if self.profiles and (profile or self.profiles.defaults):
            self.apply_profile()

    def setup_gui(self):
        """Создает GUI с калибровкой"""
        self.root = tk.Tk()
        self.root.title("ContentsOnly Document Cropper")
        self.root.geometry("1600x1400")

        # Создаем notebook для вкладок
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        # Вкладка калибровки
        self.calibration_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.calibration_frame, text='🎯 Калибровка')

        # Вкладка ручной обрезки
        self.manual_crop_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.manual_crop_frame, text='✂️ Ручная обрезка')

        # Вкладка обработки
        self.processing_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.processing_frame, text='⚡ Обработка')

        self.setup_calibration_tab()
        self.setup_manual_crop_tab()
        self.setup_processing_tab()

        # Обновляем статус калибровки
        self.update_calibration_status()

    def setup_calibration_tab(self):
        """Настраивает вкладку калибровки"""
        # Установка шрифта с поддержкой Unicode
        self.font = ("DejaVu", 10)

        # Верхняя панель
        top_frame = ttk.Frame(self.calibration_frame)
        top_frame.pack(fill='x', padx=10, pady=10)

        # Верхняя панель
        top_frame = ttk.Frame(self.calibration_frame)
        top_frame.pack(fill='x', padx=10, pady=10)

        ttk.Label(top_frame, text="Папка для калибровки:", font = self.font).grid(row=0, column=0, sticky='w')
        self.calib_input_var = tk.StringVar()
        ttk.Entry(top_frame, textvariable=self.calib_input_var, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(top_frame, text="📁", command=self.browse_calibration_folder, width=3).grid(row=0, column=2)

        ttk.Button(top_frame, text="🔄 Загрузить изображения",
                  command=self.load_calibration_images).grid(row=1, column=0, columnspan=3, pady=10)

        # Область изображения
        self.image_frame = ttk.Frame(self.calibration_frame)
        self.image_frame.pack(fill='both', expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(self.image_frame, bg='gray')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # Нижняя панель управления
        bottom_frame = ttk.Frame(self.calibration_frame)
        bottom_frame.pack(fill='x', padx=10, pady=10)

        self.calib_status_var = tk.StringVar(value="Выберите папку и загрузите изображения")
        ttk.Label(bottom_frame, textvariable=self.calib_status_var).grid(row=0, column=0, columnspan=2, sticky='w')

        ttk.Button(bottom_frame, text="↶ Удалить последнюю точку",
                  command=self.remove_last_point).grid(row=1, column=0, pady=5)
        ttk.Button(bottom_frame, text="🗑️ Очистить все точки",
                  command=self.clear_points).grid(row=1, column=1, pady=5)
        ttk.Button(bottom_frame, text="💾 Сохранить калибровку",
                  command=self.save_calibration).grid(row=2, column=0, pady=5)
        ttk.Button(bottom_frame, text="⏭️ Следующее изображение",
                  command=self.next_calibration_image).grid(row=2, column=1, pady=5)

    def setup_manual_crop_tab(self):
        """Настраивает вкладку ручной обрезки"""

        # Верхняя панель
        top_frame = ttk.Frame(self.manual_crop_frame)
        top_frame.pack(fill='x', padx=10, pady=10)

        ttk.Label(top_frame, text="Папка с изображениями:").grid(row=0, column=0, sticky='w')
        self.manual_crop_input_var = tk.StringVar()
        ttk.Entry(top_frame, textvariable=self.manual_crop_input_var, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(top_frame, text="📁", command=self.browse_manual_crop_folder, width=3).grid(row=0, column=2)

        ttk.Label(top_frame, text="Папка для обрезанных:").grid(row=1, column=0, sticky='w', pady=5)
        self.manual_crop_output_var = tk.StringVar()
        ttk.Entry(top_frame, textvariable=self.manual_crop_output_var, width=50).grid(row=1, column=1, padx=5)
        ttk.Button(top_frame, text="📁", command=self.browse_manual_crop_output, width=3).grid(row=1, column=2)

        # Опция подсказки обрезки
        self.hint_enabled_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top_frame, text="💡 Подсказка обрезки (автоматическая установка точек)",
                       variable=self.hint_enabled_var,
                       command=self.on_hint_toggle).grid(row=2, column=0, columnspan=3, sticky='w', pady=5)

        # Опция перезаписи файлов
        self.manual_crop_overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top_frame, text="Перезаписывать существующие файлы",
                       variable=self.manual_crop_overwrite_var).grid(row=3, column=0, columnspan=3, sticky='w', pady=5)

        # Опция сжатия изображений
        compression_frame = ttk.Frame(top_frame)
        compression_frame.grid(row=4, column=0, columnspan=3, pady=5, sticky='w')
        ttk.Label(compression_frame, text="Сжатие JPEG:").grid(row=0, column=0, sticky='w')
        self.manual_crop_compression_var = tk.IntVar(value=85)  # По умолчанию 85 - хороший баланс
        compression_scale = ttk.Scale(compression_frame, from_=60, to=100,
                                     variable=self.manual_crop_compression_var,
                                     orient='horizontal', length=200)
        compression_scale.grid(row=0, column=1, padx=5)
        self.manual_crop_compression_label = ttk.Label(compression_frame, text="85%")
        self.manual_crop_compression_label.grid(row=0, column=2, padx=5)

        def update_manual_compression_label(*args):
            val = self.manual_crop_compression_var.get()
            self.manual_crop_compression_label.config(text=f"{val}%")

        self.manual_crop_compression_var.trace_add('write', update_manual_compression_label)
        update_manual_compression_label()  # Инициализируем

        ttk.Button(top_frame, text="🔄 Загрузить изображения",
                  command=self.load_manual_crop_images).grid(row=5, column=0, columnspan=3, pady=10)

        ttk.Button(top_frame, text="Проверить очередь", command=self.open_review).grid(
            row=5, column=3, padx=5)

        # Область изображения
        self.manual_crop_image_frame = ttk.Frame(self.manual_crop_frame)
        self.manual_crop_image_frame.pack(fill='both', expand=True, padx=10, pady=10)

        self.manual_crop_canvas = tk.Canvas(self.manual_crop_image_frame, bg='gray')
        self.manual_crop_canvas.pack(fill='both', expand=True)

        # Привязываем события для интерактивных точек
        self.manual_crop_canvas.bind("<Button-1>", self.on_manual_crop_canvas_click)
        self.manual_crop_canvas.bind("<B1-Motion>", self.on_manual_crop_canvas_drag)
        self.manual_crop_canvas.bind("<ButtonRelease-1>", self.on_manual_crop_canvas_release)
        self.manual_crop_canvas.bind("<Motion>", self.on_manual_crop_canvas_motion)

        # Нижняя панель управления
        bottom_frame = ttk.Frame(self.manual_crop_frame)
        bottom_frame.pack(fill='x', padx=10, pady=10, side='bottom', before=self.manual_crop_image_frame)

        self.manual_crop_status_var = tk.StringVar(value="Выберите папку и загрузите изображения")
        ttk.Label(bottom_frame, textvariable=self.manual_crop_status_var).grid(row=0, column=0, columnspan=3, sticky='w')

        # Кнопки управления
        button_frame = ttk.Frame(bottom_frame)
        button_frame.grid(row=1, column=0, columnspan=3, pady=5)

        ttk.Button(button_frame, text="↶ Удалить последнюю точку",
                  command=self.remove_last_manual_point).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="🗑️ Очистить все точки",
                  command=self.clear_manual_points).grid(row=0, column=1, padx=5)
        ttk.Button(button_frame, text="💡 Применить подсказку",
                  command=self.apply_hint).grid(row=0, column=2, padx=5)

        ttk.Button(button_frame, text="⏮️ Предыдущее",
                  command=self.previous_manual_crop_image).grid(row=1, column=0, padx=5, pady=5)
        ttk.Button(button_frame, text="💾 Сохранить результат",
                  command=self.save_manual_crop).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(button_frame, text="⏭️ Следующее",
                  command=self.next_manual_crop_image).grid(row=1, column=2, padx=5, pady=5)

        self.full_frame_btn = ttk.Button(button_frame, text="Сохранить полный кадр",
                                         command=lambda: self.save_manual_crop(full_frame=True))
        self.full_frame_btn.grid(row=2, column=1, pady=4)

    def setup_processing_tab(self):
        """Настраивает вкладку обработки"""
        main_frame = ttk.Frame(self.processing_frame, padding="20")
        main_frame.pack(fill='both', expand=True)

        ttk.Label(main_frame, text="Папка для обработки:", font=("Arial", 12)).grid(row=0, column=0, sticky='w', pady=5)
        self.process_input_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.process_input_var, width=50).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(main_frame, text="📁", command=self.browse_process_folder, width=3).grid(row=0, column=2, pady=5)

        ttk.Label(main_frame, text="Папка для результатов:").grid(row=1, column=0, sticky='w', pady=5)
        self.process_output_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.process_output_var, width=50).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(main_frame, text="📁", command=self.browse_process_output, width=3).grid(row=1, column=2, pady=5)

        # Новая галочка "Обрезать фотографии" (включена по умолчанию)
        self.enable_cropping_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(main_frame, text="✂️ Обрезать фотографии (требуется калибровка)",
                       variable=self.enable_cropping_var,
                       command=self.on_cropping_toggle).grid(row=2, column=0, columnspan=3, pady=5, sticky='w')

        registry = Registry()
        self.model_keys = ["auto", *registry.available()]
        labels = ["Auto · Seg62 → Pose → OpenCV"]
        labels.extend(f"{registry.manifests[key].name} ({key}, {registry.manifests[key].runtime})" for key in self.model_keys[1:])
        ttk.Label(main_frame, text="Детектор документа").grid(row=6, column=0, sticky="w")
        self.model_choice = ttk.Combobox(main_frame, values=labels, state="readonly", width=42)
        self.model_choice.current(0)
        self.model_choice.grid(row=6, column=1, pady=5)
        self.model_choice.bind("<<ComboboxSelected>>", self.select_model)
        self.model_status = tk.StringVar(value=" ".join(
            f"{path} — {reason}" for path, reason in registry.errors.items()))
        ttk.Label(main_frame, textvariable=self.model_status, wraplength=680).grid(
            row=11, column=0, columnspan=3, sticky="w")

        # Статус калибровки
        self.process_status_var = tk.StringVar(value="❌ Калибровка не выполнена")
        ttk.Label(main_frame, textvariable=self.process_status_var, font=("Arial", 10)).grid(row=3, column=0, columnspan=3, pady=10)

        # Опция перезаписи файлов
        self.process_overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(main_frame, text="Перезаписывать существующие файлы",
                       variable=self.process_overwrite_var).grid(row=4, column=0, columnspan=3, pady=5, sticky='w')

        # Опция сжатия изображений
        compression_frame = ttk.Frame(main_frame)
        compression_frame.grid(row=5, column=0, columnspan=3, pady=5, sticky='w')
        ttk.Label(compression_frame, text="Сжатие JPEG:").grid(row=0, column=0, sticky='w')
        self.process_compression_var = tk.IntVar(value=85)  # По умолчанию 85 - хороший баланс
        compression_scale = ttk.Scale(compression_frame, from_=60, to=100,
                                     variable=self.process_compression_var,
                                     orient='horizontal', length=200)
        compression_scale.grid(row=0, column=1, padx=5)
        self.process_compression_label = ttk.Label(compression_frame, text="85%")
        self.process_compression_label.grid(row=0, column=2, padx=5)

        def update_compression_label(*args):
            val = self.process_compression_var.get()
            self.process_compression_label.config(text=f"{val}%")
            # Обновляем качество в конфигурации
            self.processing_config.jpeg_quality = val

        self.process_compression_var.trace_add('write', update_compression_label)
        update_compression_label()  # Инициализируем

        self.process_btn = ttk.Button(main_frame, text="🚀 НАЧАТЬ ОБРАБОТКУ",
                                    command=self.start_processing)
        self.process_btn.grid(row=7, column=0, columnspan=3, pady=20)

        self.review_btn = ttk.Button(main_frame, text="Проверить очередь", command=self.open_review,
                                     state="disabled")
        self.review_btn.grid(row=12, column=0, columnspan=3, pady=8)

        # Прогресс-бар
        self.progress_var = tk.StringVar(value="")
        ttk.Label(main_frame, textvariable=self.progress_var).grid(row=8, column=0, columnspan=3, pady=5)

        self.progress_bar = ttk.Progressbar(main_frame, mode='determinate')
        self.progress_bar.grid(row=9, column=0, columnspan=3, sticky='ew', padx=20, pady=5)

        self.progress_filename_var = tk.StringVar(value="")
        ttk.Label(main_frame, textvariable=self.progress_filename_var, font=("Arial", 9)).grid(row=10, column=0, columnspan=3, pady=2)

        controls = ttk.Frame(main_frame)
        controls.grid(row=13, column=0, columnspan=3)
        self.profile_choice = ttk.Combobox(controls, state="readonly", width=18)
        if self.profiles:
            self.profile_choice.configure(values=["(defaults)", *self.profiles.named])
            self.profile_choice.set(self.profile or "(defaults)")
            self.profile_choice.bind("<<ComboboxSelected>>", self.apply_profile)
            self.profile_choice.pack(side="left")
            ttk.Button(controls, text="Save profile", command=self.save_profile).pack(side="left")
        ttk.Button(controls, text="New crop session", command=self.create_session).pack(side="left")
        ttk.Button(controls, text="Open and resume", command=self.open_session).pack(side="left")

    def apply_profile(self, event=None):
        try:
            name = self.profile_choice.get() if self.profile_choice.current() > 0 else None
            settings = self.profiles.resolve(name)
            registry = Registry(settings.model_dir)
            if settings.model != "auto" and settings.model not in registry.manifests:
                raise ValueError(f"Unknown model: {settings.model}")
        except Exception as exc:
            self.profile_choice.set(self.profile or "(defaults)")
            messagebox.showerror("Profile", str(exc))
            return
        if name is None and not self.profiles.defaults:
            settings = ProcessorConfig(jpeg_quality=85)
        self.profile, self.profile_settings = name, settings
        self.model_keys = list(dict.fromkeys(["auto", *registry.available(), settings.model]))
        self.model_choice.configure(values=["Auto"] + [
            f"{registry.manifests[k].name} ({k}, {registry.manifests[k].runtime})" for k in self.model_keys[1:]])
        self.model_choice.current(self.model_keys.index(settings.model))
        self.select_model()
        self.processing_config.model_dir = settings.model_dir
        self.processing_config.strict = settings.strict
        self.processing_config.device = settings.device
        self.process_compression_var.set(settings.jpeg_quality)
        self.update_calibration_status()

    def current_settings(self):
        calibration = self.profile_settings.calibration
        if self.calibration_manager.is_complete():
            calibration = Calibration.capture(self.calibration_manager.config)
        config = self.processing_config
        return ProcessorConfig(config.model, config.device, config.model_dir, config.strict,
                               jpeg_quality=config.jpeg_quality, calibration=calibration)

    def save_profile(self):
        name = simpledialog.askstring("Save profile", "New profile name", parent=self.root)
        if name:
            try:
                self.profiles.save(name, self.current_settings())
                self.profile_choice.configure(values=["(defaults)", *self.profiles.named])
                self.profile_choice.set(name)
                self.apply_profile()
            except Exception as exc:
                messagebox.showerror("Profile", str(exc))

    def create_session(self):
        if self.processing:
            return
        if self.process_overwrite_var.get() or not self.enable_cropping_var.get():
            messagebox.showerror("Session", "Enable cropping and turn off overwrite first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".db")
        if path:
            try:
                self.start_processing(Path(path), self.current_settings(), create=True)
            except Exception as exc:
                messagebox.showerror("Session", str(exc))

    def open_session(self, path=None):
        if self.processing:
            return
        path = path or filedialog.askopenfilename()
        if not path:
            return
        try:
            with Session(path) as session:
                self.process_input_var.set(str(session.source))
                self.process_output_var.set(str(session.destination))
                settings = session.config
                path = session.path
            manager = self.manual_crop_manager
            if (manager.review and manager.review[0].get("session") == path
                    and len(manager.saved_indices) < len(manager.review)):
                self.open_review()
                return
            self.notebook.select(self.processing_frame)
            self.enable_cropping_var.set(True)
            self.process_overwrite_var.set(False)
            self.start_processing(path, settings)
        except Exception as exc:
            messagebox.showerror("Session", str(exc))

    def select_model(self, event=None):
        self.processing_config.model = self.model_keys[self.model_choice.current()]
        self.manual_crop_manager._hint_processor = None
        self.model_status.set("")

    def on_cropping_toggle(self):
        self.update_calibration_status()

    def browse_calibration_folder(self):
        folder = filedialog.askdirectory(title="Выберите папку для калибровки")
        if folder:
            self.calib_input_var.set(folder)

    def browse_process_folder(self):
        folder = filedialog.askdirectory(title="Выберите папку для обработки")
        if folder:
            self.process_input_var.set(folder)
            output_path = Path(folder).parent / f"{Path(folder).name}_cropped"
            self.process_output_var.set(str(output_path))

    def browse_process_output(self):
        folder = filedialog.askdirectory(title="Выберите папку для результатов")
        if folder:
            self.process_output_var.set(folder)

    def browse_manual_crop_folder(self):
        folder = filedialog.askdirectory(title="Выберите папку с изображениями для обрезки")
        if folder:
            self.manual_crop_input_var.set(folder)
            output_path = Path(folder).parent / f"{Path(folder).name}_cropped"
            self.manual_crop_output_var.set(str(output_path))

    def browse_manual_crop_output(self):
        folder = filedialog.askdirectory(title="Выберите папку для обрезанных изображений")
        if folder:
            self.manual_crop_output_var.set(folder)

    def load_calibration_images(self):
        """Загружает изображения для калибровки"""
        if not self.calib_input_var.get():
            messagebox.showerror("Ошибка", "Выберите папку для калибровки!")
            return

        if self.calibration_manager.load_images_from_folder(self.calib_input_var.get()):
            self.next_calibration_image()
        else:
            self.current_calibration_image = None
            self.canvas.delete("all")
            self.calib_status_var.set("Нет изображений")
            messagebox.showerror("Ошибка", "\n".join(self.calibration_manager.read_errors)
                                 or "В папке нет изображений для калибровки!")

    def next_calibration_image(self):
        """Загружает следующее изображение для калибровки"""
        result = self.calibration_manager.get_next_calibration_image()
        if self.calibration_manager.read_errors:
            messagebox.showwarning("Ошибки чтения", "\n".join(self.calibration_manager.read_errors))
        if result is None:
            self.current_calibration_image = None
            self.canvas.delete("all")
            self.calib_status_var.set("Конец списка")
            messagebox.showinfo("Информация", "Конец списка изображений для калибровки")
            return

        image, filename = result
        self.current_calibration_image = image
        self.display_calibration_image(image)

        current, total = self.calibration_manager.get_progress()

        if isinstance(filename, bytes):
            filename = filename.decode("utf-8", errors="replace")

        self.calib_status_var.set(f"Изображение {current}/{total}: {filename} - Отметьте 4 угла документа")

    def display_calibration_image(self, image: np.ndarray):
        """Отображает изображение на canvas"""
        annotated = self.calibration_manager.get_annotated_image()
        image_rgb = cv2.cvtColor(image if annotated is None else annotated, cv2.COLOR_BGR2RGB)

        # Конвертируем в PIL Image
        pil_image = Image.fromarray(image_rgb)

        # Масштабируем для отображения
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        if canvas_width > 1 and canvas_height > 1:
            # Масштабируем сохраняя пропорции
            img_ratio = pil_image.width / pil_image.height
            canvas_ratio = canvas_width / canvas_height

            if img_ratio > canvas_ratio:
                new_width = canvas_width
                new_height = max(1, int(canvas_width / img_ratio))
            else:
                new_height = canvas_height
                new_width = max(1, int(canvas_height * img_ratio))

            pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        self.photo = ImageTk.PhotoImage(pil_image)
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2, image=self.photo, anchor='center')

        # Сохраняем размеры для преобразования координат
        self.display_scale_x = image.shape[1] / pil_image.width
        self.display_scale_y = image.shape[0] / pil_image.height
        self.display_offset_x = (canvas_width - pil_image.width) // 2
        self.display_offset_y = (canvas_height - pil_image.height) // 2

    def on_canvas_click(self, event):
        """Обработчик клика по canvas"""
        if self.current_calibration_image is None:
            return

        # Убеждаемся что размеры для преобразования координат инициализированы
        if not hasattr(self, 'display_scale_x') or not hasattr(self, 'display_scale_y'):
            # Если еще не инициализированы, обновляем отображение
            self.display_calibration_image(self.current_calibration_image)

        # Преобразуем координаты canvas в координаты изображения
        x_img = int((event.x - self.display_offset_x) * self.display_scale_x)
        y_img = int((event.y - self.display_offset_y) * self.display_scale_y)

        # Проверяем что клик внутри изображения
        if (0 <= x_img < self.current_calibration_image.shape[1] and
            0 <= y_img < self.current_calibration_image.shape[0]):

            self.calibration_manager.add_point(x_img, y_img)

            # Обновляем отображение
            self.display_calibration_image(self.current_calibration_image)

    def remove_last_point(self):
        """Удаляет последнюю точку"""
        self.calibration_manager.remove_last_point()
        if self.current_calibration_image is not None:
            self.display_calibration_image(self.current_calibration_image)

    def clear_points(self):
        """Очищает все точки"""
        self.calibration_manager.clear_points()
        if self.current_calibration_image is not None:
            self.display_calibration_image(self.current_calibration_image)

    def save_calibration(self):
        """Сохраняет калибровку"""
        if self.calibration_manager.save_calibration():
            self.calibration_config = self.calibration_manager.config
            self.manual_crop_manager.calibration_config = self.calibration_config
            messagebox.showinfo("Успех", "Калибровка сохранена! Теперь можно обрабатывать изображения.")
            self.update_calibration_status()
        else:
            messagebox.showerror("Ошибка", "Нужно отметить 4 точки для сохранения калибровки!")

    def update_calibration_status(self):
        """Обновляет статус калибровки"""
        if self.processing:
            self.process_btn.config(state="disabled")
            return
        if self.enable_cropping_var.get():
            # Если обрезка включена, проверяем калибровку
            if self.calibration_manager.is_complete() or self.profile_settings.calibration:
                self.process_status_var.set("✅ Калибровка выполнена")
                self.process_btn.config(state='normal')
            else:
                self.process_status_var.set("❌ Калибровка не выполнена (отметьте 4 угла на калибровочных изображениях)")
                self.process_btn.config(state='disabled')
        else:
            # Если обрезка отключена, кнопка всегда активна
            self.process_status_var.set("✅ Обрезка отключена (JPEG будут перекодированы, остальные файлы скопированы)")
            self.process_btn.config(state='normal')

    def start_processing(self, session_path=None, settings=None, *, create=False):
        """Запускает обработку изображений"""
        if self.processing:
            return
        # Проверка только если обрезка включена
        if (not session_path and self.enable_cropping_var.get() and not self.calibration_manager.is_complete()
                and not self.profile_settings.calibration):
            messagebox.showerror("Ошибка", "Сначала выполните калибровку или отключите опцию 'Обрезать фотографии'!")
            return

        if not self.process_input_var.get():
            messagebox.showerror("Ошибка", "Выберите папку для обработки!")
            return

        if not self.process_output_var.get():
            messagebox.showerror("Ошибка", "Выберите папку для результатов!")
            return

        # Snapshot settings on the Tk thread. Do not copy the full calibration image.
        source = self.process_input_var.get()
        output = self.process_output_var.get()
        crop = self.enable_cropping_var.get()
        overwrite = self.process_overwrite_var.get()
        config = deepcopy(self.processing_config)
        manager = CalibrationManager(deepcopy(self.calibration_config))
        manager.calibration_cells = deepcopy(self.calibration_manager.calibration_cells)
        if settings:
            config.jpeg_quality = settings.jpeg_quality
        elif crop and self.profile_settings.calibration and not manager.is_complete():
            self.profile_settings.calibration.apply(manager.config)
        events = SimpleQueue()

        def progress(current, total, filename):
            events.put(("progress", (current, total, filename)))

        def worker():
            try:
                if session_path:
                    with (Session.create(session_path, source, output, settings) if create
                          else Session(session_path)) as session:
                        if not create and (str(session.source), str(session.destination), session.config) != (
                                source, output, settings):
                            raise ValueError("Session changed before processing")
                        stats = session_stats(session, progress)
                elif crop:
                    processor = CalibratedImageProcessor(config, manager.config)
                    stats = processor.process_folder(source, output, manager, progress, overwrite)
                else:
                    files = images(source, COPY_EXTENSIONS)
                    stats = run_batch(files, output, None, config.jpeg_quality, overwrite, progress)
            except Exception as exc:
                events.put(("error", str(exc)))
            else:
                events.put(("done", stats))

        def poll():
            try:
                while True:
                    kind, value = events.get_nowait()
                    if kind != "progress":
                        break
                    current, total, filename = value
                    percent = int(current * 100 / total)
                    self.progress_bar["value"] = percent
                    self.progress_var.set(f"Обработка: {current}/{total} ({percent}%)")
                    self.progress_filename_var.set(f"Текущий файл: {filename}")
            except Empty:
                self.root.after(40, poll)
                return

            self.processing = False
            if crop:
                self.model_choice.config(state="readonly")
            self.update_calibration_status()
            self.progress_var.set("")
            self.progress_filename_var.set("")
            self.progress_bar["value"] = 100 if kind == "done" else 0
            if kind == "error":
                messagebox.showerror("Ошибка", f"Ошибка обработки: {value}")
                return

            stats = value
            action = "Обрезано" if crop else "Скопировано или перекодировано"
            success_message = f"{action}: {stats['processed']} файлов\nОшибок: {stats['failed']}"
            if stats.get("models"):
                used = ", ".join(f"{name} × {count}" for name, count in stats["models"].items())
                detail = f"Использовано: {used}"
                if stats.get("runtimes"):
                    detail += " · " + ", ".join(stats["runtimes"])
                reasons = dict.fromkeys(note["message"] or note["code"] for note in stats.get("fallbacks", []))
                if reasons:
                    detail += "\nПереход на резерв: " + " · ".join(list(reasons)[:3])
                self.model_status.set(detail)
                success_message += "\n" + detail
            if stats["skipped"]:
                success_message += f"\nПропущено: {stats['skipped']}"
            if session_path:
                self.review_batches[:] = [batch for batch in self.review_batches
                                          if batch[0][0].get("session") != session_path]
                success_message += f"\nSession totals · {session_path} · {settings.model}"
            if stats.get("review"):
                self.review_batches.append((stats["review"], source, output, config.jpeg_quality))
                self.review_btn.config(state="normal")
                success_message += (f"\nТребуют проверки: {len(stats['review'])}. Файлы не записаны."
                                    "\nНажмите «Проверить очередь».")
            if stats["issues"]:
                for issue in stats["issues"]:
                    logging.getLogger(__name__).debug(f"{issue['file']}: {issue['reason']}")
                success_message += "\n" + "\n".join(
                    f"{issue['file']}: {issue['reason']}" for issue in stats["issues"][:10])
                if len(stats["issues"]) > 10:
                    success_message += f"\nЕщё сообщений: {len(stats['issues']) - 10}"
            notify = messagebox.showwarning if stats["issues"] or stats.get("review") or stats.get("fallbacks") else messagebox.showinfo
            notify("Обработка завершена",
                              f"{success_message}\n"
                              f"Папка с результатами:\n{output}")

        self.processing = True
        if crop:
            self.model_choice.config(state="disabled")
            self.model_status.set("")
        self.update_calibration_status()
        self.progress_bar["value"] = 0
        self.progress_var.set("Обработка...")
        try:
            threading.Thread(target=worker, daemon=True).start()
        except RuntimeError as exc:
            events.put(("error", str(exc)))
        self.root.after(40, poll)

    def copy_images_without_cropping(self, input_folder, output_folder, progress_callback=None, overwrite=False):
        files = images(input_folder, COPY_EXTENSIONS)
        return run_batch(files, output_folder, None, self.process_compression_var.get(),
                         overwrite, progress_callback)

    def open_review(self):
        manager = self.manual_crop_manager
        if manager.review and len(manager.saved_indices) < len(manager.review):
            self.notebook.select(self.manual_crop_frame)
            if manager.current_path is None:
                manager.current_index = 0
                manager.skipped_indices.clear()
                manager.revisited.clear()
                self._show_manual(manager.get_next_image())
            return
        if not self.review_batches:
            messagebox.showinfo("Проверка", "Очередь пуста")
            return
        if manager.current_path and not messagebox.askyesno(
                "Проверка", "Заменить текущий ручной список? Несохранённые точки будут потеряны."):
            return
        entries, source, output, quality = self.review_batches.pop(0)
        manager.load_review(entries)
        self.manual_crop_input_var.set(source)
        self.manual_crop_output_var.set(output)
        self.manual_crop_compression_var.set(quality)
        self.manual_crop_overwrite_var.set(False)
        self.notebook.select(self.manual_crop_frame)
        self.root.update_idletasks()
        self._show_manual(manager.get_next_image())

    def load_manual_crop_images(self):
        """Загружает изображения для ручной обрезки"""
        if not self.manual_crop_input_var.get():
            messagebox.showerror("Ошибка", "Выберите папку с изображениями!")
            return

        manager = self.manual_crop_manager
        if manager.review and len(manager.saved_indices) < len(manager.review):
            if not messagebox.askyesno("Проверка", "Удалить текущую очередь без сохранения оставшихся снимков?"):
                return
        if manager.load_images_from_folder(self.manual_crop_input_var.get()):
            self._show_manual(manager.get_next_image())
        else:
            self.current_manual_crop_image = None
            self.manual_crop_canvas.delete("all")
            self.manual_crop_status_var.set("Нет изображений")
            messagebox.showerror("Ошибка", "\n".join(manager.read_errors) or "В папке нет изображений!")

    def next_manual_crop_image(self):
        self.manual_crop_manager.skip_current_image()
        self._show_manual(self.manual_crop_manager.get_next_image())

    def previous_manual_crop_image(self):
        self._show_manual(self.manual_crop_manager.get_previous_image(), previous=True)

    def _show_manual(self, result, previous=False):
        manager = self.manual_crop_manager
        if manager.read_errors:
            messagebox.showwarning("Ошибки чтения", "\n".join(manager.read_errors))
        current, total = manager.get_progress()
        if result is None:
            if previous:
                messagebox.showinfo("Информация", "Нет предыдущего доступного изображения")
                return
            self.current_manual_crop_image = None
            self.manual_crop_canvas.delete("all")
            summary = f"Конец списка. Сохранено: {current}/{total}"
            if manager.review and current == total and not self.review_batches:
                self.review_btn.config(state="disabled")
            self.manual_crop_status_var.set(summary)
            messagebox.showinfo("Информация", summary)
            return

        image, filename = result
        self.current_manual_crop_image = image
        self.display_manual_crop_image(image)
        if manager.review:
            entry = manager.review[manager.current_index]
            codes = entry["reasons"]
            reasons = ", ".join(REVIEW_MESSAGES[c] for c in codes if c in REVIEW_MESSAGES)
            self.manual_crop_status_var.set(
                f"Проверка {current + 1}/{total} · {filename} · {entry.get('model') or ''} · {reasons}\n"
                "Жёлтая рамка будет сохранена. Исправьте её или сохраните полный кадр.")
            return
        if self.hint_enabled_var.get():
            def suggest():
                if (manager.current_image is image and self.hint_enabled_var.get()
                        and not manager.current_points):
                    self.apply_hint()
            self.root.after(100, suggest)
        self.manual_crop_status_var.set(f"Сохранено: {current}/{total} | Текущее: {filename}")

    def display_manual_crop_image(self, image: np.ndarray):
        """Отображает изображение на canvas для ручной обрезки"""
        # Обновляем canvas чтобы получить правильные размеры
        self.manual_crop_canvas.update_idletasks()

        annotated = self.manual_crop_manager.get_annotated_image()
        image_rgb = cv2.cvtColor(image if annotated is None else annotated, cv2.COLOR_BGR2RGB)

        # Конвертируем в PIL Image
        pil_image = Image.fromarray(image_rgb)

        # Масштабируем для отображения
        canvas_width = self.manual_crop_canvas.winfo_width()
        canvas_height = self.manual_crop_canvas.winfo_height()

        # Если canvas еще не инициализирован, используем размеры по умолчанию
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 600
            canvas_height = 400

        # Масштабируем сохраняя пропорции
        img_ratio = pil_image.width / pil_image.height
        canvas_ratio = canvas_width / canvas_height

        if img_ratio > canvas_ratio:
            new_width = canvas_width
            new_height = max(1, int(canvas_width / img_ratio))
        else:
            new_height = canvas_height
            new_width = max(1, int(canvas_height * img_ratio))

        pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        self.manual_crop_photo = ImageTk.PhotoImage(pil_image)
        self.manual_crop_canvas.delete("all")
        self.manual_crop_canvas.create_image(canvas_width // 2, canvas_height // 2,
                                            image=self.manual_crop_photo, anchor='center')

        # Сохраняем размеры для преобразования координат
        self.manual_crop_display_scale_x = image.shape[1] / pil_image.width
        self.manual_crop_display_scale_y = image.shape[0] / pil_image.height
        self.manual_crop_display_offset_x = (canvas_width - pil_image.width) // 2
        self.manual_crop_display_offset_y = (canvas_height - pil_image.height) // 2

    def on_manual_crop_canvas_click(self, event):
        """Обработчик клика по canvas для ручной обрезки"""
        if self.current_manual_crop_image is None:
            return

        # Убеждаемся что размеры для преобразования координат инициализированы
        if not hasattr(self, 'manual_crop_display_scale_x') or not hasattr(self, 'manual_crop_display_scale_y'):
            self.display_manual_crop_image(self.current_manual_crop_image)

        # Преобразуем координаты canvas в координаты изображения
        x_img = int((event.x - self.manual_crop_display_offset_x) * self.manual_crop_display_scale_x)
        y_img = int((event.y - self.manual_crop_display_offset_y) * self.manual_crop_display_scale_y)

        # Проверяем что клик внутри изображения
        if (0 <= x_img < self.current_manual_crop_image.shape[1] and
            0 <= y_img < self.current_manual_crop_image.shape[0]):

            # Пробуем начать перетаскивание существующей точки
            if not self.manual_crop_manager.start_drag(x_img, y_img):
                # Если не попали в точку, добавляем новую (если их меньше 4)
                if len(self.manual_crop_manager.current_points) < 4:
                    self.manual_crop_manager.add_point(x_img, y_img)

            # Обновляем отображение
            self.display_manual_crop_image(self.current_manual_crop_image)

    def on_manual_crop_canvas_drag(self, event):
        """Обработчик перетаскивания на canvas"""
        if self.current_manual_crop_image is None:
            return

        # Преобразуем координаты
        x_img = int((event.x - self.manual_crop_display_offset_x) * self.manual_crop_display_scale_x)
        y_img = int((event.y - self.manual_crop_display_offset_y) * self.manual_crop_display_scale_y)

        # Обновляем позицию точки
        self.manual_crop_manager.update_drag(x_img, y_img)

        # Обновляем отображение
        self.display_manual_crop_image(self.current_manual_crop_image)

    def on_manual_crop_canvas_release(self, event):
        """Обработчик отпускания кнопки мыши"""
        self.manual_crop_manager.end_drag()
        if self.current_manual_crop_image is not None:
            self.display_manual_crop_image(self.current_manual_crop_image)

    def on_manual_crop_canvas_motion(self, event):
        """Обработчик движения мыши для подсветки точек"""
        if self.current_manual_crop_image is None:
            return

        # Преобразуем координаты
        x_img = int((event.x - self.manual_crop_display_offset_x) * self.manual_crop_display_scale_x)
        y_img = int((event.y - self.manual_crop_display_offset_y) * self.manual_crop_display_scale_y)

        # Сохраняем предыдущий hover индекс
        old_hover = self.manual_crop_manager.hover_point_index

        # Обновляем hover
        self.manual_crop_manager.update_hover(x_img, y_img)

        # Обновляем отображение только если изменился hover
        if old_hover != self.manual_crop_manager.hover_point_index:
            if self.current_manual_crop_image is not None:
                self.display_manual_crop_image(self.current_manual_crop_image)

    def remove_last_manual_point(self):
        """Удаляет последнюю точку"""
        self.manual_crop_manager.remove_last_point()
        if self.current_manual_crop_image is not None:
            self.display_manual_crop_image(self.current_manual_crop_image)

    def clear_manual_points(self):
        """Очищает все точки"""
        self.manual_crop_manager.clear_points()
        if self.current_manual_crop_image is not None:
            self.display_manual_crop_image(self.current_manual_crop_image)

    def apply_hint(self):
        """Применяет подсказку обрезки"""
        if self.current_manual_crop_image is None:
            return

        suggested_points = self.manual_crop_manager.get_suggested_points()
        manager = self.manual_crop_manager
        if not manager.review and manager.hint_source:
            self.manual_crop_status_var.set(manager.hint_source)
        if suggested_points:
            self.manual_crop_manager.set_points(suggested_points)
            self.display_manual_crop_image(self.current_manual_crop_image)
        # Не показываем сообщение если подсказка недоступна - это нормально

    def on_hint_toggle(self):
        """Обработчик переключения опции подсказки"""
        # Если включили подсказку и есть текущее изображение, применяем
        if self.hint_enabled_var.get() and self.current_manual_crop_image is not None:
            if len(self.manual_crop_manager.current_points) == 0:
                self.apply_hint()
            else:
                # Если точки уже есть, переприменяем подсказку
                self.apply_hint()

    def save_manual_crop(self, full_frame=False):
        """Сохраняет обрезанное изображение"""
        if not full_frame and len(self.manual_crop_manager.current_points) != 4:
            messagebox.showerror("Ошибка", "Нужно отметить 4 точки для сохранения!")
            return

        if not self.manual_crop_output_var.get():
            messagebox.showerror("Ошибка", "Выберите папку для сохранения!")
            return

        manager = self.manual_crop_manager
        if manager.current_path is None:
            messagebox.showerror("Ошибка", "Нет текущего изображения!")
            return
        target = Path(self.manual_crop_output_var.get()) / manager.current_path.name
        entry = None
        if isinstance(manager.review, list) and manager.review:
            entry = manager.review[manager.current_index]
        if isinstance(entry, dict) and entry.get("session"):
            try:
                with Session(entry["session"]) as session:
                    # Only compare directories. Session.confirm derives the actual target from the file ID.
                    if target.parent.resolve() != session.destination:
                        raise ValueError("Use the session output directory")
                    bounds = None
                    if not full_frame:
                        x, y, w, h = cv2.boundingRect(np.asarray(manager.current_points, np.int32))
                        bounds = (x, y, x + w, y + h)
                    session.confirm(entry["file_id"], bounds)
            except Exception as exc:
                messagebox.showerror("Session", str(exc))
                return
            manager.mark_saved()
            self._show_manual(manager.get_next_image())
            return
        overwrite = self.manual_crop_overwrite_var.get()
        if not overwrite and target.exists():
            messagebox.showwarning("Пропущено", f"Файл уже существует: {target.name}")
            return
        if full_frame:
            saved = manager.save_full_frame(target, overwrite)
        else:
            saved = manager.save_crop(target, self.manual_crop_compression_var.get(), overwrite)
        if not saved:
            messagebox.showerror("Ошибка", manager.last_error)
            return
        if manager.save_warning:
            messagebox.showwarning("Калибровка", manager.save_warning)
        if manager.calibration_manager is not None:
            self.calibration_config = manager.calibration_manager.config
            self.update_calibration_status()
        self._show_manual(manager.get_next_image())


def main(session=None, config=None, profile=None):
    if session:
        with Session(session):
            pass
    app = DocumentScannerApp(config, profile, restoring=bool(session))
    if session:
        app.root.after_idle(lambda: app.open_session(session))
    app.root.mainloop()

if __name__ == "__main__":
    main()
