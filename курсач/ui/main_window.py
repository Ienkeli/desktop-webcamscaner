import time
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
from PIL import Image

from config import AppConfig
from core.detector import PoseDetector
from services.exporter import TelemetryExporter


class PoseRecognitionWindow(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title(AppConfig.APP_TITLE)
        self.geometry(f"{AppConfig.WINDOW_WIDTH}x{AppConfig.WINDOW_HEIGHT}")
        self.minsize(AppConfig.MIN_WIDTH, AppConfig.MIN_HEIGHT)

        self.detector = PoseDetector()
        self.exporter = TelemetryExporter()

        self.cap = None
        self.is_running = False
        self.current_frame = None
        self.prev_time = 0.0

        self._init_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _init_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # левая панель с кнопками
        self.sidebar = ctk.CTkFrame(self, width=290, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        ctk.CTkLabel(
            self.sidebar,
            text="ПАНЕЛЬ УПРАВЛЕНИЯ",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(pady=(20, 15), padx=20)

        ctk.CTkLabel(
            self.sidebar,
            text="Источник видеопотока:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(5, 5))

        ctk.CTkButton(
            self.sidebar, text="Запустить веб-камеру", command=self.start_webcam
        ).pack(fill="x", padx=20, pady=5)

        ctk.CTkButton(
            self.sidebar, text="Открыть видеофайл", command=self.open_video_file
        ).pack(fill="x", padx=20, pady=5)

        ctk.CTkButton(
            self.sidebar, text="Загрузить изображение", command=self.open_image_file
        ).pack(fill="x", padx=20, pady=5)

        ctk.CTkButton(
            self.sidebar,
            text="Остановить поток",
            fg_color="#C62828",
            hover_color="#8E0000",
            command=self.stop_stream,
        ).pack(fill="x", padx=20, pady=(5, 15))

        ctk.CTkLabel(
            self.sidebar,
            text="Параметры отображения:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(10, 5))

        self.sw_skeleton = ctk.CTkSwitch(self.sidebar, text="Отрисовка скелета тела")
        self.sw_skeleton.select()
        self.sw_skeleton.pack(anchor="w", padx=20, pady=5)

        self.sw_hands = ctk.CTkSwitch(self.sidebar, text="Отрисовка кистей и пальцев")
        self.sw_hands.select()
        self.sw_hands.pack(anchor="w", padx=20, pady=5)

        self.sw_angles = ctk.CTkSwitch(self.sidebar, text="Отображать углы суставов")
        self.sw_angles.select()
        self.sw_angles.pack(anchor="w", padx=20, pady=5)

        self.conf_label = ctk.CTkLabel(
            self.sidebar,
            text=f"Порог уверенности детекции: {AppConfig.DEFAULT_DETECTION_CONF:.2f}",
            font=ctk.CTkFont(size=12),
        )
        self.conf_label.pack(anchor="w", padx=20, pady=(15, 0))

        self.slider_conf = ctk.CTkSlider(
            self.sidebar,
            from_=0.2,
            to=0.9,
            number_of_steps=14,
            command=self.on_conf_change,
        )
        self.slider_conf.set(AppConfig.DEFAULT_DETECTION_CONF)
        self.slider_conf.pack(fill="x", padx=20, pady=(5, 15))

        ctk.CTkLabel(
            self.sidebar,
            text="Инструменты и отчеты:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(10, 5))

        ctk.CTkButton(
            self.sidebar,
            text="Сохранить скриншот кадра",
            fg_color="#2E7D32",
            hover_color="#1B5E20",
            command=self.handle_screenshot,
        ).pack(fill="x", padx=20, pady=5)

        ctk.CTkButton(
            self.sidebar,
            text="Экспорт телеметрии в CSV",
            fg_color="#EF6C00",
            hover_color="#E65100",
            command=self.handle_csv_export,
        ).pack(fill="x", padx=20, pady=5)

        # область с видео и показателями
        self.main_area = ctk.CTkFrame(self, corner_radius=10)
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=15, pady=15)
        self.main_area.grid_rowconfigure(0, weight=1)
        self.main_area.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.main_area,
            text="Выберите источник видеопотока (веб-камера, видео или фото)\nдля запуска распознавания",
            font=ctk.CTkFont(size=16),
            fg_color="#1A1A1A",
            corner_radius=8,
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        self.telemetry_frame = ctk.CTkFrame(self.main_area, height=180)
        self.telemetry_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.telemetry_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(
            self.telemetry_frame,
            text="РАСПОЗНАННАЯ ПОЗА:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#90CAF9",
        ).grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")

        self.lbl_pose_value = ctk.CTkLabel(
            self.telemetry_frame,
            text="Ожидание...",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#4CAF50",
        )
        self.lbl_pose_value.grid(row=1, column=0, padx=10, pady=(2, 10), sticky="w")

        self.lbl_perf = ctk.CTkLabel(
            self.telemetry_frame,
            text="FPS: 0.0\nУверенность ИИ: 0%",
            font=ctk.CTkFont(size=13),
            justify="left",
        )
        self.lbl_perf.grid(row=0, column=1, rowspan=2, padx=10, pady=10, sticky="w")

        self.lbl_upper_angles = ctk.CTkLabel(
            self.telemetry_frame,
            text="Локоть (Л / П): 0° / 0°\nПлечо (Л / П): 0° / 0°\nНаклон спины: 0°",
            font=ctk.CTkFont(size=13),
            justify="left",
        )
        self.lbl_upper_angles.grid(row=0, column=2, rowspan=2, padx=10, pady=10, sticky="w")

        self.lbl_lower_angles = ctk.CTkLabel(
            self.telemetry_frame,
            text="Колено левое: 0°\nКолено правое: 0°\nЗаписей в логе: 0",
            font=ctk.CTkFont(size=13),
            justify="left",
        )
        self.lbl_lower_angles.grid(row=0, column=3, rowspan=2, padx=10, pady=10, sticky="w")

    def on_conf_change(self, val):
        conf = round(float(val), 2)
        self.conf_label.configure(text=f"Порог уверенности детекции: {conf:.2f}")
        self.detector.update_confidence(conf, conf)

    def start_webcam(self):
        self.stop_stream()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Ошибка", "Не удалось подключиться к веб-камере!")
            return
        self.is_running = True
        self.prev_time = time.time()
        self.update_frame()

    def open_video_file(self):
        file_path = filedialog.askopenfilename(
            title="Выберите видеофайл",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self.stop_stream()
        self.cap = cv2.VideoCapture(file_path)
        if not self.cap.isOpened():
            messagebox.showerror("Ошибка", "Не удалось открыть видеофайл!")
            return
        self.is_running = True
        self.prev_time = time.time()
        self.update_frame()

    def open_image_file(self):
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self.stop_stream()
        frame = cv2.imread(file_path)
        if frame is None:
            messagebox.showerror("Ошибка", "Не удалось прочитать изображение!")
            return

        annotated, metrics = self.detector.process_frame(
            frame,
            draw_skeleton=bool(self.sw_skeleton.get()),
            draw_angles=bool(self.sw_angles.get()),
            draw_hands=bool(self.sw_hands.get()),
        )
        self.current_frame = annotated
        self.exporter.log_metrics(metrics)
        self._render_frame(annotated)
        self._refresh_telemetry(metrics, fps=0.0)

    def stop_stream(self):
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def update_frame(self):
        if not self.is_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_stream()
            return

        curr_time = time.time()
        fps = 1.0 / max(curr_time - self.prev_time, 1e-5)
        self.prev_time = curr_time

        annotated, metrics = self.detector.process_frame(
            frame,
            draw_skeleton=bool(self.sw_skeleton.get()),
            draw_angles=bool(self.sw_angles.get()),
            draw_hands=bool(self.sw_hands.get()),
        )
        self.current_frame = annotated
        self.exporter.log_metrics(metrics)

        self._render_frame(annotated)
        self._refresh_telemetry(metrics, fps)
        self.after(15, self.update_frame)

    def _render_frame(self, frame):
        label_w = max(self.video_label.winfo_width(), 640)
        label_h = max(self.video_label.winfo_height(), 480)

        h, w, _ = frame.shape
        scale = min(label_w / w, label_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_image)

        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
        self.video_label.configure(image=ctk_img, text="")
        self.video_label.image = ctk_img

    def _refresh_telemetry(self, m, fps):
        self.lbl_pose_value.configure(text=m.pose_name)
        self.lbl_perf.configure(
            text=(
                f"FPS: {fps:.1f}\n"
                f"Уверенность ИИ: {m.confidence}%"
            )
        )
        self.lbl_upper_angles.configure(
            text=(
                f"Локоть (Л / П): {m.left_elbow}° / {m.right_elbow}°\n"
                f"Плечо (Л / П): {m.left_shoulder}° / {m.right_shoulder}°\n"
                f"Наклон спины: {m.spine_tilt}°"
            )
        )
        self.lbl_lower_angles.configure(
            text=(
                f"Колено левое: {m.left_knee}°\n"
                f"Колено правое: {m.right_knee}°\n"
                f"Записей в логе: {self.exporter.count}"
            )
        )

    def handle_screenshot(self):
        if self.current_frame is None:
            messagebox.showwarning("Внимание", "Нет активного кадра для сохранения!")
            return
        filepath = self.exporter.save_screenshot(self.current_frame)
        messagebox.showinfo("Успешно", f"Скриншот сохранен:\n{filepath}")

    def handle_csv_export(self):
        try:
            filepath = self.exporter.export_to_csv()
            messagebox.showinfo(
                "Экспорт завершен",
                f"Сохранено записей: {self.exporter.count}\nФайл: {filepath}",
            )
        except ValueError as err:
            messagebox.showwarning("Внимание", str(err))

    def on_closing(self):
        self.stop_stream()
        self.destroy()