import csv
import os
from datetime import datetime
import cv2

from config import AppConfig


class TelemetryExporter:
    def __init__(self, reports_dir=AppConfig.REPORTS_DIR):
        self.reports_dir = reports_dir
        self.records = []

    def log_metrics(self, metrics):
        if metrics.pose_name == "Человек не обнаружен":
            return
        self.records.append(metrics.to_log_dict())

    @property
    def count(self):
        return len(self.records)

    def save_screenshot(self, frame):
        os.makedirs(self.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.reports_dir, f"pose_capture_{timestamp}.png")
        cv2.imwrite(filepath, frame)
        return filepath

    def export_to_csv(self):
        if not self.records:
            raise ValueError("Журнал телеметрии пуст.")

        os.makedirs(self.reports_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.reports_dir, f"telemetry_{timestamp}.csv")

        fieldnames = list(self.records[0].keys())
        with open(filepath, mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)

        return filepath