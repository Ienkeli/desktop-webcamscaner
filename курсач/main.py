import os

# убираем лишние логи tensorflow в консоли
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import customtkinter as ctk
from config import AppConfig
from ui.main_window import PoseRecognitionWindow


def main():
    ctk.set_appearance_mode(AppConfig.APPEARANCE_MODE)
    ctk.set_default_color_theme(AppConfig.COLOR_THEME)

    app = PoseRecognitionWindow()
    app.mainloop()


if __name__ == "__main__":
    main()