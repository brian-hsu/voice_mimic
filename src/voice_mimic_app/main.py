from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from voice_mimic_app.config.settings import ensure_runtime_dirs
from voice_mimic_app.ui.main_window import MainWindow


def main() -> int:
    ensure_runtime_dirs()
    app = QApplication(sys.argv)
    app.setApplicationName("Voice Mimic MVP")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

