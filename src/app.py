"""Source checkout launcher and compatibility imports."""
if __name__ == "__main__":
    import sys
    from contentsonly.cli import main
    raise SystemExit(main(["gui", *sys.argv[1:]]))

from contentsonly.gui.app import DocumentScannerApp, main, messagebox, filedialog, ProcessingConfig, CalibrationManager, CalibrationConfig
