"""Windowed launcher and short-lived Tk resource check."""
import sys
import traceback


def main():
    if sys.argv[1:] == ["--smoke-test"]:
        try:
            from contentsonly.gui.app import DocumentScannerApp
            from PIL import Image, ImageTk

            app = DocumentScannerApp()
            app.root.withdraw()
            try:
                image = ImageTk.PhotoImage(Image.new("RGB", (2, 2)), master=app.root)
                app.root.update()
                if image.width() != 2 or not app.notebook.tabs():
                    raise RuntimeError("Desktop resource check failed")
            finally:
                app.root.destroy()
        except Exception:
            if sys.stderr is not None:
                traceback.print_exc()
            return 1
        return 0

    from contentsonly.cli import main as cli
    args = ["gui", *sys.argv[1:]]
    if sys.platform == "win32" and sys.stderr is None:
        from contextlib import redirect_stderr
        import ctypes
        from io import StringIO

        with redirect_stderr(StringIO()) as errors:
            code = cli(args)
        if code:
            ctypes.windll.user32.MessageBoxW(None, errors.getvalue().strip(), "ContentsOnly", 0x10)
        return code
    return cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
