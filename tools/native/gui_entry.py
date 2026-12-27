"""Windowed launcher and short-lived Qt resource check."""
import sys
import traceback


def main():
    if sys.argv[1:] == ["--smoke-test"]:
        try:
            from contentsonly.gui.archive import main as gui_main

            return gui_main(smoke=True)
        except Exception:
            if sys.stderr is not None:
                traceback.print_exc()
            return 1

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
