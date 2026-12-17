"""Entry point for the packaged app (ribprint.exe / ribprint.app / ribprint).

A packaged app has no console window, so messages go to the troubleshooting
log (see ribprint/tlog.py for where it is kept and what it may contain).
If the app cannot start, a message box says so and points to that file."""
import json
import multiprocessing
import os
import subprocess
import sys
import traceback


def use_log_file():
    """Start the troubleshooting log (ribprint/tlog.py). Without a console, print()
    output and stray errors go to it too. Returns the log file's path or None."""
    console = sys.stdout is not None and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    try:
        from ribprint import tlog
        return tlog.setup(console=console, capture_std=not console)
    except Exception:
        if not console:
            sys.stdout = sys.stderr = open(os.devnull, "w")
        return None


def show_error(text):
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, "ribprint", 0x10)
        elif sys.platform == "darwin":
            subprocess.run(["osascript", "-e", f"display alert \"ribprint could not start\" message "
                            f"{json.dumps(text)} as critical"], timeout=600)
        else:
            import tkinter
            from tkinter import messagebox
            root = tkinter.Tk()
            root.withdraw()
            messagebox.showerror("ribprint", text)
    except Exception:
        pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    helper = len(sys.argv) > 1 and sys.argv[1] in ("--pick-folder", "--pick-file", "--self-test", "--window-test")
    if helper:
        if sys.stdout is None:                       # helpers write their answers to files
            sys.stdout = sys.stderr = open(os.devnull, "w")
        log_path = None
    else:
        log_path = use_log_file()
    try:
        from ribprint.app.__main__ import main
        main()
    except SystemExit:
        raise
    except BaseException:
        try:
            from ribprint import tlog
            if not tlog.logger.handlers:
                raise RuntimeError("no log")
            tlog.logger.critical("ribprint stopped with an error:\n" + traceback.format_exc())
        except Exception:
            traceback.print_exc()
        if not helper:
            msg = "ribprint could not start.\n\n" + traceback.format_exc(limit=4)[-1500:]
            if log_path:
                msg += f"\nThe details are saved in:\n{log_path}"
            show_error(msg)
        sys.exit(1)
