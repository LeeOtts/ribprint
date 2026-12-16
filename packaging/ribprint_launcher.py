"""Entry point for the packaged app (ribprint.exe / ribprint.app / ribprint).

A packaged app has no console window, so messages go to a log file:
  Windows: %LOCALAPPDATA%\\ribprint\\ribprint-log.txt
  Mac:     ~/Library/Logs/ribprint/ribprint-log.txt
  Linux:   ~/.cache/ribprint/ribprint-log.txt
If the app cannot start, a message box says so and points to that file."""
import json
import multiprocessing
import os
import subprocess
import sys
import traceback


def log_folder():
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "ribprint")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Logs/ribprint")
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "ribprint")


def use_log_file():
    """Send messages to the log file when there is no console to show them."""
    if sys.stdout is not None and hasattr(sys.stdout, "isatty") and sys.stdout.isatty():
        return None
    try:
        folder = log_folder()
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "ribprint-log.txt")
        fh = open(path, "w", encoding="utf-8", buffering=1)
    except OSError:
        fh, path = open(os.devnull, "w"), None
    sys.stdout = sys.stderr = fh
    return path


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
        traceback.print_exc()
        if not helper:
            msg = "ribprint could not start.\n\n" + traceback.format_exc(limit=4)[-1500:]
            if log_path:
                msg += f"\nThe details are saved in:\n{log_path}"
            show_error(msg)
        sys.exit(1)
