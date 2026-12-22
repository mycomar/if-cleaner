"""Start of the packaged IF Cleaner.app.

Clicking the app starts the server in the background and opens the page. Before the server starts, this file asks
GitHub (version.json of the repository below) whether there is a newer version. The newer program files are
downloaded, checked against the checksums in version.json and used straight away; the app itself does not change.
Without internet, or if anything is wrong with the download, the version already on this Mac is used.
Nothing about the images or the user is sent.
"""
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

APP_BASE = 1            # number of the packaged app (its Python and libraries). Raise it when a change needs a new .dmg
REPO = "mycomar/if-cleaner"
PAGE_URL = f"https://github.com/{REPO}"
URL = os.environ.get("IF_CLEAN_UPDATE_URL") or f"https://raw.githubusercontent.com/{REPO}/main/"
SUPPORT = Path(os.environ.get("IF_CLEAN_SUPPORT_DIR") or Path.home() / "Library" / "Application Support" / "IF Cleaner")
UPDATES = SUPPORT / "updates"
FROZEN = getattr(sys, "frozen", False)
HERE = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parent
PORT = int(os.environ.get("IF_CLEAN_PORT", 8765))


def vkey(v):
    return tuple(int(x) for x in str(v).split("."))


def check_info(info):
    """version.json, or an error if it does not look right (file names are used as paths, so they are checked)."""
    if not re.fullmatch(r"\d{1,6}(\.\d{1,6}){0,3}", str(info["version"])):
        raise ValueError("bad version number")
    if "if_clean_app.py" not in info["files"]:
        raise ValueError("if_clean_app.py is missing")
    for name, f in info["files"].items():
        if not re.fullmatch(r"if_clean_[a-z0-9_]+\.py", name) or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]):
            raise ValueError(f"bad file entry {name!r}")
    int(info.get("needs_app", 1))
    return info


def fetch(name, seconds):
    """One file from GitHub, with macOS's own curl (it uses the system's certificates and a firm time limit)."""
    r = subprocess.run(["/usr/bin/curl", "-fsSL", "--proto-redir", "=https", "--connect-timeout", "3", "--max-time", str(seconds),
                        "--max-filesize", "20000000", URL + name], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise OSError(f"{name}: {r.stderr.decode(errors='replace').strip() or 'not reachable'}")
    return r.stdout


def installed():
    """Versions on this Mac, newest first: (version, info, folder); folder None = the one inside the app."""
    try:
        own = json.loads((HERE / "version.json").read_text())
    except Exception:
        own = {"version": "0", "notes": []}
    L = [(vkey(own["version"]), 1, own, None)]
    for d in UPDATES.glob("[0-9]*") if UPDATES.is_dir() else []:
        try:
            info = check_info(json.loads((d / "version.json").read_text()))
            if int(info.get("needs_app", 1)) > APP_BASE:
                continue
            if all(hashlib.sha256((d / n).read_bytes()).hexdigest() == f["sha256"] for n, f in info["files"].items()):
                L.append((vkey(info["version"]), 0, info, d))
        except Exception as e:
            print(f"update in {d.name} not used: {e}")
    L.sort(key=lambda x: x[:2], reverse=True)               # same version: the one inside the app
    return [(i["version"], i, d) for _, _, i, d in L]


def download(info):
    """All files of a version into updates/<version>, only if every checksum fits and the code is valid Python."""
    UPDATES.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=UPDATES))
    try:
        for name, f in info["files"].items():
            raw = fetch(name, 40)
            if hashlib.sha256(raw).hexdigest() != f["sha256"]:
                raise ValueError(f"{name} does not match version.json yet (GitHub can take some minutes after an upload)")
            compile(raw, name, "exec")
            (tmp / name).write_bytes(raw)
        (tmp / "version.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
        final = UPDATES / info["version"]
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    old = sorted((d for d in UPDATES.glob("[0-9]*") if d.is_dir()), key=lambda d: vkey(d.name), reverse=True)[2:]
    for d in old:
        shutil.rmtree(d, ignore_errors=True)


class Updater:
    """What the page shows about versions; `running` is the version in use."""
    def __init__(self):
        self.running = None
        self.state = {"notes": [], "updated_from": None, "ready": None, "needs_new_app": None, "error": None}
        self.lock = threading.Lock()

    def check(self, seconds=15):
        with self.lock:
            try:
                info = check_info(json.loads(fetch("version.json", seconds)))
                have = self.running or installed()[0][0]
                self.state["error"] = None
                if vkey(info["version"]) <= vkey(have):
                    return
                new = {"version": info["version"], "notes": info.get("notes", [])}
                if int(info.get("needs_app", 1)) > APP_BASE:
                    self.state["needs_new_app"] = new
                    return
                if not any(v == info["version"] and d for v, _, d in installed()):
                    download(info)
                if self.running:
                    self.state["ready"] = new
            except Exception as e:
                self.state["error"] = str(e)
                print(f"update check: {e}")

    def every_hour(self):
        while True:
            time.sleep(3600)
            self.check()

    def info(self):
        return {"version": self.running, "page": PAGE_URL, "can_restart": True, **self.state}


class CodeFinder(importlib.abc.MetaPathFinder):
    """Python takes if_clean_*.py from an update folder instead of from inside the app."""
    def __init__(self, folder):
        self.folder = folder

    def find_spec(self, name, path=None, target=None):
        p = self.folder / f"{name}.py"
        if path is None and name.startswith("if_clean_") and p.is_file():
            return importlib.util.spec_from_file_location(name, str(p))
        return None


def load_app():
    """The newest version that starts; an update that cannot start is skipped."""
    paths = list(sys.path)                                   # if_clean_app puts its own folder in front
    for version, info, folder in installed():
        finder = CodeFinder(folder) if folder else None
        try:
            if finder:
                sys.meta_path.insert(0, finder)
            app = importlib.import_module("if_clean_app")
            importlib.import_module("if_clean_pptx")
            return app, version, info
        except Exception:
            traceback.print_exc()
            print(f"version {version} did not start")
            if finder:
                sys.meta_path.remove(finder)
            sys.path[:] = paths
            for m in [m for m in sys.modules if m.startswith("if_clean_") and m != "if_clean_start"]:
                del sys.modules[m]
            if folder is None:
                raise
    raise RuntimeError("no version of IF Cleaner could start")


def serve_command():
    return [sys.executable] + ([] if FROZEN else [str(Path(__file__).resolve())]) + ["--serve"]


def start_server():
    logdir = Path.home() / "Library" / "Logs"
    logdir.mkdir(parents=True, exist_ok=True)
    with open(logdir / "IF Cleaner.log", "a") as log:
        subprocess.Popen(serve_command(), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)


def server_alive(url):
    try:
        return urllib.request.urlopen(url + "/ping", timeout=1).status == 200
    except Exception:
        return False


def serve():
    up = Updater()
    up.check(seconds=5)
    app, up.running, info = load_app()
    up.state["notes"] = info.get("notes", [])
    last = SUPPORT / "last_version.txt"
    try:
        before = last.read_text().strip() if last.is_file() else ""
        if before and vkey(before) < vkey(up.running):
            up.state["updated_from"] = before
        SUPPORT.mkdir(parents=True, exist_ok=True)
        last.write_text(up.running)
    except Exception as e:
        print(f"last version not noted: {e}")
    threading.Thread(target=up.every_hour, daemon=True).start()
    print(f"IF Cleaner {up.running}", flush=True)
    if app.main(updater=up) == "restart":
        start_server()


def main():
    if "--serve" in sys.argv:
        return serve()
    # Each click on the icon runs this again: start the server if needed, then open the page and exit
    # (macOS ignores clicks on an app that is still running).
    url = f"http://127.0.0.1:{PORT}"
    if not server_alive(url):
        start_server()
        for _ in range(240):                                 # up to 2 minutes (a first start is slow)
            time.sleep(0.5)
            if server_alive(url):
                break
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
