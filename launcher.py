#!/usr/bin/env python3
"""Stratum Launcher - installs and runs game versions from GitHub releases."""
import io
import json
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import urllib.request
import zipfile
from pathlib import Path
from tkinter import messagebox

DEFAULT_REPO = "YOUR-NAME/stratum"  # change to your GitHub repo
BASE = Path.home() / ".local/share/stratum"
VERSIONS = BASE / "versions"
CONFIG = BASE / "launcher.json"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "stratum-launcher"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def installed(tag):
    return (VERSIONS / tag / ".ready").exists()


class Launcher:
    def __init__(self, root):
        self.root = root
        self.releases = {}
        self.tags = []
        self.busy = False
        VERSIONS.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}

        root.title("Stratum Launcher")
        root.geometry("460x500")
        root.configure(bg="#1d2320")
        tk.Label(root, text="STRATUM", font=("DejaVu Sans", 30, "bold"),
                 fg="#8fd16a", bg="#1d2320").pack(pady=(18, 8))
        row = tk.Frame(root, bg="#1d2320")
        row.pack(fill="x", padx=20)
        self.repo = tk.StringVar(value=cfg.get("repo", DEFAULT_REPO))
        tk.Entry(row, textvariable=self.repo).pack(side="left", fill="x", expand=True)
        tk.Button(row, text="Refresh", command=self.refresh).pack(side="left", padx=(8, 0))
        self.list = tk.Listbox(root, font=("DejaVu Sans", 12), activestyle="none",
                               bg="#2a332e", fg="white", selectbackground="#4f7a3a",
                               exportselection=False)
        self.list.pack(fill="both", expand=True, padx=20, pady=12)
        buttons = tk.Frame(root, bg="#1d2320")
        buttons.pack()
        tk.Button(buttons, text="Install / Play", width=18, command=self.play).pack(side="left", padx=4)
        tk.Button(buttons, text="Remove", command=self.remove).pack(side="left", padx=4)
        self.status = tk.StringVar()
        tk.Label(root, textvariable=self.status, fg="#bbb", bg="#1d2320",
                 wraplength=420).pack(pady=10)
        self.show()
        self.refresh()

    def show(self):
        local = [p.name for p in VERSIONS.iterdir() if installed(p.name)]
        self.tags = list(self.releases) + sorted(set(local) - set(self.releases), reverse=True)
        self.list.delete(0, "end")
        for tag in self.tags:
            self.list.insert("end", f"  {tag}" + ("   (installed)" if installed(tag) else ""))
        if self.tags:
            self.list.selection_set(0)

    def selected(self):
        pick = self.list.curselection()
        return self.tags[pick[0]] if pick else None

    def background(self, work, done):
        if self.busy:
            return
        self.busy = True

        def run():
            try:
                result, error = work(), None
            except Exception as e:
                result, error = None, str(e)

            def finish():
                self.busy = False
                if error:
                    self.status.set("Error: " + error)
                else:
                    done(result)
            self.root.after(0, finish)
        threading.Thread(target=run, daemon=True).start()

    def refresh(self):
        repo = self.repo.get().strip().removeprefix("https://github.com/").strip("/")
        repo = repo.removesuffix(".git")
        self.repo.set(repo)
        CONFIG.write_text(json.dumps({"repo": repo}))
        self.status.set("Checking for versions...")

        def work():
            url = f"https://api.github.com/repos/{repo}/releases?per_page=100"
            return {r["tag_name"].replace("/", "-"): r["zipball_url"]
                    for r in json.loads(fetch(url))}

        def done(releases):
            self.releases = releases
            self.show()
            self.status.set(f"{len(releases)} version(s) available")
        self.background(work, done)

    def install(self, tag, url):
        dest = VERSIONS / tag
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with zipfile.ZipFile(io.BytesIO(fetch(url))) as z:
            for info in z.infolist():
                # GitHub wraps everything in one top folder; drop it
                parts = Path(info.filename).parts[1:]
                if not parts or ".." in parts or info.is_dir():
                    continue
                target = dest.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
        subprocess.run([sys.executable, "-m", "venv", str(dest / ".venv")],
                       check=True, capture_output=True)
        subprocess.run([str(dest / ".venv/bin/python"), "-m", "pip", "install", "-r",
                        str(dest / "requirements.txt")], check=True, capture_output=True)
        (dest / ".ready").touch()

    def play(self):
        tag = self.selected()
        if not tag or self.busy:
            return
        if installed(tag):
            self.launch(tag)
            return
        url = self.releases[tag]
        self.status.set(f"Installing {tag}... this can take a minute")

        def done(_):
            self.show()
            self.list.selection_clear(0, "end")
            self.list.selection_set(self.tags.index(tag))
            self.launch(tag)
        self.background(lambda: self.install(tag, url), done)

    def launch(self, tag):
        dest = VERSIONS / tag
        with open(BASE / "game.log", "w") as log:
            subprocess.Popen([str(dest / ".venv/bin/python"), str(dest / "game.py")],
                             cwd=dest, stdout=log, stderr=subprocess.STDOUT)
        self.status.set(f"Launched {tag} (errors go to {BASE / 'game.log'})")

    def remove(self):
        tag = self.selected()
        if tag and not self.busy and installed(tag) and messagebox.askyesno(
                "Remove", f"Remove version {tag}? Your world is kept."):
            shutil.rmtree(VERSIONS / tag)
            self.show()


if __name__ == "__main__":
    app = tk.Tk()
    Launcher(app)
    app.mainloop()
