"""Start this module with one command:  python3 flask_app.py

Written by Module Foundry. This page embeds the Bokeh app and serves the page sections. Run directly, it
also starts the Bokeh server for the app on a free port, opens the browser, and stops it on Ctrl+C.
When BOKEH_URL is already set (the platform's preview, or a deployment), it only serves the page.
"""

import atexit
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from bokeh.embed import server_document
from flask import Flask, abort, render_template

MODULE_DIR = Path(__file__).resolve().parent
ENTRY = "enzyme_kinetics.py"
BOKEH_URL = os.environ.get("BOKEH_URL", "http://127.0.0.1:5006/enzyme_kinetics")

app = Flask(__name__, template_folder=str(MODULE_DIR / "templates"), static_folder=str(MODULE_DIR / "static"))


def fragments() -> list[str]:
    """Section names, from templates/fragment/<name>.html."""
    return sorted(path.stem for path in (MODULE_DIR / "templates" / "fragment").glob("*.html"))


def auto_sections() -> list[tuple[str, str]]:
    """(name, label) of the sections that say where they belong in their first line:
    {# section: order=30 label="Cross-validation" #}. A new section is a new file; index.html never changes."""
    found = []
    for name in fragments():
        text = (MODULE_DIR / "templates" / "fragment" / f"{name}.html").read_text(encoding="utf-8")
        match = re.match(r'\s*{#\s*section:\s*order=(\d+)\s+label="([^"]*)"\s*#}', text)
        if match:
            found.append((int(match.group(1)), name, match.group(2)))
    return [(name, label) for _order, name, label in sorted(found)]


@app.route("/")
def index():
    return render_template("index.html", script=server_document(BOKEH_URL), fragments=fragments(), auto_sections=auto_sections())


@app.route("/fragment/<name>")
def fragment(name: str):
    if name not in fragments():
        abort(404)
    return render_template(f"fragment/{name}.html")


def _port(preferred: int) -> int:
    """The preferred port when it is free, else any free one."""
    for candidate in (preferred, 0):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return sock.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def _start_bokeh(page_port: int) -> str:
    port = _port(5006)
    command = [sys.executable, "-m", "bokeh", "serve", ENTRY, "--address", "127.0.0.1", "--port", str(port),
               "--allow-websocket-origin", f"127.0.0.1:{page_port}", "--allow-websocket-origin", f"localhost:{page_port}"]
    # UTF-8 on every system, as in the platform's checks: Windows would read the module's data files in its own code page.
    process = subprocess.Popen(command, cwd=MODULE_DIR, env={**os.environ, "PYTHONUTF8": "1"})
    atexit.register(process.terminate)
    return f"http://127.0.0.1:{port}/{Path(ENTRY).stem}"


def _open_when_ready(url: str, bokeh_url: str) -> None:
    for _ in range(120):
        try:
            urllib.request.urlopen(bokeh_url.rsplit("/", 1)[0] + "/static/js/bokeh.min.js", timeout=5)  # never the app: each look would build it again
            break
        except OSError:
            time.sleep(0.5)
    print(f"Module running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)


if __name__ == "__main__":
    # Closing the terminal or a kill must stop the Bokeh server too: exit normally so atexit runs.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(0))
    port = int(os.environ["PORT"]) if os.environ.get("PORT") else _port(8080)
    if not os.environ.get("BOKEH_URL"):
        BOKEH_URL = _start_bokeh(port)
        threading.Thread(target=_open_when_ready, args=(f"http://127.0.0.1:{port}", BOKEH_URL), daemon=True).start()
    # Local only by default; set HOST=0.0.0.0 when deploying behind a proxy.
    socket.getfqdn = lambda name="": name or "localhost"  # Python looks up the computer's name before it listens: half a minute on some Macs
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, use_reloader=False)
