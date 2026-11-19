"""The chart page of a training run, or of several, served on this machine.

usage: python -m deepttr.charts RUN [RUN ...] [--port 8090] [--host 127.0.0.1] [--prefs-device cpu]

A RUN is a run's folder, or NAME=FOLDER to give it a name on the page (else the folder's). With
several, the page has a menu of them and shows the last one first. A folder that is not there yet
is a run that has not started: the page shows its phases once they are written, and Explain Skills
explains the published network meanwhile.

- GET /                  the page (deepttr/charts/page.html): it draws every chart itself
- GET /data?view=V[&run=K]  the runs' names, the phases' list of run K (its place among the runs,
                         from 0; the last if not given) and one view's charts (deepttr.charts.data):
                         V is "curriculum", "elo" (the ratings), "explain" (Explain Skills: the run's
                         newest snapshot, else the published network) or a phase's number
- GET /svg?view=V&chart=ID[&run=K][&x=n|s|h][&smooth=0.6][&from=X&to=X][&hide=0,2][&log=1][&theme=light|dark]
                         the chart as a picture (deepttr.charts.export.render), as the page shows it
- GET /prefs?kind=K&table=N[&tickets=1,5][&run=K]  what the run's newest network (else the published one) prefers at the
                         opening (deepttr.prefs, the Explain Skills view): K "ranking" (every ticket), "tickets" (with one to
                         three chosen tickets) or "routes" (the routes it builds with two or three);
                         worked out on `--prefs-device` when first asked, then kept
- GET /map, /board.webp  the map (cities, routes, tickets) and the board's picture, for that view

The files are read again whenever one of them has changed, so the page, which asks every minute,
follows a run under way. The server only reads. It listens on 127.0.0.1, this machine alone;
`--host 0.0.0.0` opens it to the other machines of the network, to follow a run on another
machine.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from deepttr.charts import data, export

PAGE = Path(__file__).resolve().parent / "page.html"
BOARD = Path(__file__).resolve().parent.parent / "web"  # the play page's board.json and board.webp
PAGES = ("explain",)  # the pages of a whole run besides the curriculum and the ratings


class Preferences:
    """The newest network's preferences (`deepttr.prefs`), each worked out once: one at a time, on
    `device`."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.lock = threading.Lock()
        self.prefs, self.path, self.done = None, None, {}

    def get(self, root: Path, q: dict) -> dict:
        from deepttr import prefs as P

        one = lambda k, d=None: q.get(k, [d])[0]  # noqa: E731
        kind, table = one("kind", "ranking"), int(one("table", "2"))
        if kind not in ("ranking", "tickets", "routes") or not 2 <= table <= 5:
            raise ValueError("kind is ranking, tickets or routes; table 2 to 5")
        chosen = tuple(sorted(int(t) for t in one("tickets", "").split(",") if t.strip()))
        found = P.newest_network(root)
        if found is None:
            raise KeyError("a network")
        path, what = found
        key = (str(path), kind, table, chosen)
        with self.lock:
            if key not in self.done:
                if self.path != path:
                    self.prefs, self.path = P.Prefs(path, self.device), path
                t = time.time()
                if kind == "ranking":
                    got = self.prefs.ranking(table)
                elif kind == "tickets":
                    got = self.prefs.with_tickets(table, list(chosen))
                else:
                    got = self.prefs.routes(table, list(chosen))
                self.done[key] = {**got, "network": what, "seconds": round(time.time() - t, 1)}
            return self.done[key]


class Run:
    """A run root's views, read again when a file of it changed."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.lock = threading.Lock()
        self.key, self.views = None, None

    def get(self) -> dict:
        with self.lock:
            key = data.version(self.root)
            if key != self.key:
                self.views, self.key = data.load(self.root), key
            return self.views


def picture(views: dict, q: dict) -> str:
    """The SVG of /svg's query; KeyError for a view or chart that is not there, ValueError for a bad value."""
    one = lambda k, d=None: q.get(k, [d])[0]  # noqa: E731
    view = views["views"][one("view", "curriculum")]
    chart = next((c for c in view["charts"] if c["id"] == one("chart")), None)
    if chart is None:
        raise KeyError(one("chart"))
    x = one("x", "n")
    if x not in ("n", "s", "h"):
        raise ValueError("x is n, s or h")
    smooth = float(one("smooth", export.SMOOTH))
    if not 0 <= smooth < 1:
        raise ValueError("smooth is in [0, 1)")
    lo, hi = one("from"), one("to")
    span = (float(lo), float(hi)) if lo is not None and hi is not None else None
    hide = [int(i) for i in one("hide", "").split(",") if i.strip()]
    theme = one("theme", "auto")
    if theme not in ("auto", "light", "dark"):
        raise ValueError("theme is auto, light or dark")
    return export.render(chart, view, x=x, smooth=smooth, x_range=span, hidden=hide, log=one("log") == "1", theme=theme)


def parse_runs(specs: list[str]) -> list[tuple[str, Path]]:
    """The command line's runs: (name, folder) of each FOLDER or NAME=FOLDER."""
    out = []
    for spec in specs:
        name, eq, folder = spec.partition("=")
        path = Path(folder if eq else spec)
        out.append((name.strip() if eq and name.strip() else path.name, path))
    return out


def handler(runs: list[tuple[str, Run]], prefs: Preferences | None = None):
    names = [{"key": str(i), "name": name} for i, (name, _) in enumerate(runs)]
    prefs = prefs or Preferences("cpu")

    def run_of(q: dict) -> tuple[str, Run]:
        key = q.get("run", [str(len(runs) - 1)])[0]
        if not key.isdigit() or int(key) >= len(runs):
            raise KeyError(f"run {key}")
        return key, runs[int(key)][1]

    class H(BaseHTTPRequestHandler):
        server_version = "deepttr-charts/1"

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, separators=(",", ":")).encode())

        def do_GET(self) -> None:  # noqa: N802 - the http.server API
            url = urlparse(self.path)
            q = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/data":
                    key, run = run_of(q)
                    views = run.get()
                    view = q.get("view", ["curriculum"])[0]
                    if view not in views["views"]:
                        return self._json(404, {"error": f"no view {view!r}"})
                    return self._json(200, {"version": views["version"], "root": views["root"], "phases": views["phases"],
                                            "runs": names, "run": key, "pages": [k for k in PAGES if k in views["views"]],
                                            "view": views["views"][view]})
                if url.path == "/svg":
                    return self._send(200, picture(run_of(q)[1].get(), q).encode(), "image/svg+xml; charset=utf-8")
                if url.path == "/prefs":
                    return self._json(200, prefs.get(run_of(q)[1].root, q))
                if url.path == "/map":
                    from deepttr import prefs as P

                    return self._json(200, {**P.map_data(), "board": json.loads((BOARD / "board.json").read_text(encoding="utf-8"))})
                if url.path == "/board.webp":
                    return self._send(200, (BOARD / "board.webp").read_bytes(), "image/webp")
                return self._json(404, {"error": "not found"})
            except KeyError as exc:
                return self._json(404, {"error": f"not there: {exc}"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})

        def log_message(self, fmt: str, *args) -> None:
            print(f"{time.strftime('%H:%M:%S')} {fmt % args}", flush=True)

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description="The chart page of a training run, or of several, in a browser.")
    ap.add_argument("runs", nargs="+", metavar="RUN",
                    help="a run's folder (phase01 .. phase09 and elo.json), or NAME=FOLDER; with several, the page has a menu of them")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1", help="the address to listen on; 0.0.0.0: every address of the machine")
    ap.add_argument("--prefs-device", default="cpu", help="where Explain Skills' network works (e.g. cuda:1)")
    a = ap.parse_args()
    runs = parse_runs(a.runs)
    for _, root in runs:
        if root.exists() and not root.is_dir():
            raise SystemExit(f"{root}: not a folder")
    served = [(name, Run(root)) for name, root in runs]
    httpd = ThreadingHTTPServer((a.host, a.port), handler(served, Preferences(a.prefs_device)))
    for name, run in served:
        found = len(run.get()["phases"])
        print(f"{name}: {found} phase{'' if found == 1 else 's'} in {run.root}", flush=True)
    print(f"the charts at http://{a.host}:{httpd.server_address[1]}/", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
