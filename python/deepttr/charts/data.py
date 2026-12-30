"""What the chart page and the static charts draw: a run root read into views and their charts.

A run root holds a folder a phase and the ratings of the phase ends:

    RUN_ROOT/phaseNN/log.jsonl       the trainer's lines ("train", every few minutes: step, losses,
                                     statistics of the games played since the line before, the
                                     league's pools keyed "<opponent>@<table>") and the workers'
                                     ("selfplay": counters since the worker started)
    RUN_ROOT/phaseNN/measures.jsonl  a line per measured snapshot, opponent, table and way of moving
    RUN_ROOT/phaseNN/tickets.jsonl   a line per snapshot and way of moving: ticket points a seat on
                                     the same deals of two players
    RUN_ROOT/phaseNN/phase.json      how the phase ended: its rule, verdict, numbers and cost
    RUN_ROOT/phaseNN/recipe.toml     its settings
    RUN_ROOT/phaseNN/config.json     the trainer's settings: the steps between two snapshots (a stop
                                     saves one off that grid, which is not drawn)
    RUN_ROOT/elo.json                the ratings of the phase ends and the bots on one scale

`load(root)` reads it into views: the curriculum (all the phases on one time line), the ratings
(`elo`: the scale as a table, player by rating), Explain Skills (`explain`: what the run's newest
network prefers, or the published network's in a run without one) and each phase.
A view's charts are dicts drawn as they are. A point of a time chart is [games, step, hours, value],
and for a measured share also the ends of its 95 % interval; the reader picks which of the first
three is the x axis. Games are the training games played since the phase began, the league's
included; hours count the time the training ran, the stops before a restart left out.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python before 3.11
    tomllib = None

TABLES = (2, 3, 4, 5)
BOTS = ("card hoarder", "ticket builder")
INK = "ink"  # the colour of a summary line: the page's primary ink, not a series hue
Z = 1.96  # the 95 % interval
HOLD = 1.0  # hours: a table's newest point stands in the mean of the tables of a chart by table
PHASE = re.compile(r"phase (\d+)$")
EPOCH = datetime(2000, 1, 1)
FILES = ("log.jsonl", "measures.jsonl", "tickets.jsonl", "width.jsonl", "phase.json", "recipe.toml", "config.json")

# the charts of each phase, in order
CHARTS = {
    1: ("built", "width"),
    2: ("built", "tickets", "points", "width"),
    3: ("built", "tickets", "sampled", "tables", "width"),
    4: ("price", "score", "tickets", "built", "matches", "width"),
    5: ("plateau", "vs", "score", "table_tickets", "width", "memorize"),
    6: ("plateau", "vs", "score", "table_tickets", "width", "memorize"),
    7: ("plateau", "elo", "vs", "score", "table_tickets", "width", "memorize"),
    8: ("plateau", "elo", "vs", "score", "table_tickets", "width", "memorize"),
    9: ("plateau", "elo", "vs", "score", "table_tickets", "width", "memorize"),
    10: ("plateau", "elo", "vs", "score", "table_tickets", "width", "memorize"),
}
OTHER = ("built", "tickets", "plateau", "score")  # a phase the table does not name
NONE_YET = "no training lines yet"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_lines(path: Path) -> list[dict]:
    """The JSON objects of a file, one a line; a line still being written or broken is passed over."""
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    except OSError:
        pass
    return out


def seconds(at) -> float | None:
    """A line's time ("YYYY-MM-DDTHH:MM:SS"), in seconds; only differences are used."""
    try:
        return (datetime.strptime(str(at)[:19], "%Y-%m-%dT%H:%M:%S") - EPOCH).total_seconds()
    except ValueError:
        return None


def running_hours(lines: list[dict]) -> list[float]:
    """Each line's hours since the first: the time between consecutive lines, except the gap that
    ends at a start or resume line - the training was stopped then."""
    out, total, last = [], 0.0, None
    for e in lines:
        t = seconds(e.get("at"))
        if t is not None:
            if last is not None and t > last and e.get("event") not in ("start", "resume"):
                total += t - last
            last = t if last is None else max(last, t)
        out.append(total / 3600)
    return out


def interp(x: float, xs: list[float], ys: list[float]) -> float:
    """y at x on the broken line through (xs, ys), xs rising; past the ends the end segments go on."""
    if len(xs) < 2:
        return ys[0] if ys else 0.0
    i = min(max(bisect.bisect_left(xs, x), 1), len(xs) - 1)
    a, b = i - 1, i
    if x < xs[0]:
        return ys[0]
    dx = xs[b] - xs[a]
    return ys[b] if dx <= 0 else ys[a] + (ys[b] - ys[a]) * (x - xs[a]) / dx


def pools(line: dict) -> dict[str, dict]:
    """A training line's league pools that played games since the line before."""
    return {k: v for k, v in (line.get("league") or {}).items() if isinstance(v, dict) and v.get("g_games")}


def line_games(line: dict) -> int:
    return int(line.get("g_games") or 0) + sum(int(v["g_games"]) for v in pools(line).values())


def split_key(key: str) -> tuple[str, int] | None:
    name, _, table = key.rpartition("@")
    return (name, int(table)) if name and table.isdigit() else None


def first_of(d: dict, *keys):
    for k in keys:
        if isinstance(d.get(k), (int, float)):
            return d[k]
    return None


class Clock:
    """Where a step or an hour of a phase falls on the other axes: the broken line through the
    phase's lines that name a step - its training lines, and its start, resume and end lines, which
    carry the games played by then."""

    def __init__(self, marks: list[tuple[float, float, float]]) -> None:
        self.s, self.n, self.h = [0.0], [0.0], [0.0]
        for s, n, h in marks:
            if s >= self.s[-1]:
                self.s.append(float(s))
                self.n.append(float(n))
                self.h.append(float(h))

    def at_step(self, step: float, games: float | None = None) -> tuple[float, float, float]:
        n = games if isinstance(games, (int, float)) else interp(step, self.s, self.n)
        return n, step, interp(step, self.s, self.h)

    def at_hour(self, h: float) -> tuple[float, float, float]:
        return interp(h, self.h, self.n), interp(h, self.h, self.s), h


def rnd(v: float | None, k: int = 4):
    return None if v is None or not math.isfinite(v) else round(v, k) + 0.0


def pt(x: tuple, y: float, lo: float | None = None, hi: float | None = None) -> list:
    n, s, h = x
    p = [int(round(n)), int(round(s)), rnd(h), rnd(y)]
    return p + [rnd(lo), rnd(hi)] if lo is not None else p


def series(name: str, color, points: list, style: str = "line", smooth: bool = False, width: float = 2) -> dict:
    return {"name": name, "color": color, "style": style, "smooth": smooth, "width": width, "points": points}


def chart(cid: str, title: str, about: str, unit: str, ser: list[dict], refs: list[dict] | None = None,
          kind: str = "time", now: str = "", axis: str = "") -> dict | None:
    """A chart: its series with points, what it shows (`about`), where its numbers stand (`now`), and
    the title of its y axis (`axis`, else the unit)."""
    ser = [s for s in ser if s["points"]]
    if not ser:
        return None
    axis = axis or AXIS.get(cid) or AXIS.get(re.sub(r"\d+$", "", cid.split("-")[0])) or unit
    return {"id": cid, "kind": kind, "title": title, "about": about, "now": now, "unit": unit, "axis": axis,
            "series": ser, "refs": refs or []}


# the y axis's title of a chart, by its id (a chart of an opponent "vs-...", of a table "score2"...)
AXIS = {"built": "% of starting tickets", "tickets": "tickets a player a game", "points": "ticket points a player a game",
        "sampled": "ticket points a player a game", "tables": "the network's ticket points a game", "price": "% of the full price",
        "score": "points a player a game", "matches": "% of wins", "plateau": "% of first places", "vs": "% of first places",
        "width": "entropy of the policy", "memorize": "% of the results' spread"}


def wilson(k: float, n: float) -> tuple[float, float]:
    """The 95 % Wilson interval of a share k / n."""
    p, z2 = k / n, Z * Z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return mid - half, mid + half


def mean_share(cells: list[dict]) -> tuple[float, float, float]:
    """The mean first-place share of several cells and its 95 % interval (normal, cells independent)."""
    shares = [(c["first_places"] / c["games"], c["games"]) for c in cells]
    m = sum(p for p, _ in shares) / len(shares)
    se = math.sqrt(sum(p * (1 - p) / g for p, g in shares)) / len(shares)
    return m, max(0.0, m - Z * se), min(1.0, m + Z * se)


def opponent_order(names) -> list[str]:
    """The bots, then the phase ends from the newest, then any other opponent."""
    def key(name: str):
        m = PHASE.match(name)
        return (0, BOTS.index(name), "") if name in BOTS else (1, -int(m.group(1)), "") if m else (2, 0, name)
    return sorted(names, key=key)


class Phase:
    """One phase folder read: its training lines on the three axes, its measures, and its charts."""

    def __init__(self, folder: Path, number: int) -> None:
        self.folder, self.number = folder, number
        self.info = read_json(folder / "phase.json") or {}
        try:
            self.recipe = (folder / "recipe.toml").read_text(encoding="utf-8")
        except OSError:
            self.recipe = None
        lines = read_lines(folder / "log.jsonl")
        self.lines, self.hours = lines, running_hours(lines)
        self.rows, games, marks = [], 0, []
        for e, h in zip(lines, self.hours):
            if not isinstance(e.get("step"), (int, float)) or e.get("event") not in ("train", "start", "resume", "end"):
                continue
            if e["event"] == "train":
                games += line_games(e)
                self.rows.append({"n": games, "s": e["step"], "h": h, "line": e, "pools": pools(e)})
            marks.append((e["step"], games, h))
        self.clock = Clock(marks)
        self.measures = [m for m in read_lines(folder / "measures.jsonl")
                         if isinstance(m.get("step"), (int, float)) and m.get("games") and isinstance(m.get("first_places"), (int, float))]
        self.tickets = [t for t in read_lines(folder / "tickets.jsonl")
                        if isinstance(t.get("step"), (int, float)) and isinstance(t.get("ticket_points_per_seat"), (int, float))]
        self.widths = sorted((w for w in read_lines(folder / "width.jsonl")
                              if isinstance(w.get("step"), (int, float)) and isinstance(w.get("entropy"), (int, float))), key=lambda w: w["step"])
        if not self.info.get("name") and self.recipe and tomllib:
            try:
                about = tomllib.loads(self.recipe)
                self.info = {**self.info, **{k: about[k] for k in ("name", "about") if isinstance(about.get(k), str)}}
            except (ValueError, TypeError):
                pass
        self.done = bool(self.info.get("verdict"))
        # a finished phase is drawn up to its end network: what it trained after that snapshot - to its
        # stop, or before its rule was in place - did not reach the next phase
        held = re.search(r"(\d+)\.pt$", str(self.info.get("end_snapshot") or ""))
        self.cut = int(held.group(1)) if self.done and held else None
        # a run of the recipes snapshots every `snapshot_steps` steps (config.json); a snapshot off that
        # grid is the network a stop saved, and its measures are not drawn - unless it is the end network
        config = read_json(folder / "config.json") or {}
        every = config.get("snapshot_steps")
        if isinstance(every, int) and every > 0:
            self.measures = [m for m in self.measures if m["step"] % every == 0 or m["step"] == self.cut]
            self.tickets = [t for t in self.tickets if t["step"] % every == 0 or t["step"] == self.cut]
        if self.cut is not None:
            beyond = next((i for i, r in enumerate(self.rows) if r["s"] >= self.cut), None)
            self.rows = self.rows if beyond is None else self.rows[:beyond + 1]
            self.measures = [m for m in self.measures if m["step"] <= self.cut]
            self.tickets = [t for t in self.tickets if t["step"] <= self.cut]
            self.widths = [w for w in self.widths if w["step"] <= self.cut]
        ends = [self.clock.at_step(self.rows[-1]["s"])] if self.rows else []
        ends += [self.x_of(m) for m in self.measures + self.tickets]
        if self.end_step() is not None:
            ends.append(self.clock.at_step(self.end_step()))
        self.extent = {"n": max([e[0] for e in ends], default=0.0), "s": max([e[1] for e in ends], default=0.0),
                       "h": max([e[2] for e in ends] + (self.hours[-1:] if self.cut is None else []), default=0.0)}

    def x_of(self, m: dict) -> tuple[float, float, float]:
        """Where a measured snapshot falls: by its step on the training lines' clock. The games a measure
        line names are those of the last training line before it, which can be far behind the step;
        without training lines, those."""
        return self.clock.at_step(m["step"], None if len(self.clock.s) > 1 else m.get("train_games"))

    def end_step(self) -> int | float | None:
        """The step of a finished phase's end network: its end snapshot's, else its record's steps."""
        if self.cut is not None:
            return self.cut
        steps = self.info.get("steps")
        return steps if self.done and isinstance(steps, (int, float)) else None

    def header(self) -> dict:
        i = self.info
        return {"phase": self.number, "name": i.get("name") or f"Phase {self.number}", "about": i.get("about") or "",
                "rule": i.get("rule"), "verdict": i.get("verdict"), "numbers": i.get("numbers") or {},
                "start": i.get("start") or (self.lines[0].get("at") if self.lines else None), "end": i.get("end"),
                "steps": self.cut if self.cut is not None else i.get("steps", self.rows[-1]["s"] if self.rows else None),
                "games": i.get("games", self.rows[-1]["n"] if self.rows else None),
                "hours": i.get("hours", rnd(self.hours[-1], 2) if self.hours else None),
                "end_snapshot": i.get("end_snapshot"), "done": self.done, "last": self.lines[-1].get("at") if self.lines else None}

    # --- the training lines

    def at_table(self, row: dict, table: int, *keys):
        """A statistic of the network's games at tables of `table` in one training line: its league's
        pools there, weighted by their games, else the line's self-play at that table, else - a run of
        two-player self-play alone - the line itself."""
        got = [(p["g_games"], first_of(p, *keys)) for k, p in row["pools"].items() if (split_key(k) or ("", 0))[1] == table]
        got = [(g, v) for g, v in got if v is not None]
        if got:
            return sum(g * v for g, v in got) / sum(g for g, _ in got)
        line = row["line"]
        own = (line.get("selfplay_tables") or {}).get(str(table))
        if isinstance(own, dict) and own.get("g_games"):
            return first_of(own, *keys)
        if table == 2 and not line.get("selfplay_tables") and not row["pools"]:
            return first_of(line, *keys)
        return None

    def pooled(self, row: dict, *keys):
        """A statistic over all the line's games: its self-play and every pool of its league."""
        line = row["line"]
        got = [(line.get("g_games") or 0, first_of(line, *keys))] + [(p["g_games"], first_of(p, *keys)) for p in row["pools"].values()]
        got = [(g, v) for g, v in got if g and v is not None]
        return sum(g * v for g, v in got) / sum(g for g, _ in got) if got else None

    def line_series(self, name: str, color, value, smooth: bool = True, width: float = 2) -> dict:
        pts = []
        for r in self.rows:
            v = value(r)
            if v is not None:
                pts.append(pt((r["n"], r["s"], r["h"]), v))
        return series(name, color, pts, smooth=smooth, width=width)

    def tables_series(self, value) -> list[dict]:
        """A line a table size, and their mean where a line has all four."""
        out = [self.line_series(f"table of {t}", i, lambda r, t=t: value(r, t)) for i, t in enumerate(TABLES)]

        def mean(r):
            vals = [value(r, t) for t in TABLES]
            return None if any(v is None for v in vals) else sum(vals) / len(vals)
        return out + [self.line_series("mean of the tables", INK, mean, width=3)]

    # --- the charts

    def charts(self, elo: dict) -> list[dict]:
        """The phase's charts (`CHARTS`)."""
        out = []
        for what in CHARTS.get(self.number, OTHER):
            made = getattr(self, "chart_" + what)(elo) if what == "elo" else getattr(self, "chart_" + what)()
            out += [c for c in (made if isinstance(made, list) else [made]) if c]
        return out

    def last_row(self, value) -> dict | None:
        """The newest training line that has `value`."""
        return next((r for r in reversed(self.rows) if value(r) is not None), None)

    def ticket_points(self, move: str) -> list[dict]:
        """The ticket measure's lines by one way of moving, a snapshot each, by step."""
        by = {t["step"]: t for t in self.tickets if t.get("move") == move}
        return [by[s] for s in sorted(by)]

    def chart_built(self):
        def done(r):
            return first_of(r["line"], "g_player_completed_start", "g_completed_start")

        def kept(r):
            d, f = done(r), first_of(r["line"], "g_player_failed_start", "g_failed_start")
            return d + f if d is not None and f is not None and d + f > 0 else None

        def share(r):
            return 100 * done(r) / kept(r) if kept(r) else None
        end = self.end_rule()
        th = end.get("share") if end.get("rule") == "built" else (self.info.get("numbers") or {}).get("threshold")
        th = 100 * th if isinstance(th, (int, float)) and th <= 1 else th
        refs = [{"y": th, "label": f"success threshold {th:g} %"}] if isinstance(th, (int, float)) else []
        last = self.last_row(share)
        now = (f"now {share(last):.1f} %: completed {done(last):.2f} of {kept(last):.2f} taken, at step {last['s']:,}"
               + (f"; success threshold {th:g} %" if refs else "")) if last else NONE_YET
        return chart("built", "Share of starting tickets built",
                     "Starting tickets completed among those taken, a player in self-play: 100 % - all of them built; a "
                     "point a training line, every 5 minutes.", "%",
                     [self.line_series("starting tickets built, % of those taken", 2, share)], refs, now=now)

    def chart_tickets(self):
        def taken(r):
            return first_of(r["line"], "g_player_tickets", "g_tickets")

        def made(r):
            return first_of(r["line"], "g_player_completed", "g_completed")
        last = self.last_row(lambda r: None if made(r) is None else taken(r))
        return chart("tickets", "Tickets: taken and built",
                     "All the tickets of a game, the starting ones and those drawn, a player in self-play; a point a "
                     "training line, every 5 minutes.", "tickets",
                     [self.line_series("taken", 0, taken), self.line_series("built", 2, made)],
                     now=f"now taken {taken(last):.2f}, built {made(last):.2f}, at step {last['s']:,}" if last else NONE_YET)

    def chart_points(self):
        best = self.ticket_points("best")

        def average(r):
            return self.at_table(r, 2, "g_player_ticket_points", "g_ticket_points")
        end = self.end_rule()
        ours = end.get("rule") == "plateau" and end.get("measure") == "tickets best"
        level = end.get("reach") if ours else (self.info.get("numbers") or {}).get("level")
        refs = [{"y": level, "label": f"goal: best move {level:g}"}] if isinstance(level, (int, float)) else []
        now = "no measures of the best move yet"
        if best:
            vals = [t["ticket_points_per_seat"] for t in best]
            now = f"best move: first {vals[0]:.1f}, best {max(vals):.1f}, last {vals[-1]:.1f} (step {best[-1]['step']:,})"
            k, gain = (int(end.get("n", 5)), float(end.get("gain", 1.0))) if ours else (5, 1.0)
            if len(vals) >= 2 * k:
                now += (f"; the mean of the last {k} measures minus the {k} before: {sum(vals[-k:]) / k - sum(vals[-2 * k:-k]) / k:+.1f}"
                        f" (plateau - at most {gain:g})")
        last = self.last_row(average)
        now += f"; the average now {average(last):.1f}" if last else ""
        return chart("points", "Ticket points: the best move and the average",
                     "Best move - a measure at every snapshot: 1,024 games of two on the same deals by phase 2's rules, the "
                     "network playing its best move (its first choice, unless that lowers its score at once and it rates its "
                     "next choice within 5.1 logits of the first); average - the training games of the last minutes.", "points",
                     [series("best move (1,024 games of two on the same deals)", 2,
                             [pt(self.x_of(t), t["ticket_points_per_seat"]) for t in best], "dots"),
                      self.line_series("average: training games, the network moving by sampling", 0, average)], refs, now=now)

    def chart_sampled(self):
        got = self.ticket_points("sample")
        end = self.end_rule()
        level = end.get("level") if end.get("rule") == "level" and end.get("measure") == "tickets sample" else None
        refs = [{"y": level, "label": f"goal: {level:g}"}] if isinstance(level, (int, float)) else []
        vals = [t["ticket_points_per_seat"] for t in got]
        return chart("sampled", "Ticket points of two: moves as in training",
                     "Usual play - a measure at every snapshot: 1,024 games of two on the same deals by phase 2's rules, the "
                     "network choosing its move at random by its probabilities, as in training.", "points",
                     [series("usual play (1,024 games of two on the same deals)", 2,
                             [pt(self.x_of(t), t["ticket_points_per_seat"]) for t in got], "dots")], refs,
                     now=f"first {vals[0]:.1f}, best {max(vals):.1f}, last {vals[-1]:.1f} (step {got[-1]['step']:,})" if got else "no measures yet")

    def end_rule(self) -> dict:
        """The phase's end rule, from its recipe ({} without one)."""
        try:
            return dict(tomllib.loads(self.recipe).get("end", {})) if self.recipe and tomllib else {}
        except ValueError:
            return {}

    def chart_tables(self):
        def points(r, t):
            return self.at_table(r, t, "g_player_ticket_points", "g_ticket_points")

        def mean(r):
            vals = [points(r, t) for t in TABLES]
            return None if any(v is None for v in vals) else sum(vals) / len(vals)

        def apart(r, t):
            got = [self.at_table(r, t, *keys) for keys in (("g_player_tickets", "g_tickets"), ("g_player_completed", "g_completed"),
                                                           ("g_player_failed", "g_failed"))]
            return "" if None in got else f" (taken {got[0]:.2f}, completed {got[1]:.2f}, failed {got[2]:.3f})"
        last = self.last_row(mean)
        ser = [self.line_series(f"table of {t} players", i, lambda r, t=t: points(r, t)) for i, t in enumerate(TABLES)]
        return chart("tables", f"Phase {self.number}: the network's ticket points - tables of 2, 3, 4, 5 players and the mean",
                     "Self-play, games at tables of 2, 3, 4, 5 players in equal shares, every player the network itself, "
                     "moving by a sample of the policy, as in training; a completed ticket gives its points, a failed one as "
                     "many below; every point the last minutes.", "points",
                     ser + [self.line_series("mean of the tables", INK, mean, width=3)], [{"y": 0, "label": "zero"}],
                     now=(f"now: mean {mean(last):.1f}; " + "; ".join(f"at {t} - {points(last, t):.1f}{apart(last, t)}" for t in TABLES))
                     if last else NONE_YET)

    def chart_price(self):
        rows = [r for r in self.rows if isinstance(r["line"].get("route_price"), (int, float))]
        price = 100 * rows[-1]["line"]["route_price"] if rows else None
        return chart("price", "Route price, %", "The share of their points the claimed routes score.", "%",
                     [series("route price, % of the full", 2, [pt((r["n"], r["s"], r["h"]), 100 * r["line"]["route_price"]) for r in rows], "step")],
                     now=f"the price now {price:.1f} % of the full" + (" - full" if price >= 100 else " - rising") if rows else "")

    def chart_score(self):
        out = []
        league = any(r["pools"] for r in self.rows)
        for t in TABLES:
            def total(r, t=t):
                return self.at_table(r, t, "g_player_score", "g_score")

            def tickets(r, t=t):
                return self.at_table(r, t, "g_player_ticket_points", "g_ticket_points")

            def building(r, t=t):
                a, b = total(r), tickets(r)
                return None if a is None or b is None else a - b
            last = self.last_row(building)
            out.append(chart(f"score{t}", f"Points a game: table of {t} players",
                             ("The training games against the league, the network's" if league else "Self-play")
                             + "; building - the routes at their price and the longest trail's bonus; tickets - completed "
                               "plus, failed minus; every point the last minutes.", "points",
                             [self.line_series("all", 0, total, width=3), self.line_series("for building and the longest trail", 3, building),
                              self.line_series("for tickets", 2, tickets)],
                             now=f"now all {total(last):.1f}: building {building(last):.1f}, tickets {tickets(last):.1f}" if last else NONE_YET))
        return out

    def chart_table_tickets(self):
        """A chart a table size: the tickets of the network's game - taken (the starting ones and those
        drawn), built, failed - in the games against the league."""
        out = []
        league = any(r["pools"] for r in self.rows)
        for t in TABLES:
            def taken(r, t=t):
                return self.at_table(r, t, "g_player_tickets", "g_tickets")

            def built(r, t=t):
                return self.at_table(r, t, "g_player_completed", "g_completed")

            def failed(r, t=t):
                return self.at_table(r, t, "g_player_failed", "g_failed")
            last = self.last_row(lambda r, t=t: None if built(r) is None or failed(r) is None else taken(r))
            out.append(chart(f"tickets{t}", f"Tickets a game: table of {t} players",
                             ("The training games against the league, the network's" if league else "Self-play, a player's")
                             + " tickets: taken - the starting ones and those drawn later; built - completed; failed - not "
                               "completed at the end; every point the last minutes.", "tickets",
                             [self.line_series("taken", 0, taken, width=3), self.line_series("built", 2, built),
                              self.line_series("failed", 3, failed)],
                             now=f"now taken {taken(last):.2f}: built {built(last):.2f}, failed {failed(last):.2f}" if last else NONE_YET))
        return out

    def chart_matches(self):
        ser, now = [], []
        for i, bot in ((0, "ticket builder"), (3, "card hoarder")):
            cells = sorted((m for m in self.measures if m.get("opponent") == bot and m.get("players") == 2 and m.get("move") == "first"),
                           key=lambda m: m["step"])
            ser.append(series(f"against the {bot}, %", i, [pt(self.x_of(m), 100 * m["first_places"] / m["games"]) for m in cells], "dots"))
            if cells:
                now.append(f"against the {bot} {100 * cells[-1]['first_places'] / cells[-1]['games']:.1f} %")
        return chart("matches", "Matches with the bots: share of wins",
                     "400 games of two by the official rules, a measure at the snapshots; in the matches the network plays "
                     "its first choice, the most probable move, so it may lag behind its usual play.", "%", ser,
                     [{"y": 50, "label": "50 %"}], now=("now " + ", ".join(now)) if now else "")

    def goal_points(self, move: str = "sample", opponent: str | None = None) -> tuple[list, list[int]]:
        """The mean first-place share over the measured cells (opponent and table) of every snapshot
        that has them all, with its interval; and the tables of those cells."""
        lines = [m for m in self.measures if m.get("move") == move and (opponent is None or m.get("opponent") == opponent)]
        cells = {(m.get("opponent"), m.get("players")) for m in lines}
        by = defaultdict(dict)
        for m in lines:
            by[m["step"]].setdefault((m.get("opponent"), m.get("players")), m)
        pts = []
        for step in sorted(by):
            got = by[step]
            if len(got) == len(cells):
                mean, lo, hi = mean_share(list(got.values()))
                pts.append(pt(self.x_of(next(iter(got.values()))), 100 * mean, 100 * lo, 100 * hi))
        return pts, sorted({c[1] for c in cells if isinstance(c[1], int)})

    def chart_plateau(self):
        pts = [p[:4] for p in self.goal_points()[0]]
        end = self.end_rule()
        ours = end.get("rule") == "plateau" and end.get("measure", "goal") == "goal"
        k, gain = (int(end.get("n", 4)), float(end.get("gain", 1.0))) if ours else (4, 1.0)
        vals = [p[3] for p in pts]
        now = f"now {pts[-1][3]:.1f} % (step {pts[-1][1]:,})" if pts else "no measures yet"
        if len(vals) >= 2 * k:
            now += f"; the mean of the last {k} minus the {k} before: {sum(vals[-k:]) / k - sum(vals[-2 * k:-k]) / k:+.1f} points (the switch: at most {gain:g})"
        elif pts:
            now += f"; the switch needs {2 * k} measures, there are {len(vals)}"
        return chart("plateau", "Goal: share of wins, the mean over the opponents and the tables",
                     "Matches at the snapshots: about 400 games against each opponent at each table, official rules, the "
                     "network moving by sampling, as in training.", "%", [series("usual play: mean wins, %", 2, pts, "dots")], now=now)

    def chart_vs(self):
        opps = defaultdict(set)
        for r in self.rows:
            for k in r["pools"]:
                got = split_key(k)
                if got:
                    opps[got[0]].add(got[1])
        out = []
        for name in opponent_order(opps):
            tables = sorted(opps[name])
            # a small pool's games reach the lines seldom, a table at a time: the mean takes each
            # table's newest point of the last HOLD hours, at the lines that bring a new one
            lines, mean, last, newest = {t: [] for t in tables}, [], None, {}
            for r in self.rows:
                x, fresh = (r["n"], r["s"], r["h"]), False
                for t in tables:
                    p = r["pools"].get(f"{name}@{t}")
                    if p and isinstance(p.get("g_won"), (int, float)):
                        newest[t], fresh = (r["h"], 100 * p["g_won"]), True
                        lines[t].append(pt(x, newest[t][1]))
                won = {t: v for t, (h, v) in newest.items() if r["h"] - h <= HOLD}
                if fresh and len(won) == len(tables):
                    last = (sum(won.values()) / len(won), won)
                    mean.append(pt(x, last[0]))
            matches = {}
            for m in self.measures:
                if m.get("opponent") == name and m.get("move") == "sample" and m.get("players") in tables:
                    if m["step"] >= matches.get(m["players"], {}).get("step", -1):
                        matches[m["players"]] = m
            now = (f"now: mean {last[0]:.1f} %; " + ", ".join(f"at {t} - {last[1][t]:.1f} %" for t in tables)) if last else NONE_YET
            if matches:
                now += "; matches (about 400 games a table, the network moving by sampling): " + ", ".join(
                    f"at {t} - {100 * matches[t]['first_places'] / matches[t]['games']:.1f} % (step {matches[t]['step']:,})"
                    if t in matches else f"at {t} - not yet" for t in tables)
            slug, who = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"), f"the {name}" if name in BOTS else name
            out.append(chart(f"vs-{slug}", f"Wins against {who} by table",
                             f"Training games against {who}, every point the last minutes; the mean takes each table's "
                             "newest point of the last hour; an even player at tables of 2 / 3 / 4 / 5 wins 50 / 33 / 25 / 20 %.", "%",
                             [series(f"table of {t} players, %", TABLES.index(t), lines[t], smooth=True) for t in tables]
                             + [series("mean of the tables, %", INK, mean, smooth=True, width=3)], now=now))
        return out

    def chart_width(self):
        """How far the policy spreads its moves: the entropy of its training batches (a PPO phase),
        else of each snapshot on a fixed sample of the phase's positions (`deepttr.width`)."""
        def logged(r):
            return first_of(r["line"], "loss_entropy")
        if self.last_row(logged) is not None:
            last = self.last_row(logged)
            return chart("width", "How widely the policy spreads its moves",
                         "The entropy of the policy over the legal moves of the training's own games: 0 - always one move; the "
                         "lower, the more surely it plays one move and the fewer others it tries.", "entropy",
                         [self.line_series("entropy of the policy", 0, logged)],
                         now=f"last line: {logged(last):.3f}")
        pts = [pt(self.clock.at_step(w["step"]), w["entropy"]) for w in self.widths]
        if not pts:
            return None
        return chart("width", "How widely the policy spreads its moves",
                     f"The entropy of each snapshot's policy over the legal moves of {self.widths[-1].get('positions', 0):,} fixed "
                     "positions of the phase's games: 0 - always one move.", "entropy",
                     [series("entropy of the policy", 0, pts)],
                     now=f"last snapshot (step {self.widths[-1]['step']:,}): {self.widths[-1]['entropy']:.3f}")

    def chart_memorize(self):
        """What the critic foresees of the results of the games it trains on and of games it never
        saw, within one opponent at one table size (`trainer.critic_check`): the gap is what it has
        learned by heart."""
        def seen(r):
            v = r["line"].get("critic_seen")
            return 100 * v if isinstance(v, (int, float)) else None

        def fresh(r):
            v = r["line"].get("critic_fresh")
            return 100 * v if isinstance(v, (int, float)) else None
        last = self.last_row(fresh)
        if last is None:
            return None
        w = last["line"].get("critic_weight")
        gap = seen(last) - fresh(last)
        return chart("memorize", "The critic learning games by heart",
                     "How much of the games' results the critic foresees, within one opponent at one table size: on the games it "
                     "trains on and on games held out, which it never saw. A gap between the two is results learned by heart; the "
                     "critic's loss weighs less while the gap is wide.", "%",
                     [self.line_series("games it trains on, %", 0, seen), self.line_series("games it never saw, %", 1, fresh)],
                     now=(f"last line: {seen(last):.1f} % on its own games, {fresh(last):.1f} % on new ones, a gap of {gap:.1f} points; "
                          f"the critic's loss weight {w:.2f}" if isinstance(w, (int, float)) else ""))

    def chart_elo(self, elo: dict):
        return elo_chart(elo, self.number)


def signed(v: float) -> str:
    return f"{v:+,.0f}" if round(v) else "0"


def elo_chart(elo: dict, mark: int | None = None) -> dict | None:
    """The rating of every phase's end, the bots as lines across."""
    players = elo.get("players") or {}
    ends = sorted((int(m.group(1)), p) for name, p in players.items() if (m := PHASE.match(str(name))))
    if not ends:
        return None
    pts = [[k, rnd(p["elo"], 1), rnd(p.get("lo", p["elo"]), 1), rnd(p.get("hi", p["elo"]), 1)] for k, p in ends]
    games = elo.get("games")
    top = max(ends, key=lambda e: e[1]["elo"])
    bots = [f"the {b} {signed(players[b]['elo'])}" for b in BOTS if b in players]
    out = chart("elo", "Rating of each phase's end",
                "Every phase's end network and the two bots on one Elo scale, the ticket builder at 0, from duplicate "
                f"matches at a table of two{f' ({games:,} games)' if isinstance(games, int) else ''}, everyone by its "
                "first choice; bars: 95 % interval.", "Elo",
                [series("end of the phase", 0, pts, "dots")],
                [{"y": players[b]["elo"], "label": b} for b in BOTS if b in players], kind="phases",
                now=f"the highest: phase {top[0]}, {signed(top[1]['elo'])} (95 %: {signed(top[1].get('lo', top[1]['elo']))} to "
                    f"{signed(top[1].get('hi', top[1]['elo']))})" + (f"; {', '.join(bots)}" if bots else ""))
    if out and mark is not None:
        out["mark"] = mark
    return out


def elo_view(elo: dict) -> dict:
    """The page of the ratings: the scale as a table, player by rating, and the rating of each phase's end."""
    players = elo.get("players") or {}
    ladder = [{"name": n, "elo": rnd(p["elo"], 1), "lo": rnd(p["lo"], 1), "hi": rnd(p["hi"], 1), "games": p.get("games")}
              for n, p in sorted(players.items(), key=lambda kv: -kv[1]["elo"])]
    return {"ladder": ladder, "anchor": elo.get("anchor"), "matches": elo.get("matches"), "games": elo.get("games"),
            "charts": [c for c in (elo_chart(elo),) if c]}


def ratings(root: Path) -> dict:
    """elo.json as {"players": {name: {"elo", "lo", "hi", "games"}}, "games"}; empty without one."""
    data = read_json(root / "elo.json")
    if not isinstance(data, dict):
        return {}
    players = data.get("players") or {}
    if isinstance(players, list):
        players = {p.get("name"): p for p in players if isinstance(p, dict)}
    out = {}
    for name, p in players.items():
        r = first_of(p, "elo", "rating") if isinstance(p, dict) else None
        if r is not None:
            out[str(name)] = {"elo": r, "lo": first_of(p, "lo") if first_of(p, "lo") is not None else r,
                              "hi": first_of(p, "hi") if first_of(p, "hi") is not None else r, "games": p.get("games")}
    games = data.get("games")
    if not isinstance(games, int):
        played = [p.get("games") for p in out.values() if isinstance(p.get("games"), int)]
        games = sum(played) // 2 if played else None
    return {"players": out, "games": games, "matches": data.get("matches") if isinstance(data.get("matches"), int) else None,
            "anchor": data.get("anchor") if isinstance(data.get("anchor"), str) else None}


def phase_folders(root: Path) -> list[tuple[int, Path]]:
    found = []
    for d in root.glob("phase[0-9][0-9]"):
        if d.is_dir():
            found.append((int(d.name[5:]), d))
    return sorted(found)


def version(root: Path) -> str:
    """Changes whenever a file the views are read from changes."""
    parts = []
    for path in [root / "elo.json"] + [d / f for _, d in phase_folders(root) for f in FILES]:
        try:
            st = path.stat()
            parts.append(f"{path.name}:{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            parts.append(f"{path.name}:-")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def shifted(points: list, by: dict) -> list:
    return [[p[0] + by["n"], p[1] + by["s"], rnd(p[2] + by["h"])] + p[3:] for p in points]


def curriculum(phases: list[Phase], elo: dict) -> dict:
    """All the phases on one time line: a band a phase, and the charts that run across them."""
    bands, start = [], {"n": 0.0, "s": 0.0, "h": 0.0}
    for ph in phases:
        bands.append({"phase": ph.number, "name": ph.header()["name"], "from": dict(start),
                      "to": {k: start[k] + ph.extent[k] for k in start}})
        start = bands[-1]["to"]
    bots, points = [[] for _ in BOTS], []
    for ph, band in zip(phases, bands):
        off = band["from"]
        for i, bot in enumerate(BOTS):
            cells = sorted((m for m in ph.measures if m.get("opponent") == bot and m.get("players") == 2 and m.get("move") == "first"),
                           key=lambda m: m["step"])
            bots[i] += shifted([pt(ph.x_of(m), 100 * m["first_places"] / m["games"],
                                   *(100 * v for v in wilson(m["first_places"], m["games"]))) for m in cells], off)
            if cells:
                bots[i].append(None)  # no line from one phase into the next
        mine = [pt((r["n"], r["s"], r["h"]), v) for r in ph.rows if (v := ph.pooled(r, "g_player_score", "g_score")) is not None]
        points += shifted(mine, off) + ([None] if mine else [])
    charts = [elo_chart(elo),
              chart("bots", "Wins against the bots, all phases",
                    "Matches at a table of two on deals of their own, about 400 games a measured snapshot, the network "
                    "by its first choice; band: 95 % interval. The rules of the first phases are not the official ones "
                    "the matches are played by.", "%",
                    [series(f"against the {bot}", i, [p for p in bots[i]], "dots") for i, bot in enumerate(BOTS)],
                    [{"y": 50, "label": "even"}], axis="% of wins"),
              chart("points", "Points a game in training, all phases",
                    "The network's mean final score in its training games, all tables and opponents together; the rules "
                    "and the opponents change from phase to phase.", "points",
                    [series("points a game", 0, points, smooth=True)], axis="points a game")]
    for c in charts:
        if c:
            for s in c["series"]:
                while s["points"] and s["points"][-1] is None:
                    s["points"].pop()
    return {"bands": bands, "extent": dict(start), "charts": [c for c in charts if c]}


def newest_snapshot(root: Path) -> dict | None:
    """The newest snapshot of the newest phase that has one: its phase and step (`deepttr.prefs`)."""
    for _, d in sorted(phase_folders(root), reverse=True):
        steps = [int(p.stem) for p in (d / "snapshots").glob("*.pt") if p.stem.isdigit()]
        if steps:
            return {"phase": int(d.name[-2:]), "step": max(steps)}
    return None


def load(root: str | Path) -> dict:
    """Every view of a run root: {"version", "phases": [headers], "views": {"curriculum": ..., "elo": ..., "explain": ...,
    "1": ...}}."""
    root = Path(root)
    elo = ratings(root)
    phases = [Phase(d, k) for k, d in phase_folders(root)]
    views = {"curriculum": {"view": "curriculum", **curriculum(phases, elo)}, "elo": {"view": "elo", **elo_view(elo)}}
    # Explain Skills: what the newest network prefers, else the published one (the page asks /prefs)
    views["explain"] = {"view": "explain", "network": newest_snapshot(root) or {"published": True}, "charts": []}
    for ph in phases:
        end = None
        if ph.end_step() is not None:
            n, s, h = ph.clock.at_step(ph.end_step())
            end = {"n": int(round(n)), "s": int(s), "h": rnd(h)}
        views[str(ph.number)] = {"view": ph.number, "header": {**ph.header(), "recipe": ph.recipe},
                                 "extent": {k: rnd(v) for k, v in ph.extent.items()}, "end": end, "charts": ph.charts(elo)}
    return {"version": version(root), "root": root.name, "phases": [ph.header() for ph in phases], "views": views}
