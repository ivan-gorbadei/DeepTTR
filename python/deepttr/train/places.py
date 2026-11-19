"""The league's places by the phase's own measures (`TrainConfig.places_follow`).

A championship phase sets each network of its league a share of the games at each table by how
often the network that starts the phase beats it (`curriculum.places`: (1 - w)^2). With
`places_follow` the shares follow the network as it trains: the trainer reads the measure of every
snapshot (`measures.jsonl`, the league's networks at every table by a sample of the policy), and
once EVERY snapshots have each of them measured, it sets the shares again from their win rates
pooled, each table keeping the league's total there, and writes them to `league.json`; the workers
read the file and make again the pools whose games or seats it changes (`worker.Worker.replan`).
The league's bots keep their shares.

    league.json    {"upto": the newest snapshot's step used, "steps": [the steps], "wins":
                   {"<name>@<table>": w}, "shares": {name: {table: share}}}
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from deepttr.train.config import TrainConfig
from deepttr.train.process import write_text

FILE = "league.json"
EVERY = 5  # the snapshots measured whole between two settings of the shares


def read(run: Path) -> dict | None:
    """The shares set last, or None before the first or for a file that cannot be read now."""
    try:
        data = json.loads((Path(run) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("shares"), dict) else None


def apply(cfg: TrainConfig, data: dict | None) -> TrainConfig:
    """`cfg` with its league's networks at the shares of `data` (`read`); the bots as they are."""
    if not data:
        return cfg
    shares = data["shares"]
    league = tuple(o if o.bot or o.name not in shares else replace(o, shares={int(k): float(v) for k, v in shares[o.name].items()})
                   for o in cfg.league)
    return replace(cfg, league=league)


class Follow:
    """The trainer's side: the measures read as they come, the shares set every EVERY snapshots."""

    def __init__(self, run: Path, cfg: TrainConfig, say) -> None:
        self.run, self.say = Path(run), say
        self.names = [o.name for o in cfg.league if not o.bot]
        totals = {n: sum(o.shares.get(n, 0.0) for o in cfg.league if not o.bot) for n in cfg.tables}
        self.totals = {n: t for n, t in totals.items() if t > 0}
        last = read(self.run)
        self.upto = int(last["upto"]) if last else -1
        self.at = 0  # the bytes of measures.jsonl read
        self.cells: dict[int, dict[tuple[str, int], tuple[int, int]]] = {}

    def tick(self) -> dict | None:
        """The new lines of the measures; the shares set again when EVERY snapshots past the last
        setting have every network at every table measured -> what was written, or None."""
        path = self.run / "measures.jsonl"
        try:
            with path.open("rb") as fh:
                fh.seek(self.at)
                chunk = fh.read()
        except OSError:
            return None
        end = chunk.rfind(b"\n") + 1  # a line still being written waits for the next time
        self.at += end
        for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("move") != "sample" or m.get("opponent") not in self.names or m.get("players") not in self.totals:
                continue
            if int(m["step"]) > self.upto and m.get("games"):
                self.cells.setdefault(int(m["step"]), {})[(m["opponent"], int(m["players"]))] = (int(m["first_places"]), int(m["games"]))
        whole = len(self.names) * len(self.totals)
        steps = sorted(s for s, c in self.cells.items() if len(c) == whole)
        if len(steps) < EVERY:
            return None
        from deepttr.curriculum import places

        wins = {}
        for key in self.cells[steps[0]]:
            won = sum(self.cells[s][key][0] for s in steps)
            wins[key] = won / sum(self.cells[s][key][1] for s in steps)
        shares = places(self.names, wins, self.totals)
        data = {"upto": steps[-1], "steps": steps, "wins": {f"{o}@{n}": round(w, 4) for (o, n), w in sorted(wins.items())},
                "shares": {o: {str(n): v for n, v in sorted(s.items())} for o, s in shares.items()}}
        write_text(self.run / FILE, json.dumps(data, indent=1) + "\n")
        self.upto = steps[-1]
        self.cells = {s: c for s, c in self.cells.items() if s > self.upto}
        self.say(event="places", **data)
        return data
