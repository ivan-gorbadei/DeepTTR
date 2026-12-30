"""The phases of the network's training, run in order.

usage: python -m deepttr.curriculum RUN_ROOT [--phases 1-9] [--devices cuda:0,cuda:1] [--measure-device cuda:1]
                                    [--width 512 --depth 12 --heads 8]
                                    [--check STEPS]

The training is phases 1 to 9. Phase 10 went on from the large network's phase 9 for another 4.4 million
games and brought no gain on the rating scale (docs/training.md); it runs only when asked for, --phases 10.

Each phase is a recipe (deepttr/recipes/phaseNN.toml): what it trains, how, against whom, and when it
ends. Phase N runs in RUN_ROOT/phaseNN - the trainer and its workers, and beside them the measures of
its snapshots (`deepttr.measure`). It starts from the network the phase before it ended with, and its
league holds the bots and the ends of the earlier phases its recipe names. It ends by its rule:

- `built`: the players complete this share of the tickets they keep at the start (the training's
  own games, its newest line); it fails after `most_games` games short of it;
- `full_price`: once the route price has risen to the whole;
- `plateau`: once its `measure` has stopped rising: the mean of the last `n` measured snapshots no
  more than `gain` points above the mean of the `n` before them, and with `reach`, once the measure
  has also reached that. The measure is the goal against the league (`goal`: the share of games
  won in percent, the mean over the opponents and the tables) or the ticket points a seat on the
  fixed deals of `deepttr.measure.ticket_measure`, by the first choice (`tickets first`), the best
  move (`tickets best`, `play.BestMove`) or a sample of the policy (`tickets sample`). The phase
  ends at the first measured snapshot where the rule holds, and that snapshot is its end network;
- `level`: once its `measure` (as for `plateau`) has reached `level` at a measured snapshot, which
  is its end network;
- `games`: once the training has played this many games, the league's too; its end network is the
  first measured snapshot at or past them;
- `steps`: after this many training steps - the checks of the recipes (`--check`);
- `open`: no rule - the phase trains until a file `STOP` stops it, and goes on when run again.

The end network is RUN_ROOT/phaseNN/end.pt, and RUN_ROOT/phaseNN/phase.json records how the phase
ended, its numbers and what it cost. A phase with a phase.json is not run again, so the command goes
on where it stopped. In the championship phases the share of games against each network of the
league, a bot's as a network's, follows (1 - w)^2 within a table, w the share of games the network
wins against it, measured before the phase starts in 120 games a table, so that it meets most the
opponents it loses to.

After each phase the championship of the ends so far and the two bots (`deepttr.championship`) plays
its new pairs beside the next phase, on the measures' device, and rewrites RUN_ROOT/elo.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from deepttr.measure import goal, read_lines

TABLES = (2, 3, 4, 5)
PHASES = 9  # the phases a run has unless --phases says otherwise
RECIPES = Path(__file__).resolve().parent / "recipes"
PLACES_GAMES = 120  # games a table of the measure that sets a championship's places
POLL = 60.0  # seconds between two looks at a phase under way
BOTS = {"heuristic": "ticket builder", "hoard": "card hoarder"}


def built_share(line: dict) -> float | None:
    """A training line's share of the starting tickets its players completed, of those they kept."""
    done, failed = line.get("g_player_completed_start"), line.get("g_player_failed_start")
    if done is None or failed is None or done + failed <= 0:
        return None
    return float(done) / float(done + failed)


def trained(run: Path) -> dict:
    """What a phase has trained so far: steps, games (the league's too) and hours since its start."""
    log = read_lines(run / "log.jsonl")
    train = [e for e in log if e.get("event") == "train"]
    starts = [e["at"] for e in log if e.get("event") == "start" and "at" in e]
    games = sum(int(e.get("g_games", 0)) + sum(int(p.get("g_games", 0)) for p in (e.get("league") or {}).values()) for e in train)
    hours = (time.time() - time.mktime(time.strptime(starts[0][:19], "%Y-%m-%dT%H:%M:%S"))) / 3600 if starts else 0.0
    steps = [int(e["step"]) for e in train] + [int(e.get("step", 0)) for e in log if e.get("event") == "end"]
    return {"steps": max(steps, default=0), "games": int(games), "hours": round(hours, 2)}


def goals(run: Path, cells: int, move: str = "sample") -> list[tuple[int, float]]:
    """(step, goal) of every snapshot whose `cells` measures (opponents x tables) are all in."""
    by_step: dict[int, list[dict]] = {}
    for line in read_lines(run / "measures.jsonl"):
        if line.get("move") == move:
            by_step.setdefault(int(line["step"]), []).append(line)
    return [(step, goal(lines, move)) for step, lines in sorted(by_step.items()) if len(lines) >= cells]


def snapshot_grid(run: Path) -> int:
    """The steps between two snapshots of the phase (its config.json); 0 when not known."""
    try:
        return int(json.loads((run / "config.json").read_text(encoding="utf-8")).get("snapshot_steps") or 0)
    except (OSError, ValueError, AttributeError):
        return 0


def series(run: Path, measure: str, cells: int) -> list[tuple[int, float]]:
    """(step, value) of every measured snapshot by a plateau's measure: the goal in percent, or the
    ticket points a seat on the fixed deals by the first choice or a sample of the policy. A snapshot
    off the phase's grid of snapshots - the network a stop saved - is not counted."""
    every = snapshot_grid(run)
    if measure == "goal":
        got = [(step, 100 * g) for step, g in goals(run, cells)]
    else:
        kind, _, move = measure.partition(" ")
        if kind != "tickets" or move not in ("first", "best", "sample"):
            raise ValueError(f"unknown measure {measure!r}")
        got = sorted({int(e["step"]): float(e["ticket_points_per_seat"]) for e in read_lines(run / "tickets.jsonl")
                      if e.get("move") == move and e.get("ticket_points_per_seat") is not None}.items())
    return [(step, v) for step, v in got if not every or step % every == 0]


def snapshot_games(run: Path) -> list[tuple[int, int]]:
    """(step, training games so far) of every measured snapshot on the phase's grid, by step."""
    every, got = snapshot_grid(run), {}
    for line in read_lines(run / "measures.jsonl"):
        if line.get("train_games") is not None:
            got.setdefault(int(line["step"]), int(line["train_games"]))
    return [(step, games) for step, games in sorted(got.items()) if not every or step % every == 0]


def steps_of(end: dict) -> int:
    """The trainer's steps by an end rule: those of `steps`, else 0 - until the curriculum stops it."""
    return int(end.get("steps", 0)) if end["rule"] == "steps" else 0


def verdict(run: Path, end: dict, cells: int = 0) -> tuple[str | None, dict]:
    """("ended" | "failed" | None, the numbers): the phase's end rule on the run so far."""
    rule = end["rule"]
    if rule == "open":
        return None, {}
    if rule == "built":
        shares = [(e, built_share(e)) for e in read_lines(run / "log.jsonl") if e.get("event") == "train"]
        shares = [(e, s) for e, s in shares if s is not None]
        if shares and shares[-1][1] >= end["share"]:
            return "ended", {"built": round(shares[-1][1], 4), "step": shares[-1][0]["step"]}
        if trained(run)["games"] >= end["most_games"]:
            return "failed", {"built": round(shares[-1][1], 4) if shares else None, "games": trained(run)["games"]}
        return None, {}
    if rule == "steps":
        ends = [e.get("step", 0) for e in read_lines(run / "log.jsonl") if e.get("event") == "end"]
        if max(ends + [trained(run)["steps"]]) >= end["steps"]:
            return "ended", {"steps": end["steps"]}
        return None, {}
    if rule == "full_price":
        done = run / "full_price.json"
        return ("ended", json.loads(done.read_text(encoding="utf-8"))) if done.exists() else (None, {})
    if rule == "games":  # the first measured snapshot at or past the games
        for step, games in snapshot_games(run):
            if games >= int(end["games"]):
                return "ended", {"games": games, "step": step}
        return None, {}
    if rule == "level":  # the first measured snapshot at the level
        measure = end["measure"]
        for i, (step, v) in enumerate(series(run, measure, cells)):
            if v >= float(end["level"]):
                return "ended", {"goal" if measure == "goal" else "ticket_points": round(v, 2), "level": float(end["level"]),
                                 "checks": i + 1, "step": step}
        return None, {}
    if rule == "plateau":  # the first measured snapshot at which it holds, however late it is looked at
        k, gain, reach = int(end.get("n", 4)), float(end.get("gain", 1.0)), end.get("reach")
        measure = end.get("measure", "goal")
        points = series(run, measure, cells)
        top = None
        for i, (step, v) in enumerate(points):
            top = v if top is None else max(top, v)
            if i + 1 < 2 * k or (reach is not None and top < float(reach)):
                continue
            last = sum(x for _, x in points[i + 1 - k:i + 1]) / k
            before = sum(x for _, x in points[i + 1 - 2 * k:i + 1 - k]) / k
            if last - before <= gain:
                return "ended", {"goal" if measure == "goal" else "ticket_points": round(last, 2), "rise": round(last - before, 2),
                                 "checks": i + 1, "step": step, **({"top": round(top, 2)} if reach is not None else {})}
        return None, {}
    raise ValueError(f"unknown end rule {rule!r}")


def places(names: list[str], wins: dict[tuple[str, int], float], totals: dict[int, float]) -> dict[str, dict[int, float]]:
    """Each network's share of a worker's games at each table: (1 - w)^2 among the networks of the
    league, scaled to the table's total. An opponent not met yet counts as an even one, w = 1/table."""
    out: dict[str, dict[int, float]] = {name: {} for name in names}
    for table, total in totals.items():
        weight = {name: (1 - wins.get((name, table), 1 / table)) ** 2 for name in names}
        norm = sum(weight.values()) or 1.0
        for name in names:
            out[name][table] = round(total * weight[name] / norm, 4)
    return out


def recipe(n: int) -> dict:
    """Phase `n`'s recipe."""
    with (RECIPES / f"phase{n:02d}.toml").open("rb") as fh:
        return tomllib.load(fh)


def phase_dir(root: Path, n: int) -> Path:
    return root / f"phase{n:02d}"


def end_of(root: Path, n: int) -> Path:
    """The network phase `n` ended with; it must be there."""
    path = phase_dir(root, n) / "end.pt"
    if not path.is_file():
        raise SystemExit(f"{path}: phase {n} has not ended, and a later phase needs its network")
    return path


def player_of(root: Path, player: str) -> str:
    """A recipe's player: a bot of the engine as it is, "phase N" the end of phase N of this run."""
    if player in BOTS:
        return player
    if player.startswith("phase "):
        return str(end_of(root, int(player.split()[1])))
    raise ValueError(f"unknown player {player!r}")


def measured_wins(root: Path, start: Path, names: dict[str, str], device: str | None) -> dict[tuple[str, int], float]:
    """The share of games the starting network wins against each opponent at each table, a network
    or a bot, by a sample of its policy as it trains: the measure behind a championship's places."""
    from deepttr import measure
    from deepttr import net as netmod
    from deepttr.play import Bot, Evaluator

    me = Evaluator(netmod.load(start)[0], device)
    wins = {}
    for name, path in names.items():
        rival = Bot(path) if path in BOTS else Evaluator(netmod.load(path)[0], device)
        for table in TABLES:
            line = measure.table_match(me, rival, table, deals=PLACES_GAMES // table, sample=True)
            wins[(name, table)] = line["first_places"] / line["games"]
    return wins


def config_of(root: Path, rec: dict, devices: tuple[str, ...], device: str | None, size: dict | None = None):
    """The phase's TrainConfig, its league resolved: the earlier phases' ends, and the places of a
    championship phase. Also returns what set the places, for the phase's record. `size`: the width,
    depth and heads of the run's network, given to phase 1, the one that builds it (the later phases
    start from the end before them and keep its size)."""
    from deepttr.train.config import Opponent, TrainConfig

    n = rec["phase"]
    train = dict(rec.get("train", {}))
    if "tables" in train:
        train["tables"] = tuple(train["tables"])
    league = rec.get("league", [])
    placed = [o["name"] for o in league if o["shares"] == "places"]
    shares, chosen = {}, {}
    if placed:
        totals = {int(k): float(v) for k, v in rec["places"]["totals"].items()}
        wins = measured_wins(root, end_of(root, n - 1), {o["name"]: player_of(root, o["player"]) for o in league
                                                         if o["shares"] == "places"}, device)
        shares = places(placed, wins, totals)
        chosen = {"wins": {f"{k}@{t}": round(w, 4) for (k, t), w in sorted(wins.items())}, "shares": shares}
    opponents = tuple(Opponent(o["name"], player_of(root, o["player"]),
                               shares[o["name"]] if o["shares"] == "places" else {int(k): float(v) for k, v in o["shares"].items()})
                      for o in league)
    end = rec["end"]
    if n == 1:
        train.update({k: v for k, v in (size or {}).items() if v})
    cfg = TrainConfig(init=None if n == 1 else str(end_of(root, n - 1)), steps=steps_of(end), league=opponents, devices=devices, **train)
    return cfg.check(), chosen


def measure_plan(cfg, rec: dict) -> dict:
    """What is measured of the phase's snapshots: every phase against the two bots at a table of two by
    its first choice (a line across the whole training); a phase with a league against each of its
    opponents at every table by a sample of its policy (its goal); the ticket measures it names."""
    def spec(o):
        return {"name": o.name, "bot": o.player} if o.bot else {"name": o.name, "path": o.player}

    groups = [{"opponents": [{"name": name, "bot": bot} for bot, name in BOTS.items()], "tables": [2], "move": "first"}]
    if cfg.league:
        groups.append({"opponents": [spec(o) for o in cfg.league], "tables": list(TABLES), "move": "sample"})
    return {"matches": groups, "tickets": rec.get("measure", {}).get("tickets", [])}


def start(cmd: list[str], out: Path) -> subprocess.Popen:
    log = out.open("ab")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def end_network(run: Path, rec: dict, numbers: dict | None = None) -> Path:
    """The network the phase ends with: at full price the snapshot of that step, by a plateau, a
    level or games the snapshot its rule held at, else the last."""
    if rec["end"]["rule"] == "full_price":
        return Path(json.loads((run / "full_price.json").read_text(encoding="utf-8"))["end"])
    if rec["end"]["rule"] in ("plateau", "level", "games") and numbers and "step" in numbers:
        held = run / "snapshots" / f"{int(numbers['step']):08d}.pt"
        if held.is_file():
            return held
    return max(run.glob("snapshots/*.pt"), key=lambda p: int(p.stem))


def say(*parts) -> None:
    print(*parts, flush=True)


def run_phase(root: Path, n: int, devices: tuple[str, ...], measure_device: str | None, log=say, check: int = 0,
              size: dict | None = None) -> dict:
    """Phase `n`, from its start or where it stopped, to its end; its record. `check`: a check of the
    recipe - the phase trains this many steps and ends, whatever its rule. `size`: the network's
    (`config_of`)."""
    run, rec = phase_dir(root, n), recipe(n)
    if check:
        rec = {**rec, "end": {"rule": "steps", "steps": check}}
    done = run / "phase.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    run.mkdir(parents=True, exist_ok=True)
    if (run / "config.json").exists():  # a phase to resume keeps the league and places it started with; its end is the recipe's
        from deepttr.train.config import TrainConfig

        cfg = TrainConfig.load(run / "config.json")
        cfg.steps = steps_of(rec["end"])
        cfg.save(run / "config.json")
        chosen = json.loads((run / "places.json").read_text(encoding="utf-8")) if (run / "places.json").exists() else {}
    else:
        cfg, chosen = config_of(root, rec, devices, measure_device, size)
        cfg.save(run / "config.json")
        if chosen:
            (run / "places.json").write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    plan = measure_plan(cfg, rec)
    (run / "measure.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(RECIPES / f"phase{n:02d}.toml", run / "recipe.toml")
    cells = len(plan["matches"][-1]["opponents"]) * len(TABLES) if cfg.league else 0
    log(f"phase {n}, {rec['name']}: {rec['end']['rule']}")
    trainer = start([sys.executable, "-m", "deepttr.train.trainer", str(run), "--config", str(run / "config.json")], run / "trainer.out")
    measurer = start([sys.executable, "-m", "deepttr.measure", str(run), str(run / "measure.json")]
                     + (["--device", measure_device] if measure_device else []), run / "measure.out")
    state, numbers, stopping = None, {}, False
    while trainer.poll() is None:
        state, numbers = verdict(run, rec["end"], cells)
        if state and not stopping:
            (run / "STOP").write_text(state, encoding="utf-8")
            stopping = True
        time.sleep(POLL)
    if state is None:
        state, numbers = verdict(run, rec["end"], cells)
    if state is None:
        measurer.terminate()
        raise SystemExit(f"phase {n}: the trainer stopped (exit code {trainer.returncode}) before the phase's end; "
                         f"see {run / 'trainer.out'} - the command goes on from here when run again")
    end = end_network(run, rec, numbers)
    shutil.copyfile(end, run / "end.pt")
    lines, cost = read_lines(run / "log.jsonl"), trained(run)
    # steps: the end network's; the cost: the steps, games and hours trained in all, to the stop
    record = {"phase": n, "name": rec["name"], "about": " ".join(rec["about"].split()),
              "start": next((e["at"] for e in lines if e.get("event") == "start"), None), "end": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "rule": rec["end"]["rule"], "verdict": state, "numbers": numbers, **cost,
              "steps": int(end.stem) if end.stem.isdigit() else cost["steps"], "trained_steps": cost["steps"],
              "end_snapshot": str(end.relative_to(run)).replace("\\", "/"), **({"places": chosen} if chosen else {})}
    done.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    measurer.wait()  # it measures the last snapshot and ends
    log(f"phase {n} {state}: {numbers}; its network of step {record['steps']}; {cost['steps']} steps trained, "
        f"{cost['games']} games, {cost['hours']} h")
    if state == "failed":
        raise SystemExit(f"phase {n} failed: {numbers}")
    return record


def keep_ratings(root: Path, device: str | None, job: subprocess.Popen | None, rated: int) -> tuple[subprocess.Popen | None, int]:
    """The championship of the phases ended so far (`deepttr.championship`), beside the next phase:
    started once a phase has ended that it has not rated yet, one at a time. It plays only the pairs
    not played yet and rewrites RUN_ROOT/elo.json. Returns the job and the number of ends it rates."""
    ends = len(list(root.glob("phase*/end.pt")))
    if ends <= rated:
        return job, rated
    if job is not None:
        job.wait()
    cmd = [sys.executable, "-m", "deepttr.championship", str(root)] + (["--device", device] if device else [])
    return start(cmd, root / "championship.out"), ends


def phases_of(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m deepttr.curriculum", description="Run the phases of the training in order.")
    ap.add_argument("root", help="the run's folder: a folder phaseNN for each phase")
    ap.add_argument("--phases", default=f"1-{PHASES}", help="the phases to run, e.g. 1-9 or 5")
    ap.add_argument("--devices", default="", help="the training's devices, e.g. cuda:0,cuda:1 (default: every CUDA card, else MPS, else the CPU)")
    ap.add_argument("--measure-device", default=None, help="where the measures run (default: the best the machine has)")
    ap.add_argument("--check", type=int, default=0, metavar="STEPS",
                    help="a check of the recipes: every phase trains this many steps and ends, the next starting from it")
    for k, small in (("width", 256), ("depth", 6), ("heads", 4)):
        ap.add_argument(f"--{k}", type=int, default=0, help=f"the network's {k}, built by phase 1 (default: {small}, the small network's)")
    a = ap.parse_args()
    root = Path(a.root)
    devices = tuple(d for d in a.devices.split(",") if d)
    job, rated = None, 0
    for n in phases_of(a.phases):
        run_phase(root, n, devices, a.measure_device, check=a.check, size={"width": a.width, "depth": a.depth, "heads": a.heads})
        job, rated = keep_ratings(root, a.measure_device, job, rated)
    if job is not None:
        job.wait()


if __name__ == "__main__":
    main()
