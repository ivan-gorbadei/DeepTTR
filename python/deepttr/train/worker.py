"""A self-play worker: games on one device, written as shards for the trainer.

The trainer starts one worker a device (`run`). A worker keeps pools of games of the engine
(`_engine.SelfPlay`), laid out by `plan`: self-play, a pool for each opponent of the league at each
table size, and the look-ahead's pool. Each round
(`Worker.round`) every pool advances its games to their next decisions; the learner's decisions of
all the pools are evaluated in one call of the newest network and each frozen network's in one call
of its own; the moves go back to the pools, and the records of finished games to the pools' shards.
Every 30 seconds the worker takes the trainer's newest network and route price, and with
`places_follow` the league's shares the trainer set last (`train.places`); it waits while the
trainer owes more than MAX_OWED training samples, so that no more positions are made than are
trained on. Every ten minutes it writes a `selfplay` line: its pace and the pools' counters.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from deepttr import net as netmod
from deepttr.play import Evaluator
from deepttr.train import places as PL
from deepttr.train import replay as R
from deepttr.train.config import TrainConfig
from deepttr.train.process import compiles, logger, read_float, set_threads

MAX_OWED = 200_000
RELOAD_SECONDS, LINE_SECONDS, OWED_SECONDS = 30, 600, 5
CHUNK = 4096  # rows a network evaluates at once
TICKET_SLOTS = 2048  # the teacher's playouts of the choices of tickets under way at once
LOOK_GAMES, LOOK_SLOTS = 256, 8192  # the look-ahead's games a worker, and its playouts under way at once
# the engine's threads a pool, unless the run sets them: the pools of a round take their turns, and
# with many more threads a pool they spend their time waking and waiting on them
THREADS = 12


@dataclass
class Pool:
    """A pool of games of a worker, as `plan` lays it out: against `opponent` ("self" or an
    opponent's name); `nets`, the frozen networks of its seats (indexes into the worker's list)."""

    opponent: str
    games: int
    players: int = 0  # 0: the run's tables
    bot: str = ""
    nets: tuple[int, ...] = ()
    look: bool = False
    slots: int = 0  # playouts under way at once

    @property
    def prefix(self) -> str:
        """The beginning of its shards' names (`replay.pool_prefix`)."""
        return R.pool_prefix(self.opponent, self.players, self.look)

    @property
    def key(self) -> str:
        """Its name in the log: "self", "look", `<opponent>@<table>` or "look@<table>"."""
        if self.opponent == "self":
            return "look" if self.look else "self"
        return f"{'look' if self.look else self.opponent}@{self.players}"


def plan(cfg: TrainConfig) -> tuple[list[Pool], list[str]]:
    """A worker's pools and the frozen networks they need (their files). An opponent's pool at a
    table of n plays whole deals, each once from every seat: its games are its share of `games`
    rounded to a multiple of n, n at least; self-play gets the rest."""
    def units(share: float, n: int) -> int:
        return max(n, int(round(cfg.games * share / n)) * n)

    nets = list(dict.fromkeys(o.player for o in cfg.league if not o.bot))
    pools = []
    for o in [o for o in cfg.league if o.bot] + [o for o in cfg.league if not o.bot]:
        for n in cfg.tables:
            share = o.shares.get(n, 0.0)
            if share > 0:
                pools.append(Pool(o.name, units(share, n), n, bot=o.player if o.bot else "", nets=() if o.bot else (nets.index(o.player),)))
    pools.insert(0, Pool("self", max(2, cfg.games - sum(p.games for p in pools)), slots=TICKET_SLOTS if cfg.ticket_playouts else 0))
    if cfg.lookahead:
        pools.append(Pool("self", LOOK_GAMES, look=True, slots=LOOK_SLOTS))
    return pools, nets


def make_pool(p: Pool, cfg: TrainConfig, seed: int):
    """The engine's pool of games for `p`. Every pool plays by the run's rules. The learner plays a
    sample of its policy, the teacher's target being recorded where there is one; a frozen network
    plays its first choice, or its best move with `frozen_best`; a pool against the league plays
    duplicate deals."""
    from deepttr import _engine as engine

    threads = cfg.threads or min(THREADS, os.cpu_count() or 1)
    kw = dict(games=p.games, seed=seed, threads=threads, rules=dict(cfg.rules) or None)
    if p.players:
        kw["players"] = p.players
    else:
        kw["tables"] = list(cfg.look_tables or cfg.tables) if p.look else list(cfg.tables)
    if cfg.method == "teacher":
        kw.update(teacher=True, joint_paths=cfg.ticket_playouts, ticket_playouts=cfg.ticket_playouts)
    if p.bot:
        kw["bot"] = p.bot
    elif p.nets:
        kw.update(frozen=True, frozen_best=cfg.frozen_best)
    if p.look:
        kw.update(lookahead=True, look_points=cfg.look_points, look_z=cfg.look_z, play_proven=cfg.play_proven,
                  look_trains_below=cfg.look_trains_below, look_after_claim=cfg.look_after_claim,
                  look_confirm=cfg.look_confirm, look_confirm_points=cfg.look_confirm_points)
    if p.slots:
        kw["playout_slots"] = p.slots
    return engine.SelfPlay(**kw)


def shard_size(p: Pool) -> int:
    return R.LOOK_SHARD if p.look else R.SHARD


class Sink:
    """The records of one pool's finished games -> its shards, `size` records each, one shard
    being written at a time."""

    def __init__(self, replay: Path, prefix: str, worker: int, size: int) -> None:
        self.dir, self.prefix, self.worker, self.size = replay, prefix, worker, size
        found = [R.shard_pool(p.name) for d in (replay, replay.parent / "ticket_lessons") for p in d.glob(f"{prefix}-w{worker}-*.npz")]
        self.seq = max([s["seq"] for s in found if s is not None and s["prefix"] == prefix] + [-1]) + 1
        self.buf: list[dict] = []
        self.held = 0
        self.writer: threading.Thread | None = None

    def add(self, recs: dict) -> None:
        self.buf.append(recs)
        self.held += len(recs["policy"])
        if self.held >= self.size:
            self.write()

    def write(self) -> None:
        self.close()
        path = self.dir / R.shard_name(self.prefix, self.worker, self.seq)
        self.writer = threading.Thread(target=R.write_shard, args=(self.buf, path))
        self.writer.start()
        self.seq += 1
        self.buf, self.held = [], 0

    def close(self, rest: bool = False) -> None:
        """The shard being written finished; with `rest`, the records held written too, a shard short."""
        if rest and self.held:
            self.write()
        if self.writer is not None:
            self.writer.join()


def outputs(ev, obs: dict) -> dict:
    """A network's outputs for a batch of observations, CHUNK rows at a time: `logits` [rows,
    actions] and `forecast`, the critic's [rows] (None without the head), float32 numpy arrays."""
    rows = len(obs["legal"])
    if not rows:
        return {"logits": np.zeros((0, obs["legal"].shape[1]), np.float32), "forecast": None}
    parts = [ev.outputs({k: v[i:i + CHUNK] for k, v in obs.items()}) for i in range(0, rows, CHUNK)]
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return {"logits": out["logits"].float().cpu().numpy(), "forecast": out["adv"].float().cpu().numpy() if "adv" in out else None}


def rows_of(o: dict, m: np.ndarray) -> dict:
    return o if len(m) == len(o["legal"]) else {k: v[m] for k, v in o.items()}


class Worker:
    """A worker's pools with their shards, and the networks that move in them: `learner`, the
    network being trained, and `frozen`, the league's (`Evaluator`s, or anything with their
    `outputs`)."""

    def __init__(self, run: Path, cfg: TrainConfig, index: int, pools: list[tuple[Pool, object]], learner, frozen: list, say,
                 nets: list[str] = ()) -> None:
        self.run, self.cfg, self.index, self.say = run, cfg, index, say
        self.pools, self.learner, self.frozen, self.nets = pools, learner, frozen, list(nets)
        self.price = None  # the route price the pools play at, once the run sets one
        self.sinks = [Sink(run / "replay", p.prefix, index, shard_size(p)) for p, _ in pools]

    def round(self) -> int:
        """One round of every pool -> the rows the learner evaluated. The engine says who answers
        each row of a pool (`row_nets`): 0 the learner, k + 1 the pool's k-th frozen network. The
        learner's forecast of each of its decisions goes with its move: the records keep it."""
        obs, who = [], []
        for p, pool in self.pools:
            pool.prepare()
            obs.append(pool.observations())
            who.append(np.asarray(pool.row_nets()).astype(np.int64))
        mine = [np.flatnonzero(w == 0) for w in who]
        parts = [rows_of(o, m) for o, m in zip(obs, mine)]
        batch = parts[0] if len(parts) == 1 else {k: np.concatenate([o[k] for o in parts]) for k in parts[0]}
        own = outputs(self.learner, batch)
        theirs: dict[int, list] = {}  # a pool's rows of each frozen network: [(rows, logits)]
        by_net: dict[int, list] = {}
        for i, ((p, _), w) in enumerate(zip(self.pools, who)):
            for k in np.unique(w[w > 0]):
                by_net.setdefault(p.nets[k - 1], []).append((i, np.flatnonzero(w == k)))
        for g, items in by_net.items():
            lg = outputs(self.frozen[g], {k: np.concatenate([obs[i][k][r] for i, r in items]) for k in obs[items[0][0]]})["logits"]
            at = 0
            for i, r in items:
                theirs.setdefault(i, []).append((r, lg[at:at + len(r)]))
                at += len(r)
        at = 0
        for i, ((p, pool), o, m) in enumerate(zip(self.pools, obs, mine)):
            n = len(o["legal"])
            fc = None if own["forecast"] is None else own["forecast"][at:at + len(m)]
            if len(m) == n:
                lg = own["logits"][at:at + n]
            else:
                lg = np.empty((n, o["legal"].shape[1]), np.float32)
                lg[m] = own["logits"][at:at + len(m)]
                for r, theirs_lg in theirs.get(i, []):
                    lg[r] = theirs_lg
                if fc is not None:
                    full = np.full(n, np.nan, np.float32)
                    full[m] = fc
                    fc = full
            at += len(m)
            pool.feed(lg, fc)
            recs = pool.take_records()
            if recs is not None:
                self.sinks[i].add(recs)
        return len(batch["legal"])

    def replan(self, cfg: TrainConfig, seed: int) -> int:
        """The league's new shares (`train.places`): the pools `plan` lays out for `cfg` - those whose
        games or seats are new made again, their games under way dropped, every other one going on,
        self-play too when only its games move (the rounding of the league's pools) and the look-ahead's
        pool as it is - each keeping the sink of its shards' name. -> the pools made again."""
        specs, nets = plan(cfg)
        if nets != self.nets:
            raise ValueError("replan: the league's networks are not the worker's")
        sinks = {s.prefix: s for s in self.sinks}
        pools, made = [], 0
        for k, p in enumerate(specs):
            same = next((q for q in self.pools if q[0] == p), None)
            if same is None and p.opponent == "self" and not p.look:
                same = next((q for q in self.pools if replace(q[0], games=p.games) == p), None)
            if same is None and p.look:  # its looks under way are slow to make again: it keeps its seats
                same = next((q for q in self.pools if q[0].look and q[0].key == p.key), None)
            if same is None:
                pool = make_pool(p, cfg, seed + 1000 * k)
                if self.price is not None:
                    pool.set_route_price(self.price)
                same, made = (p, pool), made + 1
            pools.append(same)
        self.pools, self.cfg = pools, cfg
        self.sinks = [sinks.get(p.prefix) or Sink(self.run / "replay", p.prefix, self.index, shard_size(p))
                      for p, _ in pools]
        return made

    def line(self, evals: int, seconds: float, waited: float) -> None:
        st = self.pools[0][1].stats()
        line = {"worker": self.index, "evals_per_s": round(evals / max(seconds, 1e-9)), "games_finished": st.get("games_finished"),
                "moves_per_game": round(float(st.get("moves_per_game", 0.0)), 1), "waited_s": round(waited)}
        counted = [pool.stats() for p, pool in self.pools if p.look] if self.cfg.lookahead else [st] if self.cfg.ticket_playouts else []
        if counted:
            sums = {k: sum(s[k] for s in counted) for k in counted[0] if all(isinstance(s.get(k), (int, float)) for s in counted)}
            if self.cfg.lookahead:
                sums["look_games"] = sums.pop("games_finished", 0)
                sums.pop("moves_per_game", None)
            line.update({k: v for k, v in sums.items() if k not in line})
        league = {p.key: pool.stats().get("games_finished") for p, pool in self.pools if p.players and not p.look}
        if league:
            line["league_games"] = league
        self.say(event="selfplay", **line)

    def loop(self, stop, net: netmod.DeepTTRNet, device: torch.device) -> None:
        """Rounds until `stop()`; every RELOAD_SECONDS the newest network and route price, and with
        `places_follow` the league's shares set last (`replan`)."""
        latest = self.run / "latest.pt"
        stamp = latest.stat().st_mtime if latest.exists() else 0.0
        league = self.run / PL.FILE
        shares_at = league.stat().st_mtime if league.exists() else 0.0
        t_reload = t_owed = t_line = time.time()
        evals, waited, held = 0, 0.0, False
        while not stop():
            if time.time() - t_owed > OWED_SECONDS:
                t_owed = time.time()
                held = (read_float(self.run / "owed") or 0.0) > MAX_OWED
            if held:
                time.sleep(1)
                waited += 1
                continue
            evals += self.round()
            if time.time() - t_reload > RELOAD_SECONDS:
                t_reload = time.time()
                try:
                    m = latest.stat().st_mtime
                    if m != stamp:
                        fresh, _ = netmod.load(latest, device)
                        net.load_state_dict({k: v for k, v in fresh.state_dict().items() if k in net.state_dict()})
                        stamp = m
                except Exception as exc:  # noqa: BLE001 - a file being replaced: the next time
                    print(f"worker {self.index}: reload failed: {exc}", flush=True)
                p = read_float(self.run / "route_price")
                if p is not None and p != self.price:
                    self.price = p
                    for _, pool in self.pools:
                        pool.set_route_price(p)
                if self.cfg.places_follow and league.exists() and league.stat().st_mtime != shares_at:
                    shares_at = league.stat().st_mtime
                    data = PL.read(self.run)
                    if data is not None:
                        made = self.replan(PL.apply(self.cfg, data), int(time.time()) * 10 + self.index)
                        self.say(event="league", worker=self.index, pools={q.key: q.games for q, _ in self.pools}, nets=self.nets,
                                 upto=data["upto"], made=made)
            if time.time() - t_line > LINE_SECONDS:
                self.line(evals, time.time() - t_line, waited)
                t_line, evals, waited = time.time(), 0, 0.0
        for s in self.sinks:
            s.close()


def cap_memory(dev: torch.device, index: int) -> float | None:
    """Worker 0 shares its GPU with the trainer (the trainer's device is the first of the run's):
    with DEEPTTR_WORKER0_GIB set, its PyTorch memory is held to that many GiB, so that the memory
    it keeps for reuse leaves the trainer room -> the fraction of the card set, or None."""
    gib = float(os.environ.get("DEEPTTR_WORKER0_GIB") or 0)
    if index != 0 or dev.type != "cuda" or gib <= 0:
        return None
    fraction = min(1.0, gib * 2**30 / torch.cuda.get_device_properties(dev).total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, dev)
    return fraction


def run(run_dir: str, cfg: TrainConfig, index: int, device: str, stop=None) -> None:
    """A worker's process, started by the trainer: self-play on `device` until `stop` (an event)
    is set or the trainer is gone."""
    run_path = Path(run_dir)
    dev = torch.device(device)
    set_threads(dev, 2)
    cap_memory(dev, index)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")  # a worker may not start processes of its own
    say = logger(run_path, f"worker{index}")
    parent = mp.parent_process()
    checked = [time.time(), True]

    def stopped() -> bool:
        if stop is not None and stop.is_set():
            return True
        if parent is not None and time.time() - checked[0] > RELOAD_SECONDS:
            checked[:] = [time.time(), parent.is_alive()]
        return not checked[1]

    latest = run_path / "latest.pt"
    while not latest.exists():
        if stopped():
            return
        time.sleep(1)
    net, _ = netmod.load(latest, dev)
    learner = Evaluator(net, dev, compile=compiles(cfg.compile, dev))
    if cfg.places_follow:  # a worker started again plays at the shares set last
        cfg = PL.apply(cfg, PL.read(run_path))
    specs, nets = plan(cfg)
    frozen = [Evaluator(netmod.load(path, dev)[0], dev) for path in nets]
    seed = int(time.time()) * 10 + index
    pools = [(p, make_pool(p, cfg, seed + 1000 * k)) for k, p in enumerate(specs)]
    price = read_float(run_path / "route_price")
    if price is not None:
        for _, pool in pools:
            pool.set_route_price(price)
    say(event="league", worker=index, pools={p.key: p.games for p in specs}, nets=nets)
    Worker(run_path, cfg, index, pools, learner, frozen, say, nets).loop(stopped, net, dev)
