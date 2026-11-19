"""A self-play worker: the pools it lays out for a phase; one round of its loop with stand-ins for
the engine's pools and for the networks - whose rows each network evaluates, what goes back to the
pools, the shards and the `selfplay` line; and its loop with the engine's pools, whose shards the
trainer then trains on."""
import json
import os
import shutil

import numpy as np
import pytest
import torch

from deepttr import net as netmod
from deepttr.net import DeepTTRNet, NetConfig
from deepttr.train import places as PL
from deepttr.train import replay as R
from deepttr.train import trainer as T
from deepttr.train import worker as W
from deepttr.train.config import Opponent, TrainConfig
from test_train_replay import synthetic

HOARD, BUILDER = "card hoarder", "ticket builder"


def shares(*values):
    return dict(zip((2, 3, 4, 5), values))


def sizes(cfg):
    pools, _ = W.plan(cfg)
    return {p.key: p.games for p in pools}


def test_the_pools_of_the_first_league_phase():
    league = (Opponent(HOARD, "hoard", shares(0.0151, 0.0148, 0.0141, 0.0146)),
              Opponent(BUILDER, "heuristic", shares(0.0161, 0.0154, 0.0152, 0.0146)),
              Opponent("phase 4", "nets/four.pt", shares(0.0628, 0.1384, 0.2530, 0.4161)))
    got = sizes(TrainConfig(league=league))
    want = {"self": 10, **{f"{HOARD}@{n}": g for n, g in zip((2, 3, 4, 5), (16, 15, 16, 15))},
            **{f"{BUILDER}@{n}": g for n, g in zip((2, 3, 4, 5), (16, 15, 16, 15))},
            **{f"phase 4@{n}": g for n, g in zip((2, 3, 4, 5), (64, 141, 260, 425))}}
    assert got == want


def test_the_pools_of_the_next_two_phases():
    nets = shares(0.0358, 0.0796, 0.1415, 0.2219)
    six = (Opponent(HOARD, "hoard", shares(0.0083, 0.0080, 0.0084, 0.0080)), Opponent("phase 5", "five.pt", nets), Opponent("phase 4", "four.pt", nets))
    got = sizes(TrainConfig(league=six))
    assert got["self"] == 17 and [got[f"{HOARD}@{n}"] for n in (2, 3, 4, 5)] == [8, 9, 8, 10]
    assert [got[f"phase 5@{n}"] for n in (2, 3, 4, 5)] == [36, 81, 144, 225] == [got[f"phase 4@{n}"] for n in (2, 3, 4, 5)]
    each = shares(0.0473, 0.0707, 0.0943, 0.1180)
    seven = tuple(Opponent(f"phase {k}", f"{k}.pt", each) for k in (6, 5, 4))
    got = sizes(TrainConfig(league=seven))
    assert got["self"] == 16 and all([got[f"phase {k}@{n}"] for n in (2, 3, 4, 5)] == [48, 72, 96, 120] for k in (6, 5, 4))


def test_the_league_networks_play_their_best_move_where_the_phase_says(monkeypatch):
    from deepttr import _engine

    got = []
    monkeypatch.setattr(_engine, "SelfPlay", lambda **kw: got.append(kw) or kw)
    league = (Opponent(HOARD, "hoard", shares(0.01, 0, 0, 0)), Opponent("phase 4", "four.pt", shares(0.1, 0, 0, 0)))
    for best in (True, False):
        got.clear()
        cfg = TrainConfig(league=league, frozen_best=best)
        pools, _ = W.plan(cfg)
        by = {p.key: W.make_pool(p, cfg, 1) for p in pools}
        assert set(by) == {"self", f"{HOARD}@2", "phase 4@2"}
        assert by["phase 4@2"].get("frozen_best", False) is best and "frozen_best" not in by[f"{HOARD}@2"] and "frozen_best" not in by["self"]


def test_the_pools_of_the_championship():
    bots = shares(0.005, 0.005, 0.005, 0.005)
    nets = {"older a": (0.0082, 0.0221, 0.0284, 0.0384), "older b": (0.0092, 0.0161, 0.0249, 0.0264),
            "older c": (0.0103, 0.0172, 0.0223, 0.0350), "older d": (0.0220, 0.0195, 0.0243, 0.0429),
            "phase 5": (0.0153, 0.0150, 0.0320, 0.0310), "phase 6": (0.0212, 0.0234, 0.0305, 0.0384),
            "phase 7": (0.0220, 0.0337, 0.0343, 0.0411), "side a": (0.0115, 0.0298, 0.0426, 0.0496),
            "side b": (0.0121, 0.0254, 0.0335, 0.0411)}
    league = (Opponent(BUILDER, "heuristic", bots), Opponent(HOARD, "hoard", bots),
              *(Opponent(name, f"{name}.pt", shares(*s)) for name, s in nets.items()))
    got = sizes(TrainConfig(league=league))
    assert len(got) == 45 and got["self"] == 13
    at2 = [got[f"{name}@2"] for name in (BUILDER, HOARD, *nets)]
    assert at2 == [6, 6, 8, 10, 10, 22, 16, 22, 22, 12, 12]


def test_the_look_ahead_plays_its_own_games_beside_the_league():
    league = (Opponent(BUILDER, "heuristic", shares(0.005, 0.005, 0.005, 0.005)), Opponent(HOARD, "hoard", shares(0.005, 0.005, 0.005, 0.005)),
              Opponent("phase 9", "nine.pt", shares(0.06, 0.1, 0.13, 0.17)), Opponent("phase 8", "eight.pt", shares(0.07, 0.1, 0.14, 0.17)))
    pools, nets = W.plan(TrainConfig(league=league, lookahead=True))
    assert nets == ["nine.pt", "eight.pt"]
    assert sizes(TrainConfig(league=league)) == {p.key: p.games for p in pools if not p.look}, "the league's pools as without it"
    look = pools[-1]
    assert [p for p in pools if p.look] == [look] and (look.key, look.games, look.slots) == ("look", W.LOOK_GAMES, W.LOOK_SLOTS)
    assert (look.opponent, look.players, look.bot, look.nets, look.prefix) == ("self", 0, "", (), "kself"), "self-play at the run's tables"
    assert pools[0].key == "self" and pools[0].games == 1024 - sum(p.games for p in pools if p.players)
    assert [nets[p.nets[0]] for p in pools if p.key in ("phase 9@2", "phase 8@5")] == ["nine.pt", "eight.pt"]


def test_the_teachers_and_the_look_aheads_own_pools():
    assert [(p.key, p.games, p.slots) for p in W.plan(TrainConfig(method="teacher", ticket_playouts=True, games=512))[0]] == [("self", 512, 2048)]
    assert [(p.key, p.games, p.look) for p in W.plan(TrainConfig(lookahead=True))[0]] == [("self", 1024, False), ("look", 256, True)]


class Stub:
    """A network's stand-in: every output of a row is `tag` (the critic's ten times it)."""

    def __init__(self, tag):
        self.tag, self.rows, self.calls = tag, 0, 0

    def outputs(self, obs):
        n = len(obs["legal"])
        self.rows += n
        self.calls += 1
        return {"logits": torch.full((n, 422), self.tag), "value": torch.zeros(n, 5), "belief": torch.full((n, 5, 30), self.tag),
                "adv": torch.full((n,), 10 * self.tag)}


class FakePool:
    """A stand-in for an engine pool: fixed observations, who decides at each row, and a game's
    records every round."""

    def __init__(self, rows, seed, nets=None):
        self.rng = np.random.default_rng(seed)
        recs = synthetic(self.rng, games=1, turns=rows)
        self.obs = {k: recs[k][:rows] for k in ("routes", "cities", "tickets", "players", "global", "slots", "offer", "events", "legal")}
        self.nets = np.zeros(rows, np.uint8) if nets is None else nets
        self.fed, self.price, self.rounds = [], None, 0

    def prepare(self):
        self.rounds += 1

    def observations(self):
        return self.obs

    def row_nets(self):
        return self.nets

    def feed(self, logits, forecast=None):
        self.fed.append((logits.copy(), None if forecast is None else forecast.copy()))

    def take_records(self):
        return synthetic(self.rng, games=1, tables=(2,), turns=6, game0=self.rounds)

    def set_route_price(self, p):
        self.price = p

    def stats(self):
        return {"games_finished": self.rounds, "moves_per_game": 50.0, "look_tried": 3, "look_proven": 1}


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SHARD", 20)
    monkeypatch.setattr(R, "LOOK_SHARD", 5)
    (tmp_path / "replay").mkdir()
    specs = [W.Pool("self", 6), W.Pool("phase 5", 4, 2, nets=(0,)), W.Pool("phase 5", 3, 3, nets=(0,)), W.Pool("self", 2, look=True),
             W.Pool(HOARD, 2, 2, bot="hoard"), W.Pool("phase 6", 2, 2, nets=(1,))]
    pools = [FakePool(6, 1), FakePool(4, 2, nets=np.array([0, 1, 0, 0])), FakePool(3, 3, nets=np.array([0, 1, 1])), FakePool(2, 4),
             FakePool(2, 5), FakePool(2, 6, nets=np.array([1, 0]))]
    lines = []
    cfg = TrainConfig(lookahead=True)
    w = W.Worker(tmp_path, cfg, 0, list(zip(specs, pools)), Stub(1.0), [Stub(2.0), Stub(3.0)], lambda **e: lines.append(e))
    return w, pools, lines


def test_each_network_evaluates_its_own_rows(worker):
    w, pools, _ = worker
    assert w.round() == 6 + 3 + 1 + 2 + 2 + 1
    lg = [p.fed[-1][0][:, 0].tolist() for p in pools]
    assert lg == [[1.0] * 6, [1.0, 2.0, 1.0, 1.0], [1.0, 2.0, 2.0], [1.0, 1.0], [1.0, 1.0], [3.0, 1.0]]
    assert (pools[0].fed[-1][1] == 10.0).all(), "the learner's critic goes with its moves, for the records"
    fc = pools[1].fed[-1][1]
    assert np.isnan(fc[1]) and (fc[[0, 2, 3]] == 10.0).all(), "a frozen network's rows get none"
    assert w.frozen[0].rows == 3 and w.frozen[1].rows == 1 and w.learner.rows == 15
    assert w.learner.calls == w.frozen[0].calls == w.frozen[1].calls == 1, "one call a network a round"


def test_finished_games_go_to_shards_and_the_line_counts_them(worker):
    w, pools, lines = worker
    for _ in range(5):
        w.round()
    for s in w.sinks:
        s.close()
    names = sorted(p.name for p in (w.run / "replay").glob("*.npz"))
    for prefix in ("self", "kself", "L-card-hoarder-n2", "L-phase-5-n2", "L-phase-5-n3", "L-phase-6-n2"):
        assert R.shard_name(prefix, 0, 0) in names, prefix
    shard = R.read_shard(w.run / "replay" / R.shard_name("self", 0, 0))
    assert set(R.STORE) <= set(shard) and len(shard["policy"]) >= 20 and shard["game"].dtype == np.uint64
    assert len(R.read_shard(w.run / "replay" / R.shard_name("kself", 0, 0))["policy"]) < 20, "the look-ahead's shards are smaller"
    w.line(evals=130, seconds=10.0, waited=2.0)
    line = lines[-1]
    assert line["event"] == "selfplay" and line["evals_per_s"] == 13 and line["games_finished"] == 5 and line["waited_s"] == 2
    assert line["look_games"] == 5 and line["look_tried"] == 3 and line["look_proven"] == 1, "the look-ahead pool's counters"
    assert line["league_games"] == {"phase 5@2": 5, "phase 5@3": 5, f"{HOARD}@2": 5, "phase 6@2": 5}


class StopAfter:
    """A stop event that is set once the run directory holds `shards` shards."""

    def __init__(self, replay, shards):
        self.replay, self.shards, self.calls = replay, shards, 0

    def is_set(self):
        self.calls += 1
        return len(list(self.replay.glob("*.npz"))) >= self.shards or self.calls > 20_000


def test_the_engines_games_feed_the_trainer(engine, tmp_path, monkeypatch):
    """Every kind of pool of the last phase - self-play, a bot, a frozen network playing its best
    move, the look-ahead playing the moves it proves - played by the engine with small networks on
    the CPU; then the trainer takes their shards."""
    for module, name, value in ((R, "SHARD", 400), (R, "LOOK_SHARD", 100), (W, "RELOAD_SECONDS", 0), (W, "LINE_SECONDS", 0),
                                (W, "LOOK_GAMES", 8), (W, "LOOK_SLOTS", 4 * 2 * 24), (T, "BATCH", 64), (T, "LOG_SECONDS", 0)):
        monkeypatch.setattr(module, name, value)
    torch.manual_seed(0)
    play = tmp_path / "play"
    (play / "replay").mkdir(parents=True)
    small = NetConfig(width=16, depth=1, heads=2)
    netmod.save(play / "latest.pt", DeepTTRNet(engine.dims(), small), step=0)
    netmod.save(tmp_path / "frozen.pt", DeepTTRNet(engine.dims(), small), step=0)
    league = (Opponent(BUILDER, "heuristic", shares(0.01, 0, 0, 0)), Opponent(HOARD, "hoard", shares(0.05, 0, 0, 0)),
              Opponent("phase 8", str(tmp_path / "frozen.pt"), shares(0.1, 0.15, 0.2, 0.25)))
    cfg = TrainConfig(steps=3, games=64, league=league, frozen_best=True, lookahead=True, look_points=7.0, look_z=0.0, play_proven=True,
                      critic=True, td=True, played_baseline=True, critic_td=True, critic_brake=True, bonus=True, ratio=1.0,
                      window=50_000, devices=("cpu",), threads=2)
    W.run(str(play), cfg.check(), 0, "cpu", stop=StopAfter(play / "replay", 5))
    log = [json.loads(x) for x in (play / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    pools = log[0]["pools"]
    assert log[0]["event"] == "league" and set(pools) == {"self", f"{BUILDER}@2", f"{HOARD}@2", "phase 8@2", "phase 8@3", "phase 8@4",
                                                          "phase 8@5", "look"}
    line = [e for e in log if e["event"] == "selfplay"][-1]
    assert {"look_games", "look_tried", "look_proven", "look_played", "league_games"} <= set(line)
    shards = sorted((play / "replay").glob("*.npz"))
    kinds = {R.shard_pool(x.name)["prefix"] for x in shards}
    assert any(k.startswith("L-") for k in kinds), kinds
    recs = R.read_shard(shards[0])
    assert set(R.STORE) <= set(recs) and np.isfinite(recs["root_forecast"]).all()
    forced = np.concatenate([R.read_shard(x)["forced"] for x in shards])
    assert set(np.unique(forced).tolist()) <= {0, 1}, "a move is the network's own or the one the look-ahead proved"
    run = tmp_path / "train"
    shutil.copytree(play / "replay", run / "replay")
    cfg.init = str(play / "latest.pt")
    assert T.train(run, cfg, workers=False) == 3
    train_lines = [json.loads(x) for x in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if '"train"' in x]
    assert train_lines and {"loss_critic", "loss_base_played", "critic_weight"} <= set(train_lines[-1])


class SharesLater(StopAfter):
    """StopAfter that sets the league's shares again once the worker is under way."""

    def __init__(self, replay, shards, run, data):
        super().__init__(replay, shards)
        self.run, self.data = run, data

    def is_set(self):
        if self.calls == 30:
            (self.run / PL.FILE).write_text(json.dumps(self.data), encoding="utf-8")
        return super().is_set()


def test_a_worker_plays_at_the_shares_set_last_and_follows_them(engine, tmp_path, monkeypatch):
    for module, name, value in ((R, "SHARD", 400), (W, "RELOAD_SECONDS", 0), (W, "LINE_SECONDS", 0)):
        monkeypatch.setattr(module, name, value)
    torch.manual_seed(0)
    play = tmp_path / "play"
    (play / "replay").mkdir(parents=True)
    small = NetConfig(width=16, depth=1, heads=2)
    netmod.save(play / "latest.pt", DeepTTRNet(engine.dims(), small), step=0)
    netmod.save(tmp_path / "frozen.pt", DeepTTRNet(engine.dims(), small), step=0)
    league = (Opponent("phase 8", str(tmp_path / "frozen.pt"), shares(0.1, 0.15, 0.2, 0.25)),)
    cfg = TrainConfig(games=64, league=league, critic=True, places_follow=True, devices=("cpu",), threads=2).check()
    first = {"upto": 4000, "shares": {"phase 8": {"2": 0.3, "3": 0.15, "4": 0.2, "5": 0.25}}}
    (play / PL.FILE).write_text(json.dumps(first), encoding="utf-8")
    later = {"upto": 14000, "shares": {"phase 8": {"2": 0.05, "3": 0.15, "4": 0.2, "5": 0.25}}}
    W.run(str(play), cfg, 0, "cpu", stop=SharesLater(play / "replay", 3, play, later))
    leagues = [json.loads(x) for x in (play / "log.jsonl").read_text(encoding="utf-8").splitlines() if '"league"' in x]
    want = {p.key: p.games for p in W.plan(PL.apply(cfg, first))[0]}
    assert leagues[0]["pools"] == want, "a worker starts at the shares set last"
    moved = [e for e in leagues[1:] if e.get("upto") == 14000]
    assert moved and moved[0]["made"] >= 1 and moved[0]["pools"]["phase 8@2"] == W.plan(PL.apply(cfg, later))[0][1].games


def test_each_kind_of_pool_asks_the_engine_for_its_games(engine, monkeypatch):
    league = (Opponent(HOARD, "hoard", shares(0.01, 0, 0, 0)), Opponent("phase 8", "eight.pt", shares(0, 0.1, 0, 0)))
    cfg = TrainConfig(league=league, critic=True, td=True, frozen_best=True, rules={"route_price": 0.5}, threads=3).check()
    monkeypatch.setattr(engine, "SelfPlay", lambda **kw: kw)
    seen = {p.key: W.make_pool(p, cfg, 10 + k) for k, p in enumerate(W.plan(cfg)[0])}
    base = {"threads": 3, "rules": {"route_price": 0.5}}
    assert seen == {"self": {**base, "games": 1024 - 10 - 102, "seed": 10, "tables": [2, 3, 4, 5]},
                    f"{HOARD}@2": {**base, "games": 10, "seed": 11, "players": 2, "bot": "hoard"},
                    "phase 8@3": {**base, "games": 102, "seed": 12, "players": 3, "frozen": True, "frozen_best": True}}
    teacher = TrainConfig(method="teacher", ticket_playouts=True, tables=(2,), games=512)
    (p,) = W.plan(teacher)[0]
    assert W.make_pool(p, teacher, 1) == {"games": 512, "seed": 1, "threads": min(W.THREADS, os.cpu_count() or 1), "rules": None,
                                          "tables": [2], "teacher": True, "joint_paths": True, "ticket_playouts": True,
                                          "playout_slots": W.TICKET_SLOTS}


def test_cap_memory_only_worker0_on_a_gpu_with_the_limit_set(monkeypatch):
    monkeypatch.delenv("DEEPTTR_WORKER0_GIB", raising=False)
    assert W.cap_memory(torch.device("cpu"), 0) is None
    monkeypatch.setenv("DEEPTTR_WORKER0_GIB", "60")
    assert W.cap_memory(torch.device("cpu"), 0) is None  # no GPU: nothing to hold
    assert W.cap_memory(torch.device("cuda:1"), 1) is None  # another worker: its own card
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        assert W.cap_memory(torch.device("cuda:0"), 0) == pytest.approx(min(1.0, 60 * 2**30 / total))
        torch.cuda.set_per_process_memory_fraction(1.0, torch.device("cuda:0"))
