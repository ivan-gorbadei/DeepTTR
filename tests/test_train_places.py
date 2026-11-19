"""The league's places by the phase's own measures: the trainer sets the shares again once enough
snapshots are measured whole, and a worker makes again only the pools the new shares change."""
import json

import pytest

from deepttr import curriculum
from deepttr.train import places as PL
from deepttr.train import worker as W
from deepttr.train.config import Opponent, TrainConfig

SIX, SEVEN = "phase 6", "phase 7"
LEAGUE = (Opponent(SIX, "six.pt", {2: 0.01, 3: 0.04, 4: 0.08}), Opponent(SEVEN, "seven.pt", {2: 0.03, 3: 0.06, 4: 0.10}),
          Opponent("card hoarder", "hoard", {2: 0.005}))


def measure(run, step, wins, games=400, skip=()):
    """One snapshot's measure lines: the league's networks by a sample at every table, and a bot's."""
    with (run / "measures.jsonl").open("a", encoding="utf-8") as fh:
        for (o, n), w in wins.items():
            if (o, n) not in skip:
                fh.write(json.dumps({"step": step, "opponent": o, "players": n, "move": "sample", "games": games,
                                     "first_places": round(w * games)}) + "\n")
        fh.write(json.dumps({"step": step, "opponent": "card hoarder", "players": 2, "move": "first", "games": 400,
                             "first_places": 390}) + "\n")


def wins_at(k):
    return {(SIX, 2): 0.80 - 0.02 * k, (SIX, 3): 0.50, (SIX, 4): 0.30, (SEVEN, 2): 0.70 - 0.04 * k, (SEVEN, 3): 0.40, (SEVEN, 4): 0.25}


def test_the_shares_follow_the_measures_every_few_snapshots_whole(tmp_path):
    cfg = TrainConfig(league=LEAGUE).check()
    said = []
    follow = PL.Follow(tmp_path, cfg, lambda **e: said.append(e))
    assert follow.tick() is None, "no measures yet"
    for k in range(PL.EVERY - 1):
        measure(tmp_path, 2000 * k, wins_at(k))
    measure(tmp_path, 2000 * (PL.EVERY - 1), wins_at(PL.EVERY - 1), skip={(SEVEN, 4)})
    assert follow.tick() is None and not (tmp_path / PL.FILE).exists(), "a snapshot not measured whole yet"
    line = json.dumps({"step": 2000 * (PL.EVERY - 1), "opponent": SEVEN, "players": 4, "move": "sample", "games": 400,
                       "first_places": 100})
    with (tmp_path / "measures.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line[:40])  # a line still being written
    assert follow.tick() is None
    with (tmp_path / "measures.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line[40:] + "\n")
    data = follow.tick()
    assert data is not None and data["upto"] == 2000 * (PL.EVERY - 1) and len(data["steps"]) == PL.EVERY
    pooled = {key: sum(round(wins_at(k)[key] * 400) for k in range(PL.EVERY)) / (400 * PL.EVERY) for key in wins_at(0)}
    pooled[(SEVEN, 4)] = (sum(round(wins_at(k)[(SEVEN, 4)] * 400) for k in range(PL.EVERY - 1)) + 100) / (400 * PL.EVERY)
    totals = {2: 0.04, 3: 0.10, 4: 0.18}
    want = curriculum.places([SIX, SEVEN], pooled, totals)
    for o in (SIX, SEVEN):
        assert data["shares"][o] == {str(n): pytest.approx(v) for n, v in want[o].items()}
    for n, total in totals.items():
        assert sum(data["shares"][o][str(n)] for o in (SIX, SEVEN)) == pytest.approx(total, abs=2e-4), "the table keeps its total"
    assert data["shares"][SEVEN]["2"] > data["shares"][SIX]["2"], "the one it beats less often comes more often"
    assert PL.read(tmp_path) == data and said[-1]["event"] == "places"
    # the next setting waits for as many new snapshots, also after a restart
    again = PL.Follow(tmp_path, cfg, lambda **e: None)
    assert again.upto == data["upto"] and again.tick() is None
    for k in range(PL.EVERY, 2 * PL.EVERY):
        measure(tmp_path, 2000 * k, wins_at(k))
    later = again.tick()
    assert later["steps"] == [2000 * k for k in range(PL.EVERY, 2 * PL.EVERY)]
    applied = PL.apply(cfg, later)
    assert [o.shares for o in applied.league[:2]] == [{int(n): v for n, v in later["shares"][o].items()} for o in (SIX, SEVEN)]
    assert applied.league[2] == cfg.league[2], "a bot keeps its share"
    assert PL.apply(cfg, None) is cfg


class Stub:
    def __init__(self):
        self.prices = []

    def set_route_price(self, p):
        self.prices.append(p)


def test_a_worker_makes_again_only_the_pools_the_new_shares_change(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "make_pool", lambda p, cfg, seed: Stub())
    cfg = TrainConfig(league=LEAGUE[:2], places_follow=True).check()
    specs, nets = W.plan(cfg)
    w = W.Worker(tmp_path, cfg, 0, [(p, Stub()) for p in specs], None, [], lambda **e: None, nets)
    before = {p.key: (p, pool) for p, pool in w.pools}
    assert set(before) == {"self"} | {f"{o}@{n}" for o in (SIX, SEVEN) for n in (2, 3, 4)}
    sinks = {s.prefix: s for s in w.sinks}
    w.price = 0.5
    # table 2 near even (its pools' rounding moves self-play's games), 3 and 4 the same
    shares = {SIX: {"2": 0.021, "3": 0.04, "4": 0.08}, SEVEN: {"2": 0.019, "3": 0.06, "4": 0.10}}
    made = w.replan(PL.apply(cfg, {"upto": 10, "shares": shares}), seed=7)
    after = {p.key: (p, pool) for p, pool in w.pools}
    assert set(after) == set(before)
    assert all(after[f"{o}@{n}"][1] is before[f"{o}@{n}"][1] for o in (SIX, SEVEN) for n in (3, 4)), "unchanged: they go on"
    assert after[f"{SIX}@2"][1] is not before[f"{SIX}@2"][1] and after[f"{SIX}@2"][0].games > before[f"{SIX}@2"][0].games
    assert after[f"{SEVEN}@2"][1] is not before[f"{SEVEN}@2"][1] and after[f"{SEVEN}@2"][0].games < before[f"{SEVEN}@2"][0].games
    assert sum(after[k][0].games for k in after if k != "self") != sum(before[k][0].games for k in before if k != "self")
    assert after["self"][1] is before["self"][1], "self-play keeps going when its games barely move"
    assert made == 2 and after[f"{SIX}@2"][1].prices == [0.5], "a new pool plays at the run's route price"
    assert all(s is sinks[s.prefix] for s in w.sinks), "every pool keeps its shards' sink"
    with pytest.raises(ValueError):
        w.replan(TrainConfig(league=(Opponent("phase 9", "nine.pt", {2: 0.05}),)).check(), seed=8)


def test_the_look_aheads_pool_goes_on_through_new_shares(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "make_pool", lambda p, cfg, seed: Stub())
    cfg = TrainConfig(league=LEAGUE[:2], places_follow=True, lookahead=True).check()
    specs, nets = W.plan(cfg)
    w = W.Worker(tmp_path, cfg, 0, [(p, Stub()) for p in specs], None, [], lambda **e: None, nets)
    looks = [pool for p, pool in w.pools if p.look]
    assert len(looks) == 1
    shares = {SIX: {"2": 0.03, "3": 0.02, "4": 0.12}, SEVEN: {"2": 0.01, "3": 0.08, "4": 0.06}}
    made = w.replan(PL.apply(cfg, {"upto": 10, "shares": shares}), seed=7)
    assert [pool for p, pool in w.pools if p.look] == looks, "its looks under way are not dropped"
    assert made > 0 and w.pools[-1][0].look, "the look-ahead's pool last, as `plan` lays it out"
