"""Playing the proven move (phase 9): the look-ahead's game goes on with the move its check proved
better. That move is not the network's own (`forced` 1): it cuts the chain of TD targets, and neither
the policy nor the critic learns from it - only from the moves after it. It is set for the
look-ahead's pool alone, and only beside the look-ahead's check."""
import os

import numpy as np
import pytest
import torch

from deepttr.train import losses as L
from deepttr.train import worker as W
from deepttr.train.config import Opponent, TrainConfig
from test_train_losses import one_game, random_outputs, tensors
from test_train_replay import synthetic

LEAGUE = (Opponent("phase 8", "x.pt", {n: 0.1 for n in (2, 3, 4, 5)}),)


def test_playing_the_proven_move_needs_the_look_aheads_check():
    with pytest.raises(ValueError):
        TrainConfig(league=LEAGUE, play_proven=True).check()
    TrainConfig(league=LEAGUE, lookahead=True, play_proven=True).check()


def test_the_look_aheads_pools_alone_play_the_proven_move(engine, monkeypatch):
    cfg = TrainConfig(league=LEAGUE, critic=True, td=True, lookahead=True, look_tables=(2,), play_proven=True).check()
    seen = []
    monkeypatch.setattr(engine, "SelfPlay", lambda **kw: seen.append(kw) or "pool")
    for p in W.plan(cfg)[0]:
        W.make_pool(p, cfg, 1)
    looks = [kw for kw in seen if kw.get("lookahead")]
    assert looks and all(kw.get("play_proven") is True for kw in looks)
    assert not any("play_proven" in kw for kw in seen if not kw.get("lookahead"))


def test_the_look_aheads_pool_asks_the_engine_for_its_settings_alone(engine, monkeypatch):
    """The look-ahead's pool: self-play at its tables with the phase's lead, standard errors, proven move
    and late looks; its check of a choice of tickets plays the engine's own number of worlds."""
    seen = []
    monkeypatch.setattr(engine, "SelfPlay", lambda **kw: seen.append(kw) or "pool")
    cfg = TrainConfig(league=LEAGUE, critic=True, td=True, frozen_best=True, lookahead=True, look_points=7.0, look_z=0.0,
                      play_proven=True, look_trains_below=25, threads=3).check()
    for p in W.plan(cfg)[0]:
        W.make_pool(p, cfg, 1)
    assert [kw for kw in seen if kw.get("lookahead")] == [
        {"games": W.LOOK_GAMES, "seed": 1, "threads": 3, "rules": None, "tables": [2, 3, 4, 5], "lookahead": True, "look_points": 7.0,
         "look_z": 0.0, "play_proven": True, "look_trains_below": 25, "look_after_claim": False, "look_confirm": 0,
         "look_confirm_points": 0.0, "playout_slots": W.LOOK_SLOTS}]
    seen.clear()
    plain = TrainConfig(lookahead=True, look_tables=(2, 3)).check()
    W.make_pool(W.plan(plain)[0][-1], plain, 5)
    assert seen == [{"games": W.LOOK_GAMES, "seed": 5, "threads": min(W.THREADS, os.cpu_count() or 1), "rules": None, "tables": [2, 3],
                     "lookahead": True, "look_points": 3.0, "look_z": 2.0, "play_proven": False, "look_trains_below": 0,
                     "look_after_claim": False, "look_confirm": 0, "look_confirm_points": 0.0, "playout_slots": W.LOOK_SLOTS}]


def test_the_engine_plays_the_proven_move_and_marks_it(engine):
    pool = engine.SelfPlay(games=6, tables=[2], seed=33, lookahead=True, look_points=0.5, play_proven=True, playout_slots=512)
    from test_selfplay import play
    recs = play(pool, 4)
    forced = recs["forced"]
    assert set(np.unique(forced).tolist()) == {0, 1}, "the network's own moves and the proven ones"
    assert (recs["lesson"][forced == 1] == 0).all(), "the proven move, a game's own record"
    assert pool.stats()["look_played"] >= int((forced == 1).sum())
    plain = engine.SelfPlay(games=6, tables=[2], seed=33, lookahead=True, look_points=0.5, playout_slots=512)
    assert (play(plain, 4)["forced"] == 0).all(), "without it the game goes on with the network's own move"


@pytest.mark.parametrize("settings", [{"look_trains_below": 25}, {"lookahead": True, "look_trains_below": 46},
                                      {"lookahead": True, "look_trains_below": -1}])
def test_looking_late_needs_the_look_ahead(settings):
    with pytest.raises(ValueError):
        TrainConfig(league=LEAGUE, **settings).check()
    TrainConfig(league=LEAGUE, lookahead=True, look_trains_below=25).check()


def test_the_look_aheads_pools_alone_look_late(engine, monkeypatch):
    cfg = TrainConfig(league=LEAGUE, critic=True, td=True, lookahead=True, look_tables=(2,), look_trains_below=25).check()
    seen = []
    monkeypatch.setattr(engine, "SelfPlay", lambda **kw: seen.append(kw) or "pool")
    for p in W.plan(cfg)[0]:
        W.make_pool(p, cfg, 1)
    assert all(kw.get("look_trains_below") == 25 for kw in seen if kw.get("lookahead"))
    assert not any("look_trains_below" in kw for kw in seen if not kw.get("lookahead"))


@pytest.mark.parametrize("settings", [{"look_after_claim": True}, {"lookahead": True, "look_after_claim": True, "look_trains_below": 25}])
def test_looking_from_the_first_claim_needs_the_look_ahead_alone(settings):
    with pytest.raises(ValueError):
        TrainConfig(league=LEAGUE, **settings).check()
    TrainConfig(league=LEAGUE, lookahead=True, look_after_claim=True).check()


def test_the_look_aheads_pools_alone_look_from_the_first_claim(engine, monkeypatch):
    cfg = TrainConfig(league=LEAGUE, critic=True, td=True, lookahead=True, play_proven=True, look_after_claim=True).check()
    seen = []
    monkeypatch.setattr(engine, "SelfPlay", lambda **kw: seen.append(kw) or "pool")
    for p in W.plan(cfg)[0]:
        W.make_pool(p, cfg, 1)
    looks = [kw for kw in seen if kw.get("lookahead")]
    assert looks and all(kw["look_after_claim"] is True and kw["look_trains_below"] == 0 for kw in looks)
    assert not any("look_after_claim" in kw for kw in seen if not kw.get("lookahead"))


def test_the_engine_looks_from_the_first_claim(engine):
    with pytest.raises(ValueError):
        engine.SelfPlay(games=4, tables=[2], lookahead=True, look_after_claim=True, look_trains_below=25, playout_slots=512)
    with pytest.raises(ValueError):
        engine.SelfPlay(games=4, tables=[2], look_after_claim=True)
    pool = engine.SelfPlay(games=6, tables=[2, 3], seed=35, lookahead=True, look_after_claim=True, playout_slots=512)
    from test_selfplay import play
    play(pool, 4)
    assert pool.stats()["look_tried"] > 0


@pytest.mark.parametrize("settings", [{"look_confirm": 72}, {"lookahead": True, "look_confirm": 1},
                                      {"lookahead": True, "look_confirm_points": 2.0},
                                      {"lookahead": True, "look_confirm": 72, "look_confirm_points": -1.0}])
def test_the_second_check_needs_the_look_ahead_and_some_worlds(settings):
    with pytest.raises(ValueError):
        TrainConfig(league=LEAGUE, **settings).check()
    TrainConfig(league=LEAGUE, lookahead=True, look_confirm=72, look_confirm_points=2.0).check()


def test_the_second_check_reaches_the_engine_and_thins_the_lessons(engine, monkeypatch):
    cfg = TrainConfig(league=LEAGUE, critic=True, td=True, lookahead=True, play_proven=True, look_confirm=72, look_confirm_points=2.0).check()
    seen = []
    with monkeypatch.context() as m:
        m.setattr(engine, "SelfPlay", lambda **kw: seen.append(kw) or "pool")
        for p in W.plan(cfg)[0]:
            W.make_pool(p, cfg, 1)
    looks = [kw for kw in seen if kw.get("lookahead")]
    assert looks and all((kw["look_confirm"], kw["look_confirm_points"]) == (72, 2.0) for kw in looks)
    assert not any("look_confirm" in kw for kw in seen if not kw.get("lookahead"))
    from test_selfplay import play
    pool = engine.SelfPlay(games=6, tables=[2], seed=33, lookahead=True, look_points=0.5, look_z=0.0, look_confirm=40,
                           look_confirm_points=2.0, play_proven=True, playout_slots=512)
    recs = play(pool, 6)
    st = pool.stats()
    assert 0 < st["look_proven"] < st["confirm_tried"] <= st["look_checked"], "some proven moves do not hold a second time"
    assert np.isfinite(st["confirm_lead"]) and recs["look_table"].shape[1:] == (5, 32), "the second check's copies are not kept"


def test_the_proof_by_points_alone_reaches_the_engine(engine, monkeypatch):
    with pytest.raises(ValueError):
        TrainConfig(league=LEAGUE, lookahead=True, look_z=-1.0).check()
    cfg = TrainConfig(league=LEAGUE, critic=True, td=True, lookahead=True, look_points=5.0, look_z=0.0).check()
    seen = []
    monkeypatch.setattr(engine, "SelfPlay", lambda **kw: seen.append(kw) or "pool")
    for p in W.plan(cfg)[0]:
        W.make_pool(p, cfg, 1)
    looks = [kw for kw in seen if kw.get("lookahead")]
    assert looks and all(kw["look_z"] == 0.0 and kw["look_points"] == 5.0 for kw in looks)
    assert sorted(kw["tables"] for kw in looks) == [[2, 3, 4, 5]], "the look-ahead at every table"


def test_a_proven_move_cuts_the_chain_of_its_seats_targets():
    recs = one_game(np.array([1.0, 0.6]), [[0, 2, 4], [1, 3, 5]], [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    plain = L.td_targets(recs, lam=0.5)
    recs["forced"] = np.zeros(len(recs["moves"]), np.uint8)
    recs["forced"][1] = 1  # seat 0's move 2: the move the check proved, played
    t = L.td_targets(recs, lam=0.5)
    assert t[0] == pytest.approx(0.2), "the move before it: the forecast at it - what the network's own play would have got"
    assert t[1] == plain[1] and t[2] == plain[2], "the proven move and the moves after it: their chain"
    assert (t[3:] == plain[3:]).all(), "the other seat's chain"
    assert t[0] != pytest.approx(plain[0])


def test_a_proven_move_is_not_trained_by_the_policy_while_a_lesson_is(monkeypatch):
    # the rows: two moves of the network's own, the proven move played between them, a lesson
    n, na = 4, 422
    logits = torch.zeros(n, na, requires_grad=True)
    policy = torch.zeros(n, na)
    policy[torch.arange(n), torch.tensor([3, 414, 10, 5])] = 1.0
    b = {"advantage": torch.tensor([0.5, 0.3, -0.2, 0.0]), "forced": torch.tensor([0, 1, 0, 0], dtype=torch.uint8),
         "policy": policy, "root_prob": torch.full((n,), 1.0 / na), "opponent": torch.zeros(n, dtype=torch.uint8),
         "n_players": torch.full((n,), 2, dtype=torch.uint8)}
    seen = {}
    ppo = L.ppo_policy

    def spy(logits, b, target, rows, *args, **kw):
        seen["rows"], seen["lessons"] = rows.tolist(), kw["lessons"].tolist()
        return ppo(logits, b, target, rows, *args, **kw)

    monkeypatch.setattr(L, "forecast_losses", lambda *a, **k: {})  # the policy's part alone
    monkeypatch.setattr(L, "ppo_policy", spy)
    loss, _, _ = L.batch_loss({"logits": logits}, b, "ppo", lessons=1)
    assert seen == {"rows": [1.0, 0.0, 1.0, 0.0], "lessons": [0.0, 0.0, 0.0, 1.0]}, "neither PPO's move nor a lesson"
    loss.backward()
    grad = logits.grad.abs().sum(1)
    assert grad[1] == 0, "the proven move: not trained"
    assert grad[0] > 0 and grad[2] > 0 and grad[3] > 0, "the network's own moves and the lesson are"


def test_the_critic_does_not_learn_a_proven_move():
    recs = synthetic(np.random.default_rng(9), games=4)
    recs["advantage"] = L.reward(recs["score"], recs["n_players"]).astype(np.float32)
    recs["opponent"] = np.zeros(len(recs["policy"]), np.uint8)
    recs["forced"] = np.zeros(len(recs["policy"]), np.uint8)
    recs["forced"][:10] = 1
    b = tensors(recs)
    out = {k: v.detach() for k, v in random_outputs(b).items()}

    def stats():
        return L.batch_loss(out, b, "ppo", critic=True)[2]
    proven = stats()
    want = L.critic_loss(out["adv"][10:], b["advantage"][10:], torch.ones(len(b["policy"]) - 10))[1]
    assert proven["critic"] == pytest.approx(want["critic"], rel=1e-6)
    b["advantage"][:10] += 7.0
    assert stats()["critic"] == pytest.approx(proven["critic"], rel=1e-6), "a proven move's result does not reach the critic"
    b["forced"][:] = 0
    assert stats()["critic"] != pytest.approx(proven["critic"], rel=1e-3)
