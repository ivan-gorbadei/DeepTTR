"""The losses of training: the reward of a game and its TD targets, the weights of imitation, PPO's
pieces, the critic, and how a batch's loss is put together."""
import numpy as np
import pytest
import torch

from deepttr.train import losses as L
from test_train_replay import synthetic


def views(final):
    """Every seat's view of a table's final scores (hundreds of points), seat 0 the viewer's."""
    n = len(final)
    score = np.zeros((n, 5))
    for s in range(n):
        score[s, :n] = np.roll(final, -s)
    return score, np.full(n, n)


@pytest.mark.parametrize("final", [[1.2, 0.8], [0.5, 1.4, 0.9], [1.0, 1.0, 0.3, 0.7], [0.2, 0.9, 1.6, 1.1, 0.4]])
def test_the_reward_is_zero_sum_at_every_table(final):
    score, n = views(np.array(final))
    r = L.reward(score, n)
    assert abs(r.sum()) < 1e-12
    if len(final) == 2:
        assert r[0] == pytest.approx(final[0] - final[1]), "at a table of two: the margin"
    best = int(np.argmax(final))
    assert r[best] == r.max()


def test_the_bonus_is_the_seats_own_and_stops_at_its_goal():
    score, n = views(np.array([1.2, 0.8]))
    plain = L.reward(score, n)
    bonus = L.reward(score, n, bonus=True)
    assert bonus[0] - plain[0] == pytest.approx(L.SCORE_WEIGHT * (1.2 - 1.6))
    assert bonus[1] - plain[1] == pytest.approx(L.SCORE_WEIGHT * (0.8 - 1.6)), "each seat's own points short of the goal"
    assert bonus.sum() == pytest.approx(L.SCORE_WEIGHT * (1.2 + 0.8 - 2 * 1.6)), "not centred on the table"
    above, _ = views(np.array([1.9, 1.6]))
    assert (L.reward(above, n, bonus=True) == L.reward(above, n)).all(), "none at the goal or above it"
    recs = one_game(np.array([1.0, 0.6]), [[0, 2], [1, 3]], [[0.1, 0.2], [-0.1, -0.2]])
    t = L.td_targets(recs, bonus=True, lam=1.0)
    won = recs["score"][:, 0] == 1.0
    assert t[won] == pytest.approx(0.4 + L.SCORE_WEIGHT * (1.0 - 1.6)) and t[~won] == pytest.approx(-0.4 + L.SCORE_WEIGHT * (0.6 - 1.6))


def one_game(final, moves_of, forecast):
    """Records of one game: seat s moved at `moves_of[s]`, with forecasts `forecast[s]`."""
    rows = [(s, m, f) for s in range(len(final)) for m, f in zip(moves_of[s], forecast[s])]
    score = np.zeros((len(rows), 5))
    for i, (s, _, _) in enumerate(rows):
        score[i, :len(final)] = np.roll(final, -s)
    return {"score": score, "n_players": np.full(len(rows), len(final)), "root_forecast": np.array([f for _, _, f in rows]),
            "lesson": np.zeros(len(rows), np.uint8),
            "game": np.zeros(len(rows), np.uint64), "moves": np.array([m for _, m, _ in rows])}


def test_td_targets_chain_a_seats_forecasts_back_from_its_last_move():
    recs = one_game(np.array([1.0, 0.6]), [[0, 2, 4], [1, 3, 5]], [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    t = L.td_targets(recs, lam=0.5)
    assert t[2] == pytest.approx(0.4) and t[5] == pytest.approx(-0.4), "the last move: the game's reward"
    assert t[1] == pytest.approx(0.5 * 0.3 + 0.5 * 0.4)
    assert t[0] == pytest.approx(0.5 * 0.2 + 0.5 * (0.5 * 0.3 + 0.5 * 0.4))
    plain = L.reward(recs["score"], recs["n_players"]).astype(np.float32)
    assert t.dtype == np.float32 and (L.td_targets(recs, lam=1.0) == plain).all()


def test_td_targets_give_the_reward_where_there_is_no_chain():
    recs = one_game(np.array([1.0, 0.6]), [[0, 2, 4], [1, 3, 5]], [[0.1, 0.2, 0.3], [-0.1, np.nan, -0.3]])
    recs["lesson"][1] = 1
    t = L.td_targets(recs, lam=0.5)
    assert t[1] == pytest.approx(0.4), "a lesson"
    assert t[0] == pytest.approx(0.5 * 0.3 + 0.5 * 0.4), "the chain passes the lesson by"
    assert t[4] == pytest.approx(-0.4), "no forecast"
    even = one_game(np.array([0.8, 0.8]), [[0, 2], [1, 3]], [[0.1, 0.2], [0.3, 0.4]])
    assert (L.td_targets(even, lam=0.5) == 0).all(), "seats a turn of the table cannot tell apart"


def test_imitation_weights_a_move_by_its_score_within_its_table_size():
    score = torch.tensor([1.0, 2.0, 3.0, 5.0, 0.0])
    n = torch.tensor([2, 2, 2, 3, 4])
    w = L.score_by_table(score, n)
    assert w.tolist() == pytest.approx([0.0, 0.0, 1.0, 0.0, 0.0], abs=1e-5)


def test_the_advantage_is_centred_by_opponent_and_table():
    adv = torch.tensor([1.0, 3.0, 10.0, 20.0, 5.0, 7.0])
    opp = torch.tensor([0, 0, 1, 1, 1, 0])
    n = torch.tensor([2, 2, 2, 2, 3, 2])
    rows = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    out = L.advantage_by_opponent(adv, opp, n, rows)
    assert out.tolist() == [-1.0, 1.0, -5.0, 5.0, 0.0, 0.0]


def ppo_batch(logits, act, adv):
    b = len(act)
    p = torch.softmax(logits, -1)[torch.arange(b), act]
    return {"policy": torch.nn.functional.one_hot(act, logits.shape[1]).float(), "root_prob": p.detach(),
            "opponent": torch.zeros(b, dtype=torch.long), "n_players": torch.full((b,), 2), "advantage": adv}


def test_ppo_pushes_each_move_by_its_advantage():
    torch.manual_seed(0)
    logits = torch.randn(4, 6, requires_grad=True)
    act = torch.tensor([1, 2, 3, 4])
    b = ppo_batch(logits, act, torch.tensor([1.0, -1.0, 1.0, -1.0]))
    loss, st = L.ppo_policy(logits, b, b["advantage"], torch.ones(4))
    assert st["ppo_clip"] == 0 and st["ppo_ratio"] == pytest.approx(1.0) and st["ppo_kl"] == pytest.approx(0.0, abs=1e-6)
    assert st["adv_rms"] == pytest.approx(1.0)
    loss.backward()
    g = logits.grad[torch.arange(4), act]
    assert (g[[0, 2]] < 0).all() and (g[[1, 3]] > 0).all(), "a step against the gradient raises a good move, lowers a bad one"


def test_ppo_terms_kl_hold_and_lessons():
    torch.manual_seed(1)
    logits = torch.randn(6, 8)
    act = torch.tensor([0, 1, 2, 3, 4, 5])
    b = ppo_batch(logits, act, torch.tensor([1.0, -1.0, 2.0, -2.0, 0.0, 0.0]))
    b["root_prob"] = b["root_prob"] * 0.5  # the policy moved since the moves were played
    rows = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])  # the last two rows are lessons
    base, st = L.ppo_policy(logits, b, b["advantage"], rows)
    assert st["ppo_clip"] == 1.0, "ratio 2: outside the clip"
    with_kl, st2 = L.ppo_policy(logits, b, b["advantage"], rows, kl_beta=2.0)
    assert st2["ppo_kl"] > 0 and float(with_kl - base) == pytest.approx(2.0 * st2["ppo_kl"] * 4 / 6, rel=1e-5)
    held, st3 = L.ppo_policy(logits, b, b["advantage"], rows, hold=0.1)
    assert float(held - base) == pytest.approx(0.1 * st3["entropy"] * 4 / 6, rel=1e-5)
    lessons = torch.zeros(6, 8, requires_grad=True)
    L.ppo_policy(lessons, b, b["advantage"], rows)[0].backward()
    assert lessons.grad[4, 4] < 0 and lessons.grad[5, 5] < 0, "a lesson's target is raised by cross-entropy"


def test_the_critic_explains_what_it_forecasts():
    r = torch.tensor([0.5, -0.2, 0.1, 0.9, -0.7])
    rows = torch.ones(5)
    loss, st = L.critic_loss(r.clone(), r, rows)
    assert float(loss) == 0 and st["critic_explained"] == pytest.approx(1.0)
    _, st = L.critic_loss(torch.full((5,), float(r.mean())), r, rows)
    assert st["critic_explained"] == pytest.approx(0.0, abs=1e-6)
    far = torch.tensor([3.0, 0, 0, 0, 0])
    assert float(L.critic_loss(far, torch.zeros(5), rows)[0]) == pytest.approx(0.5 * (3.0 - 0.25) / 5), "Huber: linear far off"


def random_outputs(b, seed=0):
    g = torch.Generator().manual_seed(seed)
    B = len(b["policy"])
    r = lambda *s: torch.randn(*s, generator=g, requires_grad=True)  # noqa: E731
    legal = b["legal"] > 0
    logits = torch.where(legal, r(B, 422), torch.full((B, 422), -1e9))
    return {"logits": logits, "belief": r(B, 5, 30), "owner": r(B, 100, 6), "ticket": r(B, 30, 3), "hand": torch.nn.functional.softplus(r(B, 5, 9)),
            "path": r(B, 5, 30, 2), "trail": r(B, 5, 2), "adv": r(B)}


def tensors(recs):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).float() if v.dtype == np.float16 else torch.from_numpy(np.ascontiguousarray(v))
            for k, v in recs.items()}


def test_absent_seats_and_left_out_rows_change_nothing():
    recs = synthetic(np.random.default_rng(7), games=4, tables=(2, 3))
    b = tensors(recs)
    out = {k: v.detach() for k, v in random_outputs(b).items()}
    base = L.forecast_losses(out, b)
    absent = {k: v.detach().clone() for k, v in out.items()}
    two = b["n_players"] == 2
    for k in ("belief", "hand", "path", "trail"):
        absent[k][two, 2:] += 5.0
    moved = L.forecast_losses(absent, b)
    for k in base:
        assert float(moved[k]) == pytest.approx(float(base[k]), rel=1e-6), k
    end = torch.ones(len(b["policy"]))
    end[:10] = 0.0
    kept = L.forecast_losses(out, b, end)
    other = {k: v.detach().clone() for k, v in out.items()}
    for k in ("owner", "ticket", "trail", "belief"):
        other[k][:10] += 3.0
    left = L.forecast_losses(other, b, end)
    for k in ("owner", "ticket", "trail"):
        assert float(left[k]) == pytest.approx(float(kept[k]), rel=1e-6), k
    assert float(left["belief"]) != pytest.approx(float(kept["belief"])), "the belief learns from every row"


@pytest.mark.parametrize("method", ["teacher", "imitate", "ppo"])
def test_a_batch_loss_is_its_weighted_terms(method):
    recs = synthetic(np.random.default_rng(8), games=4, lesson_share=0.1)
    recs["advantage"] = L.reward(recs["score"], recs["n_players"]).astype(np.float32)
    recs["adv_td"] = L.td_targets(recs)
    recs["opponent"] = np.zeros(len(recs["policy"]), np.uint8)
    b = tensors(recs)
    out = random_outputs(b)
    total, parts, stats = L.batch_loss(out, b, method, lessons=8, trail_weight=0.1, critic=method == "ppo", hold=0.01, kl_beta=1.0)
    weights = {**L.WEIGHTS, "trail": 0.1}
    want = sum(weights[k] * float(v.detach()) for k, v in parts.items())
    if method == "ppo":
        want += L.CRITIC_WEIGHT * stats["critic"]
        assert stats["td_rows"] == 1.0 and {"ppo_kl", "entropy", "critic_explained"} <= set(stats)
    assert set(parts) == {"policy", "belief", "owner", "ticket", "hand", "path", "trail"}
    assert float(total.detach()) == pytest.approx(want, rel=1e-5)
    total.backward()
    assert out["adv"].grad is not None if method == "ppo" else out["adv"].grad is None


def test_ppo_target_is_the_td_return_where_there_is_one_else_the_reward():
    recs = synthetic(np.random.default_rng(9), games=2, tables=(2,))
    n = len(recs["policy"])
    b = tensors({**recs, "advantage": np.zeros(n, np.float32), "adv_td": np.full(n, np.nan, np.float32), "opponent": np.zeros(n, np.uint8)})
    out = random_outputs(b)
    rows = torch.ones(n)
    reward = torch.where(torch.arange(n) % 2 == 0, -0.3, 0.2)
    td = torch.linspace(-1, 1, n)
    some = torch.where(torch.arange(n) % 3 == 0, float("nan"), td)  # the rows of a move without a TD target
    want, _ = L.ppo_policy(out["logits"], b, torch.where(torch.isnan(some), reward, td), rows, kl_beta=L.KL_BETA)
    got, _, stats = L.batch_loss(out, {**b, "advantage": reward, "adv_td": some}, "ppo", trail_weight=0.0)
    parts = L.forecast_losses(out, b)
    extra = sum(L.WEIGHTS[k] * float(v.detach()) for k, v in parts.items() if k in L.WEIGHTS)
    assert float(got.detach()) == pytest.approx(float(want.detach()) + extra, rel=1e-5)
    assert stats["td_rows"] == pytest.approx(float((~torch.isnan(some)).float().mean()))


def test_the_adaptive_weights():
    assert L.adapt_kl_beta(1.0, 0.04) == 1.5 and L.adapt_kl_beta(1.0, 0.01) == pytest.approx(1 / 1.5) and L.adapt_kl_beta(1.0, 0.02) == 1.0
    assert L.adapt_kl_beta(1e3, 1.0) == 1e3 and L.adapt_kl_beta(1e-3, 0.0) == 1e-3
    assert L.adapt_entropy_hold(0.0, 1.05, 1.0) == 1e-3, "on, from its least"
    assert L.adapt_entropy_hold(0.01, 1.05, 1.0) == pytest.approx(0.012)
    assert L.adapt_entropy_hold(0.012, 0.95, 1.0) == pytest.approx(0.01)
    assert L.adapt_entropy_hold(0.0011, 0.95, 1.0) == 0.0, "off under its least"
    assert L.adapt_entropy_hold(0.01, 1.01, 1.0) == 0.01 and L.adapt_entropy_hold(0.9, 2.0, 1.0) == 1.0


def test_the_learning_rate_warms_up_after_a_fresh_optimizer():
    assert L.warm_lr(5e-5, 0, 0) == pytest.approx(1e-7)
    assert L.warm_lr(5e-5, 499, 0) == 5e-5 == L.warm_lr(5e-5, 10_000, 0)
    assert L.warm_lr(5e-5, 1000, 1000) == pytest.approx(1e-7), "from the step it started fresh at"


def test_the_played_baseline_is_the_forecast_of_the_moves_own_moment():
    rf = torch.tensor([0.5, float("nan"), -0.2, 0.1])
    now = torch.tensor([1.0, 0.7, 1.0, 1.0], requires_grad=True)
    base, share = L.played_baseline({"root_forecast": rf}, now)
    assert torch.allclose(base, torch.tensor([0.5, 0.7, -0.2, 0.1])) and share == 0.75, "the forecast now only where none was kept"
    assert not base.requires_grad, "the baseline teaches the critic nothing"


def test_ppo_with_the_played_baseline_takes_the_moves_own_forecast_off():
    recs = synthetic(np.random.default_rng(4), games=2, tables=(2,))
    n = len(recs["policy"])
    rf = torch.linspace(-0.5, 0.5, n)
    b = tensors({**recs, "advantage": np.zeros(n, np.float32), "adv_td": np.full(n, np.nan, np.float32), "opponent": np.zeros(n, np.uint8),
                 "root_forecast": np.zeros(n, np.float32), "critic_td": np.full(n, np.nan, np.float32)})
    b["root_forecast"] = rf
    out = random_outputs(b)
    target = torch.linspace(1, -1, n)
    want, _ = L.ppo_policy(out["logits"], b, target, torch.ones(n), kl_beta=L.KL_BETA, baseline=rf)
    got, _, stats = L.batch_loss(out, {**b, "adv_td": target}, "ppo", trail_weight=0.0, critic=True, played=True)
    crit, _ = L.critic_loss(out["adv"], b["advantage"], torch.ones(n))
    parts = L.forecast_losses(out, b)
    extra = sum(L.WEIGHTS[k] * float(v.detach()) for k, v in parts.items() if k in L.WEIGHTS) + L.CRITIC_WEIGHT * float(crit.detach())
    assert float(got.detach()) == pytest.approx(float(want.detach()) + extra, rel=1e-5) and stats["base_played"] == 1.0


def test_the_critic_learns_its_lambda_return_where_there_is_one_and_its_loss_follows_the_brake():
    recs = synthetic(np.random.default_rng(5), games=2, tables=(2,))
    n = len(recs["policy"])
    goal = torch.linspace(-1, 1, n)
    b = tensors({**recs, "advantage": np.zeros(n, np.float32), "adv_td": np.full(n, np.nan, np.float32), "opponent": np.zeros(n, np.uint8),
                 "root_forecast": np.full(n, np.nan, np.float32), "critic_td": np.full(n, np.nan, np.float32)})
    out = random_outputs(b)
    full, _, s1 = L.batch_loss(out, {**b, "critic_td": goal}, "ppo", trail_weight=0.0, critic=True)
    half, _, _ = L.batch_loss(out, {**b, "critic_td": goal}, "ppo", trail_weight=0.0, critic=True, critic_weight=0.5)
    plain, _, s2 = L.batch_loss(out, b, "ppo", trail_weight=0.0, critic=True)
    crit_goal, _ = L.critic_loss(out["adv"], goal, torch.ones(n))
    crit_plain, _ = L.critic_loss(out["adv"], b["advantage"], torch.ones(n))
    assert float((full - plain).detach()) == pytest.approx(L.CRITIC_WEIGHT * float((crit_goal - crit_plain).detach()), rel=1e-4), "critic_td where finite"
    assert float((full - half).detach()) == pytest.approx(0.5 * L.CRITIC_WEIGHT * float(crit_goal.detach()), rel=1e-4)


def test_the_critics_lambda_return_leans_on_the_near_future():
    recs = one_game(np.array([1.0, 0.6]), [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]], [[0.0] * 5, [0.0] * 5])
    far = L.td_targets(recs, lam=L.TD_LAMBDA)[0]
    near = L.td_targets(recs, lam=L.CRITIC_LAMBDA)[0]
    assert 0 < near < far < 0.4, "a forecast of 0 along the way: the result reaches the first move fainter with lambda 0.95"


def test_explained_within_groups_leaves_the_gaps_between_groups_out():
    group = torch.tensor([0, 0, 0, 1, 1, 1])
    target = torch.tensor([1.0, 2.0, 3.0, 11.0, 12.0, 13.0])
    assert L.explained_within(target + 5 * group, target, group) == pytest.approx(1.0), "a shift a group explains nothing away"
    means = torch.tensor([2.0, 2.0, 2.0, 12.0, 12.0, 12.0])
    assert L.explained_within(means, target, group) == pytest.approx(0.0), "the groups' means alone explain nothing within them"
    assert L.explained_within(target, target, torch.tensor([0, 1, 2, 3, 4, 5])) is None


def test_the_critics_brake():
    g = L.CRITIC_GAP
    assert L.adapt_critic_weight(1.0, 2 * g) == pytest.approx(2 / 3) and L.adapt_critic_weight(0.5, 0.0) == 0.75
    assert L.adapt_critic_weight(0.5, g) == 0.5, "within the band: as it is"
    assert L.adapt_critic_weight(1.0, -1.0) == 1.0 and L.adapt_critic_weight(L.CRITIC_WEIGHT_MIN, 1.0) == L.CRITIC_WEIGHT_MIN
