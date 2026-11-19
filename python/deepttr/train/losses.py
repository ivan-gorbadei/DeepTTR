"""The losses of training, the reward of a game, and the pieces of PPO.

A batch is a dict of tensors in the keys of the window (`replay.STORE`): the observation; `policy`,
the target (the teacher's policy, or the move played as a one-hot); what the seat to act could not
see then - `opp_tickets` (every seat's tickets) and `hands` (every seat's cards by type) - and
`path_cost`, the trains each seat still needed to join each ticket's cities (`FAR`: it no longer
could); and how the game ended, seen from that seat, seat 0: `score` (every seat's final score /
100), `route_owner` (-1: nobody), `ticket_outcome` (0 not held, 1 completed, -1 failed), `trail`
(every seat's longest trail / 30) and `trail_best` (whether it held the longest).

`batch_loss` is the loss of a batch. The policy learns the teacher's targets by cross-entropy, or
the moves of its own games by cross-entropy weighted by `score_by_table`, or by PPO (`ppo_policy`)
on each move's reward (`reward`, `td_targets`). Rewards, advantages and forecasts
are in hundreds of points, as the records keep scores.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SEATS = 5
FAR = 255  # path_cost: the seat can no longer join the ticket's cities
# the weights of the loss terms; the longest trail's is the phase's (`TrainConfig.trail_weight`)
WEIGHTS = {"policy": 1.0, "belief": 0.25, "owner": 0.1, "ticket": 0.1, "hand": 1.0, "path": 1.0}
CRITIC_WEIGHT = 1.0

# the reward's bonus (`reward`): the own points up to SCORE_GOAL, SCORE_WEIGHT a point short of it
SCORE_GOAL, SCORE_WEIGHT = 160.0, 1.5
TD_LAMBDA = 0.995
# the critic's own target with `TrainConfig.critic_td`: the lambda-return of generalised advantage
# estimation's usual lambda (Schulman et al. 2016), so that each position learns mostly its own
# near future and the positions of one game no longer share one answer - the game's result, most of
# it the luck of the cards still to come, which a critic trained on every position of the game
# learns by heart
CRITIC_LAMBDA = 0.95
# the critic's brake (`adapt_critic_weight`): the gap between what it explains of the results of
# games it trained on and of games it never saw, each within one opponent at one table size, that
# it may keep; its loss's weight falls by a third above 1.5 times the gap, rises by half below it
# over 1.5, from CRITIC_WEIGHT_MIN to 1
CRITIC_GAP, CRITIC_WEIGHT_MIN = 0.1, 0.01

# PPO: the clip of the probability ratio, the target of the KL penalty and its first weight
CLIP = 0.2
KL_TARGET, KL_BETA = 0.02, 1.0
CRITIC_DELTA = 0.5  # the critic's Huber loss: quadratic up to 50 points of error, linear beyond


def masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (x * m).sum() / m.sum().clamp(min=1)


def seats_present(n_players: torch.Tensor) -> torch.Tensor:
    """[B, seats] 1 for the seats of each record's table."""
    return (torch.arange(SEATS, device=n_players.device)[None, :] < n_players.long()[:, None]).float()


def forecast_losses(out: dict, b: dict, end_rows: torch.Tensor | None = None, trail: bool = True) -> dict:
    """The auxiliary forecasts' losses, each a mean over the batch: `belief` (which tickets each other
    seat holds), `owner` (who holds each route at the end), `ticket` (how each ticket ends), `hand`
    (every other seat's cards), `path` (the trains each seat still needs for each ticket, and whether
    it still can) and `trail` (the longest trail at the end). `end_rows` (1 or 0 a row; None: all of
    them) are the rows whose game's end teaches `owner`, `ticket` and `trail`."""
    present = seats_present(b["n_players"])
    others = present.clone()
    others[:, 0] = 0.0
    nb = present.shape[0]
    end = torch.ones_like(present[:, 0]) if end_rows is None else end_rows.float()
    bel = F.binary_cross_entropy_with_logits(out["belief"], b["opp_tickets"].float(), reduction="none").mean(-1)
    parts = {"belief": ((bel * others).sum(-1) / others.sum(-1).clamp(min=1)).mean()}
    own = F.cross_entropy(out["owner"].reshape(-1, SEATS + 1), (b["route_owner"].long() + 1).reshape(-1), reduction="none")
    parts["owner"] = masked_mean(own.reshape(nb, -1).mean(-1), end)
    tk = b["ticket_outcome"].long()
    tk = torch.where(tk < 0, torch.full_like(tk, 2), tk)
    tic = F.cross_entropy(out["ticket"].reshape(-1, 3), tk.reshape(-1), reduction="none")
    parts["ticket"] = masked_mean(tic.reshape(nb, -1).mean(-1), end)
    hand = ((out["hand"] - b["hands"].float() / 6.0) ** 2).mean(-1)
    parts["hand"] = ((hand * others).sum(-1) / others.sum(-1).clamp(min=1)).mean()
    cost = b["path_cost"].long()
    can = (cost != FAR).float()
    seat = present.unsqueeze(-1).expand_as(can)
    reach = F.binary_cross_entropy_with_logits(out["path"][..., 1], can, reduction="none")
    dist = (out["path"][..., 0] - cost.clamp(max=90).float() / 45.0) ** 2 * can
    parts["path"] = ((reach + dist) * seat).sum() / seat.sum().clamp(min=1)
    if trail:
        m = present * end[:, None]
        best = F.binary_cross_entropy_with_logits(out["trail"][..., 0], b["trail_best"].float(), reduction="none")
        length = (out["trail"][..., 1] - b["trail"].float()) ** 2
        parts["trail"] = ((best + length) * m).sum() / m.sum().clamp(min=1)
    return parts


def score_by_table(score: torch.Tensor, n_players: torch.Tensor) -> torch.Tensor:
    """The weight of each move when the policy imitates its own games: how far its player's final
    score was above the mean of the batch's records at a table of the same size, in their standard
    deviations; 0 below the mean and for a table size alone in the batch. [B]"""
    sc = score.float()
    n = n_players.long()
    w = torch.zeros_like(sc)
    for t in n.unique():
        g = n == t
        if int(g.sum()) >= 2:
            w[g] = ((sc[g] - sc[g].mean()) / (sc[g].std() + 1e-6)).clamp(min=0)
    return w


def reward(score, n_players, bonus: bool = False) -> np.ndarray:
    """Each record's reward, float64 [N]: its seat's margin over the best other seat less the mean of
    every seat's such margin at the table - a zero-sum game - and, with `bonus`, SCORE_WEIGHT a point
    the seat's own score fell short of SCORE_GOAL (none above it). The bonus is the seat's own:
    centred on the table it would reward only the differences again."""
    score = np.asarray(score, dtype=np.float64)
    n = np.asarray(n_players).astype(np.int64)
    present = np.arange(score.shape[1])[None, :] < n[:, None]
    masked = np.where(present, score, -1e9)
    top = -np.sort(-masked, axis=1)
    best_other = np.where(masked == top[:, :1], top[:, 1:2], top[:, :1])
    margin = np.where(present, score - best_other, 0.0)
    r = margin[:, 0] - margin.sum(1) / n
    if bonus:
        goal = SCORE_GOAL / 100.0
        r = r + SCORE_WEIGHT * (np.minimum(score[:, 0], goal) - goal)
    return r


def td_targets(recs: dict, bonus: bool = False, lam: float = TD_LAMBDA) -> np.ndarray:
    """PPO's target of each move of whole games, float32 [N]: the TD(lambda) return of its game's
    reward over the critic's forecasts of the same seat's later positions (`root_forecast`, the
    forecast the network gave when it moved). The seat's last move gets the reward; each move
    before it (1 - lam) x the forecast at the seat's next move + lam x that move's target, so a move
    after which the forecast rose gets more than the moves before it. A seat of a game is told by
    its records' final scores, seen from it; where there is no chain - a lesson, a move without a
    forecast, seats that a turn of the table cannot tell apart (equal scores all round) - the
    target is the reward itself. A move the look-ahead's check proved and the game went on with
    (`forced`, the engine's `play_proven`) cuts the chain, as Watkins's Q(lambda) cuts its trace at
    an exploratory move: the move before it gets the forecast at it - what the network's own play
    would have got from there - so no move of the network's own carries what the proven move did."""
    score = np.asarray(recs["score"], dtype=np.float64)
    n = np.asarray(recs["n_players"]).astype(np.int64)
    r = reward(score, n, bonus)
    target = r.astype(np.float32)
    if lam >= 1.0 or not len(n):
        return target
    forecast = np.asarray(recs["root_forecast"], dtype=np.float64)
    chained = np.isfinite(forecast) & (np.asarray(recs["lesson"]) == 0)
    game = np.asarray(recs["game"])
    seats: dict[tuple, list[int]] = {}
    for i in np.flatnonzero(chained).tolist():
        seats.setdefault((int(game[i]), tuple(score[i, :n[i]].tolist())), []).append(i)
    moves = np.asarray(recs["moves"]).astype(np.int64)
    forced = np.asarray(recs["forced"]) if "forced" in recs else np.zeros(len(n), np.uint8)
    for (_, s), rows in seats.items():
        if any(s[k:] + s[:k] == s for k in range(1, len(s))):
            continue
        rows.sort(key=lambda i: moves[i])
        g = r[rows[-1]]
        for j in range(len(rows) - 2, -1, -1):
            at = rows[j + 1]
            g = forecast[at] if forced[at] else (1.0 - lam) * forecast[at] + lam * g
            target[rows[j]] = g
    return target


def advantage_by_opponent(adv: torch.Tensor, opponent: torch.Tensor, n_players: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Each move's advantage over the usual of its kind of game: `adv` less the mean over the
    batch's moves (`rows` 1) against the same opponent at a table of the same size; 0 for a move
    alone in its group and for the other rows. [B]"""
    adv = adv.float() * rows
    group = opponent.long() * 8 + n_players.long()
    out = torch.zeros_like(adv)
    game = rows > 0
    for g in group[game].unique():
        k = game & (group == g)
        if int(k.sum()) >= 2:
            out[k] = adv[k] - adv[k].mean()
    return out


def ppo_policy(logits: torch.Tensor, b: dict, target: torch.Tensor, rows: torch.Tensor, hold: float = 0.0,
               kl_beta: float = 0.0, baseline: torch.Tensor | None = None,
               lessons: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """The policy's loss by PPO over a batch -> (the loss, its numbers). The rows `rows` (1) are
    moves of games: the clipped objective on the probability of the move played now over its
    probability then (`root_prob`), the advantage `target` (less `baseline`, the critic's forecast)
    centred by opponent and table size (`advantage_by_opponent`) and divided by its root mean
    square; `kl_beta` times the KL divergence of the policy then from the policy now, by Schulman's
    k3 estimate on the moves played; and `hold` times the policy's entropy, a push against a wider
    policy. The rows `lessons` (1) are learned by cross-entropy to their target; without it, every
    row but `rows`. A row in neither - a proven move the game went on with - is not trained."""
    logp = F.log_softmax(logits.float(), dim=-1)
    m = rows.float()
    n = m.sum().clamp(min=1.0)
    lp = logp.gather(1, b["policy"].float().argmax(-1)[:, None]).squeeze(1)
    rp = b["root_prob"].float().clamp(min=1e-6)
    ratio = torch.exp(lp - torch.log(rp))
    adv = target.float() if baseline is None else target.float() - baseline.float()
    adv = advantage_by_opponent(adv, b["opponent"], b["n_players"], m)
    rms = torch.sqrt((adv ** 2).sum() / n)
    a = adv / rms.clamp(min=1e-6)
    surr = torch.minimum(ratio * a, ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * a)
    p = logp.exp()
    ent = -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1)
    ce = -(b["policy"].float() * logp).sum(-1)
    taught = (1 - m) if lessons is None else lessons.float()
    log_r = (lp - torch.log(rp)).clamp(-5.0, 5.0)
    k3 = torch.exp(log_r) - 1.0 - log_r
    loss = (-(surr * m).sum() + hold * (ent * m).sum() + (ce * taught).sum() + kl_beta * (k3 * m).sum()) / float(m.numel())
    with torch.no_grad():
        stats = {"ppo_clip": float((((ratio - 1).abs() > CLIP).float() * m).sum() / n), "entropy": float((ent * m).sum() / n),
                 "ppo_ratio": float((ratio * m).sum() / n), "ppo_kl": float((k3 * m).sum() / n), "adv_rms": float(rms.detach())}
    return loss, stats


def critic_loss(pred: torch.Tensor, target: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The critic's loss: its forecast (`adv`) against each game's reward, Huber over the moves of
    games (`rows` 1) -> (the loss, its numbers: `critic` the loss, `critic_explained` the share of
    the rewards' variance it takes off)."""
    m = rows.float()
    n = m.sum().clamp(min=1.0)
    r = target.float()
    loss = (F.huber_loss(pred.float(), r, reduction="none", delta=CRITIC_DELTA) * m).sum() / n
    with torch.no_grad():
        var_r = (((r - (r * m).sum() / n) ** 2) * m).sum() / n
        e = (r - pred.float()) * m
        var_e = (((e - e.sum() / n) ** 2) * m).sum() / n
        stats = {"critic": float(loss.detach()), "critic_explained": float(1.0 - var_e / var_r.clamp(min=1e-9))}
    return loss, stats


def played_baseline(b: dict, now: torch.Tensor) -> tuple[torch.Tensor, float]:
    """PPO's expectation of each move: the critic's forecast when the move was played
    (`root_forecast`) - of a game the network had not trained on yet, as PPO computes a move's
    advantage once, when its game is played - where the record keeps one, else the critic's
    forecast now (`now`, detached). The forecast now, of a game whose positions the critic has
    trained on, already knows its result and takes the move's signal off with it. -> (the baseline
    [B], the share of the rows with the forecast of their own moment)."""
    rf = b["root_forecast"].float()
    have = torch.isfinite(rf)
    return torch.where(have, rf, now.detach().float()), float(have.float().mean())


def explained_within(pred: torch.Tensor, target: torch.Tensor, group: torch.Tensor) -> float | None:
    """The share of `target`'s spread that `pred` explains within each group (a group: one
    opponent at one table size), the groups pooled: 1 - the sum of the squared errors over the sum
    of the squared targets, both taken off their group's mean. None for fewer than two rows in every
    group."""
    pred, target = pred.float(), target.float()
    err = sq = 0.0
    for g in group.unique():
        k = group == g
        if int(k.sum()) < 2:
            continue
        t = target[k] - target[k].mean()
        e = t - (pred[k] - pred[k].mean())
        err += float((e * e).sum())
        sq += float((t * t).sum())
    return None if sq <= 0 else 1.0 - err / sq


def adapt_critic_weight(weight: float, gap: float, target: float = CRITIC_GAP, lo: float = CRITIC_WEIGHT_MIN) -> float:
    """The critic's brake: its loss's weight by the gap between what it explains of games it
    trained on and of games it never saw (`explained_within` of each) - down by a third when the
    gap is more than 1.5 times `target`, up by half when it is under `target` / 1.5, within lo..1."""
    if gap > 1.5 * target:
        weight *= 2.0 / 3.0
    elif gap < target / 1.5:
        weight *= 1.5
    return min(1.0, max(lo, weight))


def batch_loss(out: dict, b: dict, method: str, *, lessons: int = 0, trail_weight: float = 0.1, critic: bool = False,
               hold: float = 0.0, kl_beta: float = KL_BETA, end_rows: torch.Tensor | None = None, played: bool = False,
               critic_weight: float = 1.0) -> tuple[torch.Tensor, dict, dict]:
    """The loss of a training batch -> (the total, its terms, PPO's and the critic's numbers).

    `method` (`config.METHODS`): "teacher" - cross-entropy to `policy` at every row; "imitate" - the
    same weighted by `score_by_table`; "ppo" - `ppo_policy` on the moves of games, the batch's last
    `lessons` rows being lessons (cross-entropy). PPO's target is `adv_td` where it is finite, else
    `advantage` (the reward); with `critic` the critic head (`adv`) is the baseline - its forecast
    when the move was played with `played` (`played_baseline`), else its forecast now - and learns
    `critic_td` where it is finite, else `advantage`, its loss weighted by `critic_weight`. A proven
    move the game went on with (`forced` 1) is not the network's: neither the policy nor the critic
    learns from it, only from the moves after it. `end_rows`: as `forecast_losses`."""
    weights = {**WEIGHTS, "trail": trail_weight}
    stats: dict = {}
    if method == "ppo":
        rows = torch.ones_like(b["advantage"])
        taught = torch.zeros_like(rows)  # the lessons, the batch's last rows: by cross-entropy, nothing else
        if lessons:
            rows[-lessons:] = 0.0
            taught[-lessons:] = 1.0
        if "forced" in b:  # a proven move the game went on with is not the network's: not trained
            rows = rows * (b["forced"] == 0).float()
        target = b["advantage"].float()
        if "adv_td" in b:
            td = b["adv_td"].float()
            have = torch.isfinite(td)
            target = torch.where(have, td, target)
            stats["td_rows"] = float(have.float().mean())
        baseline = None
        if critic:
            baseline = out["adv"].detach()
            if played:
                baseline, stats["base_played"] = played_baseline(b, out["adv"])
        policy, stats_ppo = ppo_policy(out["logits"], b, target, rows, hold, kl_beta, baseline, lessons=taught)
        stats.update(stats_ppo)
    else:
        ce = -(b["policy"].float() * F.log_softmax(out["logits"], dim=-1)).sum(-1)
        if method == "imitate":
            ce = ce * score_by_table(b["score"][:, 0], b["n_players"])
        policy = ce.mean()
    parts = {"policy": policy, **forecast_losses(out, b, end_rows, trail="trail" in out)}
    total = sum(weights[k] * v for k, v in parts.items())
    if method == "ppo" and critic:
        goal = b["advantage"].float()
        if "critic_td" in b:
            td = b["critic_td"].float()
            goal = torch.where(torch.isfinite(td), td, goal)
        crit, crit_stats = critic_loss(out["adv"], goal, rows)
        total = total + CRITIC_WEIGHT * critic_weight * crit
        stats.update(crit_stats)
    return total, parts, stats


def adapt_kl_beta(beta: float, kl: float, target: float = KL_TARGET, lo: float = 1e-3, hi: float = 1e3) -> float:
    """PPO's adaptive KL penalty (Schulman et al. 2017, section 4): its weight up by half when the
    measured KL is more than 1.5 times the target, down by a third when under the target / 1.5."""
    if kl > 1.5 * target:
        beta *= 1.5
    elif kl < target / 1.5:
        beta /= 1.5
    return min(hi, max(lo, beta))


def adapt_entropy_hold(weight: float, entropy: float, target: float, lo: float = 1e-3, hi: float = 1.0) -> float:
    """The weight of the push against a wider policy that holds its entropy at the phase's start:
    up by a fifth (from `lo` when off) while the entropy is more than 3 % above the target, down by
    a sixth while more than 3 % below it, and off once under `lo`. One-sided: it never widens."""
    if entropy > target * 1.03:
        weight = max(weight * 1.2, lo)
    elif entropy < target * 0.97:
        weight /= 1.2
        if weight < lo:
            weight = 0.0
    return min(hi, weight)


def warm_lr(lr: float, step: int, fresh_at: int, warmup: int = 500) -> float:
    """The learning rate at `step` of an optimizer that started fresh at step `fresh_at`: up from
    lr / warmup to lr over `warmup` steps, since a fresh Adam's first steps move every weight by
    about the rate whatever its gradient."""
    return lr * min(1.0, (step - fresh_at + 1) / warmup)
