"""What a network prefers at the opening, read from its policy: the tickets it keeps and, with chosen
tickets kept, the routes it then builds and when (the chart page's tickets view).

Nothing here is a match result. A position is dealt, the network is asked, and its probabilities are
averaged over many deals:

- `ranking`: every ticket's chance to be kept when it comes in the opening offer of three, averaged
  over every offer it can come in (each in `DEALS` deals), and the chance the network keeps two of
  the three rather than all three - taking no more. And each ticket weighed against taking no more:
  the network's choices are fitted by a model where every ticket adds its own weight to a choice
  that keeps it, and keeping three a weight of its own (the log of each choice's probability less
  the offer's mean, least squares); a ticket's chance against stopping is then the chance the network
  keeps it as the third of three rather than only the other two - above one half, the ticket is worth
  more to it than taking no third;
- `with_tickets`: with one chosen ticket, for every other its chance to be kept together with the
  chosen one (offers of the chosen, it and a third), the chance of keeping only two, and its chance
  against stopping by the model above fitted to these offers alone; with two, for
  every third the chances of keeping all three, only the chosen two (taking no more) or the third in
  place of one of them; with three, the chances of each choice of that offer;
- `routes`: two or three chosen tickets kept at the opening by one seat, and the games played on with
  the network at every seat, its moves drawn from its policy as in training: for every route the share
  of games in which that seat claims it, and the share by each of its turns - the turn by which half
  of those claims are made is when the preference has formed.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

DEALS = 2  # the deals of each offer of the ranking
PAIR_DEALS, THIRD_DEALS, OFFER_DEALS = 4, 16, 64  # with one, two, three chosen tickets
GAMES = 128  # the games of `routes`
TURNS = 40  # the seat's turns `routes` counts claims by
SEED = 20261128


def softmax_rows(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    z = np.where(legal > 0, logits.astype(np.float64), -np.inf)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def stack(obs: list[dict]) -> dict:
    return {k: np.concatenate([o[k] for o in obs]) for k in obs[0]}


class Prefs:
    """A network's preferences (see the module). `net`: a checkpoint's path."""

    def __init__(self, net: str | Path, device: str = "cpu") -> None:
        from deepttr import _engine
        from deepttr import net as N
        from deepttr.play import Evaluator

        self.E = _engine
        self.ev = Evaluator(N.load(net)[0], device)
        dims = _engine.dims()
        self.n_tickets, self.n_claim = dims["n_tickets"], dims["n_claim"]
        self.claim_route = np.asarray(dims["claim_route"], np.int64)
        self.n_routes = dims["n_routes"]

    # ---- the opening
    def opening(self, table: int, offers: list[tuple[int, ...]], deals: int, seed: int = SEED) -> list[list[dict]]:
        """For each offer, in `deals` deals: {kept tickets (a frozenset): the network's probability}."""
        obs, sets = [], []
        for i, offer in enumerate(offers):
            for d in range(deals):
                g = self.E.Game(players=table, seed=seed + 1000 * i + d)
                seat = g.current
                g.deal_opening(seat, list(offer))
                obs.append(g.observation(seat))
                sets.append(g.keep_sets())
        out: list[list[dict]] = [[] for _ in offers]
        for start in range(0, len(obs), 2048):
            part = stack(obs[start:start + 2048])
            p = softmax_rows(self.ev(part), part["legal"])
            for j in range(len(p)):
                row = start + j
                out[row // deals].append({frozenset(t): float(p[j, a]) for a, t in sets[row]})
        return out

    def ranking(self, table: int, offers: list[tuple[int, ...]] | None = None) -> dict:
        """See the module; `offers`: these alone, not every offer of three."""
        offers = offers or list(itertools.combinations(range(self.n_tickets), 3))
        res = self.opening(table, offers, DEALS)
        kept, seen, two = np.zeros(self.n_tickets), np.zeros(self.n_tickets), []
        for offer, deals in zip(offers, res):
            for d in deals:
                for t in offer:
                    kept[t] += sum(p for s, p in d.items() if t in s)
                    seen[t] += 1
                two.append(sum(p for s, p in d.items() if len(s) == 2))
        third, fit = against_stopping(offers, res, self.n_tickets)
        return {"table": table, "tickets": [round(float(k / max(s, 1)), 4) for k, s in zip(kept, seen)],
                "keep_two": round(float(np.mean(two)), 4), "positions": len(offers) * DEALS,
                "third": [round(float(x), 4) if np.isfinite(x) else None for x in third], "fit": round(fit, 3)}

    def with_tickets(self, table: int, chosen: list[int]) -> dict:
        chosen = sorted(set(int(t) for t in chosen))
        if not 1 <= len(chosen) <= 3 or any(not 0 <= t < self.n_tickets for t in chosen):
            raise ValueError("one to three tickets of the map")
        others = [t for t in range(self.n_tickets) if t not in chosen]
        if len(chosen) == 1:
            a = chosen[0]
            offers = [(a, c, x) for c, x in itertools.combinations(others, 2)]
            res = self.opening(table, offers, PAIR_DEALS)
            with_a, seen, two, drop = {c: 0.0 for c in others}, {c: 0 for c in others}, [], []
            for offer, deals in zip(offers, res):
                for d in deals:
                    for c in offer[1:]:
                        with_a[c] += sum(p for s, p in d.items() if a in s and c in s)
                        seen[c] += 1
                    two.append(sum(p for s, p in d.items() if len(s) == 2 and a in s))
                    drop.append(sum(p for s, p in d.items() if a not in s))
            third, _ = against_stopping(offers, res, self.n_tickets)  # with the chosen in every offer
            return {"table": table, "chosen": chosen, "kind": "pair",
                    "others": {str(c): round(with_a[c] / max(seen[c], 1), 4) for c in others},
                    "third": {str(c): round(float(third[c]), 4) for c in others},
                    "only_two": round(float(np.mean(two)), 4), "drop_chosen": round(float(np.mean(drop)), 4)}
        if len(chosen) == 2:
            a, b = chosen
            offers = [(a, b, c) for c in others]
            res = self.opening(table, offers, THIRD_DEALS)
            rows = {}
            for (_, _, c), deals in zip(offers, res):
                m = lambda s: float(np.mean([d.get(frozenset(s), 0.0) for d in deals]))  # noqa: E731
                rows[str(c)] = {"all": round(m((a, b, c)), 4), "only_chosen": round(m((a, b)), 4),
                                "instead_of": {str(a): round(m((b, c)), 4), str(b): round(m((a, c)), 4)}}
            return {"table": table, "chosen": chosen, "kind": "third", "others": rows,
                    "only_chosen": round(float(np.mean([r["only_chosen"] for r in rows.values()])), 4)}
        res = self.opening(table, [tuple(chosen)], OFFER_DEALS)[0]
        sets = sorted({s for d in res for s in d}, key=lambda s: (-len(s), sorted(s)))
        return {"table": table, "chosen": chosen, "kind": "offer",
                "choices": [{"kept": sorted(s), "p": round(float(np.mean([d.get(s, 0.0) for d in res])), 4)} for s in sets]}

    # ---- the games after the opening
    def routes(self, table: int, chosen: list[int], games: int = GAMES, seed: int = SEED) -> dict:
        """The routes the seat that keeps `chosen` (two or three tickets) at the opening claims, and
        by which of its turns (see the module)."""
        chosen = sorted(set(int(t) for t in chosen))
        if len(chosen) not in (2, 3) or any(not 0 <= t < self.n_tickets for t in chosen):
            raise ValueError("two or three tickets of the map: the opening keeps two at least")
        rng = np.random.default_rng(seed)
        gs, seats = [], []
        for k in range(games):
            g = self.E.Game(players=table, seed=seed + k)
            seat = k % table
            g.deal_opening(seat, chosen)
            gs.append(g)
            seats.append(seat)
        turn = [0] * games  # the seat's turns begun
        last = [False] * games  # a turn of the seat under way: its last decision began or went on with one
        claimed: list[dict[int, int]] = [{} for _ in range(games)]  # route -> the seat's turn it was claimed in
        while True:
            live = [i for i, g in enumerate(gs) if not g.is_over()]
            if not live:
                break
            ask, obs = [], []
            for i in live:
                g = gs[i]
                cur = g.current
                legal = g.legal()
                offer = g.offer()
                if cur == seats[i] and offer and turn[i] == 0 and set(chosen) <= set(offer):  # its opening: the chosen
                    act = next(a for a, s in g.keep_sets() if sorted(s) == chosen)
                    self.play(g, i, act, seats, turn, last, claimed)
                    continue
                if len(legal) <= 1:  # one move, or none: a pass
                    self.play(g, i, legal[0] if legal else -1, seats, turn, last, claimed)
                    continue
                ask.append(i)
                obs.append(g.observation(cur))
            if not ask:
                continue
            part = stack(obs)
            p = softmax_rows(self.ev(part), part["legal"])
            for j, i in enumerate(ask):
                act = int(rng.choice(len(p[j]), p=p[j]))
                self.play(gs[i], i, act, seats, turn, last, claimed)
        share = np.zeros(self.n_routes)
        by_turn = np.zeros((self.n_routes, TURNS))
        for c in claimed:
            for r, t in c.items():
                share[r] += 1
                by_turn[r, min(t, TURNS) - 1:] += 1
        out = []
        for r in range(self.n_routes):
            if not share[r]:
                continue
            cum = by_turn[r] / games
            half = int(np.argmax(by_turn[r] >= share[r] / 2)) + 1
            out.append({"route": r, "share": round(share[r] / games, 4), "turn": half, "by_turn": [round(float(x), 3) for x in cum]})
        out.sort(key=lambda x: -x["share"])
        return {"table": table, "chosen": chosen, "games": games, "routes": out}

    def play(self, g, i: int, act: int, seats: list[int], turn: list[int], last: list[bool], claimed: list[dict]) -> None:
        cur = g.current
        if cur != seats[i]:
            last[i] = False
        elif not g.offer() or last[i]:  # its opening choice begins no turn; a choice after a draw goes on with one
            if not last[i]:
                turn[i] += 1
            last[i] = True
            if 0 <= act < self.n_claim:
                claimed[i].setdefault(int(self.claim_route[act]), turn[i])
        g.step(int(act))


def against_stopping(offers: list[tuple[int, ...]], res: list[list[dict]], n_tickets: int) -> tuple[np.ndarray, float]:
    """Each ticket's chance to be kept as the third of three rather than only the other two, by the
    additive model of the network's opening choices (see the module), and the share of the choices'
    spread the model explains. A ticket in no offer: NaN."""
    rows, ys = [], []
    for offer, deals in zip(offers, res):
        for d in deals:
            sets = list(d)
            f = np.array([[1.0 if t in s else 0.0 for t in range(n_tickets)] + [1.0 if len(s) == 3 else 0.0] for s in sets])
            y = np.log(np.maximum([d[s] for s in sets], 1e-300))
            rows.append(f - f.mean(0))
            ys.append(y - y.mean())
    x, y = np.concatenate(rows), np.concatenate(ys)
    theta, *_ = np.linalg.lstsq(x, y, rcond=None)
    w = theta[:n_tickets] + theta[n_tickets]  # a ticket's weight as a third less taking none: the model fixes no more
    seen = np.zeros(n_tickets, bool)
    for offer in offers:
        seen[list(offer)] = True
    fit = 1.0 - float(((y - x @ theta) ** 2).sum() / max((y ** 2).sum(), 1e-12))
    return np.where(seen, 1.0 / (1.0 + np.exp(-w)), np.nan), fit


def newest_network(root: Path) -> tuple[Path, dict] | None:
    """The newest snapshot of the newest phase of a run root that has one, and what it is; without
    one, the published network that comes with the package."""
    for phase in sorted((p for p in Path(root).glob("phase[0-9][0-9]") if p.is_dir()), reverse=True):
        snaps = sorted((phase / "snapshots").glob("*.pt"), key=lambda q: int(q.stem) if q.stem.isdigit() else -1)
        if snaps and snaps[-1].stem.isdigit():
            return snaps[-1], {"phase": int(phase.name[-2:]), "step": int(snaps[-1].stem)}
    from deepttr.net import PUBLISHED

    return (PUBLISHED, {"published": True}) if Path(PUBLISHED).is_file() else None


def map_data() -> dict:
    """The map for the page: cities (names, lon/lat), routes (cities, colour, length) and tickets."""
    from deepttr import _engine

    m = json.loads(_engine.map_json())
    return {"cities": [{"name": n, **xy} for n, xy in zip(m["cities"], m["layout"])],
            "routes": [{"a": r["a"], "b": r["b"], "color": r["color"], "length": r["length"], "pair": r["pair"]} for r in m["routes"]],
            "tickets": m["tickets"]}
