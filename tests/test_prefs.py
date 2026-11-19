"""What a network prefers at the opening, read from its policy: the tickets it keeps, and the routes it
builds with chosen tickets kept (the chart page's tickets view)."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from deepttr import prefs as P
from deepttr.charts.server import Preferences, Run, handler
from test_train_trainer import init_net


def test_a_seats_opening_offer_is_set_and_its_choices_named(engine):
    g = engine.Game(players=3, seed=4)
    seat = g.current
    g.deal_opening(seat, [3, 17, 25])
    assert sorted(g.offer()) == [3, 17, 25]
    sets = {tuple(sorted(s)) for _, s in g.keep_sets()}
    assert sets == {(3, 17), (3, 25), (17, 25), (3, 17, 25)}, "keep two or three at the opening"
    other = (seat + 1) % 3
    g.deal_opening(other, [4, 9])
    assert sorted(g.offer()) == [3, 17, 25], "the seat to choose keeps its offer"
    act = next(a for a, s in g.keep_sets() if sorted(s) == [3, 17])
    g.step(act)
    with pytest.raises(ValueError):
        g.deal_opening(other, [4, 9])
    assert engine.Game(players=2, seed=1).keep_sets() and not g.copy().is_over()


@pytest.fixture
def prefs(engine, tmp_path):
    return P.Prefs(init_net(engine, tmp_path / "net.pt"), "cpu")


def test_the_ranking_is_every_tickets_chance_to_be_kept_and_of_keeping_two(prefs):
    offers = [(0, 1, 2), (0, 3, 4), (5, 6, 7)]
    r = prefs.ranking(2, offers)
    assert len(r["tickets"]) == 30 and r["positions"] == len(offers) * P.DEALS
    assert all(0 <= v <= 1 for v in r["tickets"]) and 0 <= r["keep_two"] <= 1
    assert r["tickets"][29] == 0.0 and r["third"][29] is None, "a ticket in no offer"
    assert all(0 <= x <= 1 for x in r["third"] if x is not None) and r["fit"] <= 1
    per = prefs.opening(2, offers, P.DEALS)
    kept0 = np.mean([sum(p for s, p in d.items() if 0 in s) for o, ds in zip(offers, per) if 0 in o for d in ds])
    assert r["tickets"][0] == pytest.approx(kept0, abs=1e-4)
    assert all(sum(d.values()) == pytest.approx(1.0, abs=1e-5) for ds in per for d in ds)


def test_the_model_of_the_opening_finds_each_tickets_weight_against_keeping_two():
    import itertools
    rng = np.random.default_rng(1)
    u, b = rng.normal(0, 1, 30), -0.4  # choices made by the model itself: it gives the weights back
    offers = list(itertools.combinations(range(30), 3))[:600]
    res = []
    for o in offers:
        sets = [frozenset(s) for s in ([o[0], o[1]], [o[0], o[2]], [o[1], o[2]], list(o))]
        lg = np.array([sum(u[t] for t in s) + (b if len(s) == 3 else 0.0) for s in sets])
        p = np.exp(lg - lg.max())
        res.append([dict(zip(sets, p / p.sum()))])
    third, fit = P.against_stopping(offers, res, 30)
    assert fit == pytest.approx(1.0) and third == pytest.approx(1 / (1 + np.exp(-(u + b))), abs=1e-9)


def test_with_chosen_tickets_every_other_and_taking_no_more(prefs):
    one = prefs.with_tickets(3, [7])
    assert one["kind"] == "pair" and len(one["others"]) == 29 and 0 <= one["only_two"] <= 1
    assert set(one["third"]) == set(one["others"]) and all(0 <= x <= 1 for x in one["third"].values())
    two = prefs.with_tickets(2, [7, 3])
    assert two["chosen"] == [3, 7] and two["kind"] == "third" and len(two["others"]) == 28
    row = two["others"]["0"]
    assert row["all"] + row["only_chosen"] + sum(row["instead_of"].values()) == pytest.approx(1.0, abs=2e-3)
    assert two["only_chosen"] == pytest.approx(np.mean([r["only_chosen"] for r in two["others"].values()]), abs=1e-3)
    three = prefs.with_tickets(4, [1, 2, 3])
    assert three["kind"] == "offer" and sum(c["p"] for c in three["choices"]) == pytest.approx(1.0, abs=2e-3)
    for bad in ([], [1, 2, 3, 4], [31]):
        with pytest.raises(ValueError):
            prefs.with_tickets(2, bad)


def test_the_routes_built_with_chosen_tickets_and_by_which_turn(prefs):
    r = prefs.routes(2, [3, 7], games=4)
    assert r["games"] == 4 and r["routes"], "routes claimed"
    for x in r["routes"]:
        assert 0 < x["share"] <= 1 and 1 <= x["turn"] <= P.TURNS and len(x["by_turn"]) == P.TURNS
        assert x["by_turn"] == sorted(x["by_turn"]) and x["by_turn"][-1] == pytest.approx(x["share"], abs=1e-3)
        assert x["by_turn"][x["turn"] - 1] >= x["share"] / 2 - 1e-6
    with pytest.raises(ValueError):
        prefs.routes(2, [3])


def test_the_page_serves_the_map_and_the_newest_networks_preferences(engine, tmp_path):
    root = tmp_path / "run"
    (root / "phase09" / "snapshots").mkdir(parents=True)
    init_net(engine, root / "phase09" / "snapshots" / "00000500.pt")
    init_net(engine, root / "phase09" / "snapshots" / "00001000.pt")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler([("run", Run(root))], Preferences("cpu")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    get = lambda path: urllib.request.urlopen(base + path, timeout=60).read()  # noqa: E731
    try:
        d = json.loads(get("/data?view=explain"))
        assert "explain" in d["pages"] and d["view"]["network"] == {"phase": 9, "step": 1000}
        m = json.loads(get("/map"))
        assert len(m["cities"]) == 36 and len(m["routes"]) == 100 and len(m["tickets"]) == 30 and m["board"]["image"] == "board.webp"
        assert get("/board.webp")[:4] == b"RIFF"
        t = json.loads(get("/prefs?kind=tickets&table=2&tickets=4,9"))
        assert t["kind"] == "third" and t["network"] == {"phase": 9, "step": 1000}
        for bad in ("/prefs?kind=nothing&table=2", "/prefs?kind=tickets&table=7&tickets=1", "/prefs?kind=routes&table=2&tickets=1"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(bad)
            assert e.value.code == 400
    finally:
        httpd.shutdown()
