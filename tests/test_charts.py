"""The chart page and the static charts of a training run (deepttr.charts), on a small run root
written here: two phases and the ratings."""
import json
import re
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from deepttr.charts import data, export
from deepttr.charts.server import Run, handler, parse_runs

T0 = datetime(2026, 1, 1, 8, 0, 0)


def at(minutes: float) -> str:
    return (T0 + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S")


def write_lines(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def train(minutes, step, games, **fields) -> dict:
    return {"at": at(minutes), "by": "trainer", "event": "train", "step": step, "g_games": games, **fields}


def pool(won, games=300, score=100.0, tickets=40.0) -> dict:
    return {"g_games": games, "g_won": won, "g_player_score": score, "g_player_ticket_points": tickets}


def cell(step, games_so_far, opponent, players, move, first, games=400) -> dict:
    return {"at": at(step / 10), "step": step, "train_games": games_so_far, "opponent": opponent, "players": players,
            "move": move, "deals": 100, "games": games, "first_places": first, "points": 120.0, "opponent_points": 110.0}


@pytest.fixture
def root(tmp_path):
    one = tmp_path / "phase01"
    one.mkdir()
    write_lines(one / "log.jsonl", [
        {"at": at(0), "by": "trainer", "event": "start"},
        train(5, 100, 1000, g_player_completed_start=1.5, g_player_failed_start=0.5, g_player_tickets=2.0),
        train(10, 200, 1000, g_player_completed_start=1.8, g_player_failed_start=0.2, g_player_tickets=2.1),
        {"at": at(12), "by": "trainer", "event": "end", "step": 240},
        {"at": at(120), "by": "trainer", "event": "resume", "step": 240},  # stopped for 108 minutes
        train(125, 300, 1000, g_player_completed_start=1.9, g_player_failed_start=0.1, g_player_tickets=2.2),
    ])
    (one / "phase.json").write_text(json.dumps({"phase": 1, "name": "Completing a ticket", "about": "Two players.", "rule": "built",
                                                "verdict": "success", "numbers": {"built": 0.95, "threshold": 0.9},
                                                "steps": 300, "games": 3000, "hours": 0.29}), encoding="utf-8")
    (one / "recipe.toml").write_text('teacher = 0.1\n', encoding="utf-8")
    five = tmp_path / "phase05"
    five.mkdir()
    league = lambda w: {"card hoarder@2": pool(w), "card hoarder@3": pool(w), "phase 4@2": pool(w - 0.1), "phase 4@3": pool(w - 0.1)}  # noqa: E731
    write_lines(five / "log.jsonl", [
        {"at": at(0), "by": "trainer", "event": "start"},
        train(5, 50, 10, league=league(0.5)),
        train(10, 100, 10, league=league(0.6)),
        {"at": at(11), "by": "worker0", "event": "selfplay", "look_games": 10, "look_proven": 4, "look_checked": 20},
    ])
    write_lines(five / "measures.jsonl", [
        cell(50, 610, "card hoarder", 2, "sample", 200), cell(50, 610, "card hoarder", 3, "sample", 120),
        cell(50, 610, "phase 4", 2, "sample", 180), cell(50, 610, "phase 4", 3, "sample", 100),
        cell(100, 1220, "card hoarder", 2, "sample", 240),  # a snapshot not measured at every cell yet
        cell(50, 610, "card hoarder", 2, "first", 220), cell(50, 610, "ticket builder", 2, "first", 380),
    ])
    (tmp_path / "elo.json").write_text(json.dumps({"anchor": "ticket builder", "matches": 3, "players": {
        "phase 5": {"elo": 600.0, "lo": 560.0, "hi": 640.0, "games": 800}, "phase 1": {"elo": -400.0, "lo": -450.0, "hi": -350.0, "games": 800},
        "card hoarder": {"elo": 500.0, "lo": 470.0, "hi": 530.0, "games": 800}, "ticket builder": {"elo": 0.0, "lo": 0.0, "hi": 0.0, "games": 800}}}),
        encoding="utf-8")
    return tmp_path


def chart(view: dict, cid: str) -> dict:
    return next(c for c in view["charts"] if c["id"] == cid)


def test_the_second_phase_draws_the_best_move_and_the_average_with_its_rule(tmp_path):
    two = tmp_path / "phase02"
    two.mkdir()
    write_lines(two / "log.jsonl", [{"at": at(0), "by": "trainer", "event": "start"},
                                    train(5, 2000, 500, g_player_ticket_points=30.0), train(10, 4000, 500, g_player_ticket_points=33.0)])
    best = [42.0, 47.0, 49.0, 51.0, 52.0, 52.5, 53.0, 52.8, 53.4, 53.1, 53.6]
    write_lines(two / "tickets.jsonl", [{"at": at(i), "step": 2000 * i, "train_games": 500 * i, "deals": 1024, "move": move,
                                         "ticket_points_per_seat": v + (20 if move == "first" else 0)}
                                        for move in ("best", "first") for i, v in enumerate(best)])
    (two / "recipe.toml").write_text('phase = 2\n[end]\nrule = "plateau"\nmeasure = "tickets best"\nreach = 50\nn = 5\ngain = 1.0\n',
                                     encoding="utf-8")
    points = chart(data.load(tmp_path)["views"]["2"], "points")
    assert points["title"] == "Ticket points: the best move and the average"
    assert [s["name"] for s in points["series"]] == ["best move (1,024 games of two on the same deals)",
                                                     "average: training games, the network moving by sampling"]
    assert [p[3] for p in points["series"][0]["points"]] == best, "the best move's measures, not the first choice's"
    assert points["refs"] == [{"y": 50, "label": "goal: best move 50"}]
    assert points["now"] == ("best move: first 42.0, best 53.6, last 53.6 (step 20,000); the mean of the last 5 measures minus "
                             "the 5 before: +2.9 (plateau - at most 1); the average now 33.0")
    # ended at the snapshot of step 12,000: what it trained after that is not drawn
    (two / "phase.json").write_text(json.dumps({"phase": 2, "rule": "plateau", "verdict": "ended", "steps": 20_000,
                                                "end_snapshot": "snapshots/00012000.pt"}), encoding="utf-8")
    view = data.load(tmp_path)["views"]["2"]
    assert [p[1] for p in chart(view, "points")["series"][0]["points"]] == [0, 2000, 4000, 6000, 8000, 10000, 12000]
    assert view["header"]["steps"] == 12_000 and view["end"]["s"] == 12_000


def test_hours_leave_out_a_stop_and_games_count_the_league(root):
    views = data.load(root)["views"]
    built = chart(views["1"], "built")
    pts = built["series"][0]["points"]
    assert [p[1] for p in pts] == [100, 200, 300] and [p[0] for p in pts] == [1000, 2000, 3000]
    assert pts[-1][2] == pytest.approx(17 / 60, abs=1e-3)  # 12 minutes, the stop of 108 left out, 5 more
    assert [p[3] for p in pts] == pytest.approx([75.0, 90.0, 95.0])
    assert built["refs"] == [{"y": 90.0, "label": "success threshold 90 %"}]
    assert built["now"] == "now 95.0 %: completed 1.90 of 2.00 taken, at step 300; success threshold 90 %"
    assert views["1"]["end"] == {"n": 3000, "s": 300, "h": pytest.approx(17 / 60, abs=1e-3)}
    games = [p[0] for p in chart(views["5"], "score2")["series"][0]["points"]]
    assert games == [1210, 2420]  # the self-play's 10 and the league's 1,200 a line


def test_a_chart_a_table_shows_the_tickets_taken_built_and_failed(tmp_path):
    nine = tmp_path / "phase09"
    nine.mkdir()
    def league(taken, built, failed):
        return {"phase 8@3": {"g_games": 100, "g_player_tickets": taken, "g_player_completed": built, "g_player_failed": failed},
                "phase 7@3": {"g_games": 300, "g_player_tickets": taken + 1, "g_player_completed": built + 1, "g_player_failed": failed}}
    write_lines(nine / "log.jsonl", [{"at": at(0), "by": "trainer", "event": "start"},
                                     train(5, 50, 10, league=league(5.0, 4.0, 1.0)), train(10, 100, 10, league=league(6.0, 4.5, 1.5))])
    view = data.load(tmp_path)["views"]["9"]
    c = chart(view, "tickets3")
    by = {s["name"]: [p[3] for p in s["points"]] for s in c["series"]}
    assert by == {"taken": [5.75, 6.75], "built": [4.75, 5.25], "failed": [1.0, 1.5]}, "weighted by the pools' games"
    assert c["now"] == "now taken 6.75: built 5.25, failed 1.50"
    assert not any(x["id"] == "tickets2" for x in view["charts"]), "no games at that table: no chart"


def test_the_goal_is_the_mean_of_complete_snapshots(root):
    plateau = chart(data.load(root)["views"]["5"], "plateau")
    (p,) = plateau["series"][0]["points"]  # step 100 lacks three of its four cells
    # at the games of the training line of its step (1,210), not those its line names (610)
    assert p == [1210, 50, pytest.approx(5 / 60, abs=1e-3), pytest.approx(100 * (200 + 120 + 180 + 100) / 1600)]
    assert plateau["now"] == "now 37.5 % (step 50); the switch needs 8 measures, there are 1"
    # a run of the recipes snapshots every `snapshot_steps` steps: step 50 is then off the grid, a stop's
    (root / "phase05" / "config.json").write_text('{"snapshot_steps": 100}', encoding="utf-8")
    assert [p[1] for p in chart(data.load(root)["views"]["5"], "plateau")["series"][0]["points"]] == [100]
    assert {m["step"] for m in data.Phase(root / "phase05", 5).measures} == {100}


def test_an_opponent_gets_its_chart_by_table(root):
    view = data.load(root)["views"]["5"]
    ids = [c["id"] for c in view["charts"]]
    assert ids[:3] == ["plateau", "vs-card-hoarder", "vs-phase-4"]  # the bots first, then the phase ends
    vs = chart(view, "vs-card-hoarder")
    by = {s["name"]: [p[3] for p in s["points"]] for s in vs["series"]}
    assert by["table of 2 players, %"] == pytest.approx([50.0, 60.0]) and by["mean of the tables, %"] == pytest.approx([50.0, 60.0])
    assert vs["now"] == ("now: mean 60.0 %; at 2 - 60.0 %, at 3 - 60.0 %; matches (about 400 games a table, the network moving "
                         "by sampling): at 2 - 60.0 % (step 100), at 3 - 30.0 % (step 50)")


def test_a_small_pools_tables_come_seldom_and_the_mean_holds_each_for_an_hour(tmp_path):
    seven = tmp_path / "phase07"
    seven.mkdir()
    write_lines(seven / "log.jsonl", [
        {"at": at(0), "by": "trainer", "event": "start"},
        train(5, 50, 10, league={"card hoarder@2": pool(0.6)}),  # the table of 3 not seen yet: no mean
        train(10, 100, 10, league={"card hoarder@3": pool(0.4)}),  # the table of 2 of five minutes before
        train(20, 150, 10, league={"phase 6@2": pool(0.5)}),  # nothing new against the card hoarder: no point
        train(100, 200, 10, league={"card hoarder@3": pool(0.2)}),  # the table of 2 older than an hour
        train(110, 250, 10, league={"card hoarder@2": pool(0.8)}),
    ])
    vs = chart(data.load(tmp_path)["views"]["7"], "vs-card-hoarder")
    mean = next(s for s in vs["series"] if s["name"] == "mean of the tables, %")
    assert [(p[1], p[3]) for p in mean["points"]] == [(100, pytest.approx(50.0)), (250, pytest.approx(50.0))]
    assert vs["now"].startswith("now: mean 50.0 %; at 2 - 80.0 %, at 3 - 20.0 %")


def test_the_policy_width_and_the_critic_learning_by_heart(root):
    five = root / "phase05"
    write_lines(five / "log.jsonl", [
        {"at": at(0), "by": "trainer", "event": "start"},
        train(5, 50, 10, loss_entropy=0.9, critic_seen=0.5, critic_fresh=0.1, critic_weight=0.67),
        train(10, 100, 10, loss_entropy=0.8, critic_seen=0.3, critic_fresh=0.2, critic_weight=1.0),
    ])
    write_lines(root / "phase01" / "width.jsonl", [{"step": 100, "entropy": 1.5, "positions": 4000}, {"step": 200, "entropy": 1.2, "positions": 4000}])
    views = data.load(root)["views"]
    width = chart(views["5"], "width")
    assert [p[3] for p in width["series"][0]["points"]] == pytest.approx([0.9, 0.8]) and width["now"] == "last line: 0.800"
    held = chart(views["5"], "memorize")
    by = {s["name"]: [p[3] for p in s["points"]] for s in held["series"]}
    assert by["games it trains on, %"] == pytest.approx([50.0, 30.0]) and by["games it never saw, %"] == pytest.approx([10.0, 20.0])
    assert "a gap of 10.0 points" in held["now"] and "weight 1.00" in held["now"]
    snaps = chart(views["1"], "width")
    assert [p[3] for p in snaps["series"][0]["points"]] == pytest.approx([1.5, 1.2]) and "step 200" in snaps["now"]


def test_the_curriculum_lays_the_phases_end_to_end(root):
    cur = data.load(root)["views"]["curriculum"]
    one, five = cur["bands"]
    assert (one["phase"], five["phase"]) == (1, 5) and five["from"] == one["to"] and one["to"]["n"] == 3000
    bots = chart(cur, "bots")
    hoarder = next(s for s in bots["series"] if s["name"] == "against the card hoarder")
    assert hoarder["points"][0][0] == 3000 + 1210 and hoarder["points"][0][3] == pytest.approx(55.0)
    lo, hi = data.wilson(220, 400)
    assert hoarder["points"][0][4:] == pytest.approx([100 * lo, 100 * hi], abs=1e-3)
    elo = chart(cur, "elo")
    assert elo["kind"] == "phases" and [p[0] for p in elo["series"][0]["points"]] == [1, 5]
    assert {r["label"] for r in elo["refs"]} == {"card hoarder", "ticket builder"}
    assert elo["now"] == "the highest: phase 5, +600 (95 %: +560 to +640); the card hoarder +500, the ticket builder 0"


def test_the_elo_page_has_the_scale_as_a_table_player_by_rating(root):
    view = data.load(root)["views"]["elo"]
    assert [r["name"] for r in view["ladder"]] == ["phase 5", "card hoarder", "ticket builder", "phase 1"]
    assert view["ladder"][0] == {"name": "phase 5", "elo": 600.0, "lo": 560.0, "hi": 640.0, "games": 800}
    assert view["matches"] == 3 and [c["id"] for c in view["charts"]] == ["elo"]
    (root / "elo.json").unlink()  # no championship yet: no ratings
    bare = data.load(root)["views"]["elo"]
    assert bare["ladder"] == [] and bare["charts"] == []


def test_a_line_being_written_is_passed_over(root):
    log = root / "phase05" / "log.jsonl"
    log.write_text(log.read_text(encoding="utf-8") + '{"at": "2026-01-01T08:20:00", "event": "tra', encoding="utf-8")
    assert len(data.load(root)["views"]["5"]["charts"]) > 1
    assert data.wilson(50, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)


def test_the_server_serves_the_page_its_data_and_pictures(root):
    (root / "empty-run").mkdir()  # an earlier run, nothing in it yet
    (root / "phase05" / "snapshots").mkdir()
    (root / "phase05" / "snapshots" / "00000100.pt").write_bytes(b"")  # a network for Explain Skills
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler([("one", Run(root / "empty-run")), ("two", Run(root))]))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    get = lambda path: urllib.request.urlopen(base + path, timeout=10).read().decode()  # noqa: E731
    try:
        page = get("/")
        assert "<canvas" not in page and "drawPanel" in page  # canvases are made by the page's own script
        assert not re.search(r"""(src|href)=["']?(https?:)?//""", page)  # nothing loaded from elsewhere
        d = json.loads(get("/data?view=5"))  # the last run first
        assert [p["phase"] for p in d["phases"]] == [1, 5] and d["view"]["header"]["name"] == "Phase 5"
        assert d["runs"] == [{"key": "0", "name": "one"}, {"key": "1", "name": "two"}] and d["run"] == "1"
        assert json.loads(get("/data?run=0"))["phases"] == [] and json.loads(get("/data?run=1&view=5"))["run"] == "1"
        assert parse_runs(["First run=runs/one", "runs/two"]) == [("First run", Path("runs/one")), ("two", Path("runs/two"))]
        assert json.loads(get("/data"))["view"]["view"] == "curriculum"
        assert [r["name"] for r in json.loads(get("/data?view=elo"))["view"]["ladder"]][:2] == ["phase 5", "card hoarder"]
        d = json.loads(get("/data?view=explain"))
        assert d["pages"] == ["explain"] and d["view"] == {"view": "explain", "network": {"phase": 5, "step": 100}, "charts": []}
        plain = json.loads(get("/data?run=0&view=explain"))
        assert plain["pages"] == ["explain"] and plain["view"]["network"] == {"published": True},             "a run without a snapshot explains the published network"
        svg = get("/svg?view=5&chart=plateau&x=h&theme=dark&smooth=0.3")
        assert svg.startswith("<svg") and "prefers-color-scheme" not in svg
        for bad, code in (("/data?view=7", 404), ("/data?run=2", 404), ("/svg?view=5&chart=none", 404),
                          ("/svg?view=5&chart=plateau&x=q", 400)):
            with pytest.raises(urllib.error.HTTPError) as err:
                get(bad)
            assert err.value.code == code
    finally:
        httpd.shutdown()


def test_the_static_charts_need_nothing_from_elsewhere(root, tmp_path):
    written = export.write_all(root, tmp_path / "out")
    assert sorted(p.name for p in written) == ["curriculum-bots.svg", "curriculum-elo.svg", "phase01-built.svg", "phase05-plateau.svg",
                                               "phase05-vs-card-hoarder.svg"]
    for path in written:
        text = path.read_text(encoding="utf-8")
        ET.fromstring(text)  # well-formed
        assert "@media (prefers-color-scheme: dark)" in text
        assert "<script" not in text and "@import" not in text and "@font-face" not in text
        assert re.findall(r"https?://[^\s\"']+", text) == ["http://www.w3.org/2000/svg"]


def test_two_runs_are_drawn_in_the_same_charts(tmp_path, monkeypatch):
    for name, won, lines in (("small", 0.4, 3), ("large", 0.6, 400)):
        five = tmp_path / name / "phase05"
        five.mkdir(parents=True)
        write_lines(five / "log.jsonl", [{"at": at(0), "by": "trainer", "event": "start", "step": 0}]
                    + [train(k + 1, 10 * (k + 1), 10, league={f"card hoarder@{t}": pool(won) for t in (2, 3, 4, 5)}) for k in range(lines)])
        (tmp_path / name / "elo.json").write_text(json.dumps({"games": 400, "players": {
            "ticket builder": {"elo": 0, "lo": 0, "hi": 0}, "phase 5": {"elo": 1000 * won, "lo": 1000 * won - 20, "hi": 1000 * won + 20}}}))
    written = export.write_together([tmp_path / "small", tmp_path / "large"], ["small network", "large network"], tmp_path / "out")
    assert {p.name for p in written} == {"curriculum-elo.svg", "phase05-vs-card-hoarder.svg"}, "only the charts both runs have data for"
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert "small network" in text and "large network" in text and text.startswith("<svg")
    ten = tmp_path / "large" / "phase10"  # a phase only the second run has: drawn alone, in that run's colour
    ten.mkdir()
    write_lines(ten / "log.jsonl", [{"at": at(0), "by": "trainer", "event": "start", "step": 0}] + [train(k + 1, 10 * (k + 1), 10, league={f"phase 9@{t}": pool(0.3) for t in (2, 3, 4, 5)}) for k in range(3)])
    monkeypatch.setitem(export.TOGETHER, 10, (("vs-phase-9", 0),))
    export.write_together([tmp_path / "small", tmp_path / "large"], ["small network", "large network"], tmp_path / "more")
    alone = (tmp_path / "more" / "phase10-vs-phase-9.svg").read_text(encoding="utf-8")
    assert "large network" in alone and "small network" not in alone
    views = [data.load(tmp_path / n)["views"]["5"] for n in ("small", "large")]
    both, view = export.together([chart(v, "vs-card-hoarder") for v in views], views, ["a", "b"], 0)
    assert [len(s["points"]) for s in both["series"]] == [3, export.POINTS] and [s["color"] for s in both["series"]] == [0, 1]
    assert both["series"][1]["points"][0][3] == pytest.approx(60.0) and view["extent"]["s"] >= 400
