"""The phases' end rules and the championship's places."""
import json

import pytest


def write(run, name, lines):
    (run / name).write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")


def test_the_first_phase_ends_when_its_players_build_the_share_of_their_starting_tickets(tmp_path):
    from deepttr.curriculum import verdict

    end = {"rule": "built", "share": 0.975, "most_games": 1000}
    line = lambda step, done, failed, games=10: {"event": "train", "step": step, "g_games": games,  # noqa: E731
                                                 "g_player_completed_start": done, "g_player_failed_start": failed}
    write(tmp_path, "log.jsonl", [line(100, 90, 10)])
    assert verdict(tmp_path, end) == (None, {})
    write(tmp_path, "log.jsonl", [line(100, 90, 10), line(200, 98, 2)])
    assert verdict(tmp_path, end) == ("ended", {"built": 0.98, "step": 200})
    write(tmp_path, "log.jsonl", [line(100, 90, 10, games=600), line(200, 90, 10, games=600)])
    assert verdict(tmp_path, end)[0] == "failed", "short of the share after the most games it may play"


def test_a_phase_of_games_ends_at_the_first_measured_snapshot_past_them(tmp_path):
    from deepttr.curriculum import end_network, verdict

    cell = lambda step, games: {"step": step, "train_games": games, "opponent": "x", "players": 2, "move": "sample"}  # noqa: E731
    write(tmp_path, "measures.jsonl", [cell(0, 0), cell(2000, 900), cell(2000, 900), cell(4000, 1800)])
    end = {"rule": "games", "games": 1000}
    assert verdict(tmp_path, {**end, "games": 2000}) == (None, {})
    assert verdict(tmp_path, end) == ("ended", {"games": 1800, "step": 4000})
    (tmp_path / "snapshots").mkdir()
    for s in (0, 2000, 4000, 4287):
        (tmp_path / "snapshots" / f"{s:08d}.pt").write_bytes(b"")
    assert end_network(tmp_path, {"end": end}, verdict(tmp_path, end)[1]).name == "00004000.pt", "not the last, a stop's"


def test_the_championship_follows_the_ends_one_at_a_time(tmp_path, monkeypatch):
    from deepttr import curriculum

    class Job:
        def __init__(self, cmd):
            self.cmd, self.waited = cmd, False

        def wait(self):
            self.waited = True

    jobs = []
    monkeypatch.setattr(curriculum, "start", lambda cmd, out: jobs.append(Job(cmd)) or jobs[-1])

    def end(n):
        (tmp_path / f"phase{n:02d}").mkdir()
        (tmp_path / f"phase{n:02d}" / "end.pt").write_bytes(b"")

    assert curriculum.keep_ratings(tmp_path, "cuda:1", None, 0) == (None, 0), "no end, no championship"
    end(1), end(2)
    job, rated = curriculum.keep_ratings(tmp_path, "cuda:1", None, 0)
    assert rated == 2 and job.cmd[-4:] == ["deepttr.championship", str(tmp_path), "--device", "cuda:1"]
    assert curriculum.keep_ratings(tmp_path, "cuda:1", job, rated) == (job, 2), "nothing new to rate"
    (tmp_path / "phase03").mkdir()  # a phase under way
    assert curriculum.keep_ratings(tmp_path, None, job, rated) == (job, 2)
    (tmp_path / "phase03" / "end.pt").write_bytes(b"")
    later, rated = curriculum.keep_ratings(tmp_path, None, job, rated)
    assert job.waited and later is not job and rated == 3 and "--device" not in later.cmd, "the one before ends first"


def test_a_phase_of_steps_ends_at_its_steps_and_one_of_price_at_full_price(tmp_path):
    from deepttr.curriculum import steps_of, trained, verdict

    write(tmp_path, "log.jsonl", [{"event": "train", "step": 900}])
    assert verdict(tmp_path, {"rule": "steps", "steps": 1000})[0] is None
    write(tmp_path, "log.jsonl", [{"event": "train", "step": 900}, {"event": "end", "step": 950, "reason": "stop"}])
    assert verdict(tmp_path, {"rule": "steps", "steps": 1000})[0] is None, "a stop short of the steps is no end"
    write(tmp_path, "log.jsonl", [{"event": "train", "step": 900}, {"event": "end", "step": 1000, "reason": "steps"}])
    assert verdict(tmp_path, {"rule": "steps", "steps": 1000}) == ("ended", {"steps": 1000})
    write(tmp_path, "log.jsonl", [{"event": "start", "at": "2026-11-19T15:00:00"}, {"event": "end", "step": 200, "reason": "steps"}])
    assert trained(tmp_path)["steps"] == 200, "a phase too short for a training line counts the steps of its end"
    assert verdict(tmp_path, {"rule": "open"}) == (None, {}) and steps_of({"rule": "open"}) == 0, "an open phase trains until stopped"
    assert verdict(tmp_path, {"rule": "full_price"}) == (None, {})
    (tmp_path / "full_price.json").write_text('{"step": 28750}', encoding="utf-8")
    assert verdict(tmp_path, {"rule": "full_price"}) == ("ended", {"step": 28750})


def test_a_plateau_ends_the_phase_once_the_last_measures_rise_no_more_than_the_gain(tmp_path):
    from deepttr.curriculum import goals, verdict

    def snapshot(step, share):  # two opponents, both at the same share; a first-choice line is not counted
        return [{"step": step, "move": "sample", "games": 100, "first_places": int(100 * share), "opponent": o} for o in "ab"] + [
            {"step": step, "move": "first", "games": 100, "first_places": 0, "opponent": "a"}]

    rising = [0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54]
    write(tmp_path, "measures.jsonl", [x for i, s in enumerate(rising) for x in snapshot(i * 2000, s)])
    end = {"rule": "plateau", "n": 4, "gain": 1.0}
    assert verdict(tmp_path, end, cells=2) == (None, {}), "still rising 8 points"
    flat = rising + [0.53, 0.54, 0.53, 0.54]
    write(tmp_path, "measures.jsonl", [x for i, s in enumerate(flat) for x in snapshot(i * 2000, s)])
    assert verdict(tmp_path, end, cells=2) == (None, {}), "the last four 2.5 points above the four before"
    flat += [0.53, 0.55, 0.53, 0.54]
    write(tmp_path, "measures.jsonl", [x for i, s in enumerate(flat) for x in snapshot(i * 2000, s)])
    assert verdict(tmp_path, end, cells=2) == ("ended", {"goal": 53.75, "rise": 0.5, "checks": 14, "step": 26_000}), \
        "the first snapshot at which it holds, however late it is looked at"
    write(tmp_path, "measures.jsonl", [x for i, s in enumerate(flat) for x in snapshot(i * 2000, s)][:-3])
    assert len(goals(tmp_path, 2)) == 15, "a snapshot with one of its cells missing is not counted yet"
    with pytest.raises(ValueError):
        verdict(tmp_path, {"rule": "no such rule"})


def test_a_snapshot_a_stop_saved_off_the_grid_is_not_counted(tmp_path):
    from deepttr.curriculum import series

    write(tmp_path, "measures.jsonl", [{"step": s, "move": "sample", "games": 100, "first_places": f, "opponent": "a"}
                                       for s, f in ((0, 40), (2000, 42), (4000, 43), (5042, 30), (6000, 44))])
    assert [s for s, _ in series(tmp_path, "goal", 1)] == [0, 2000, 4000, 5042, 6000], "no config: no grid known"
    (tmp_path / "config.json").write_text('{"snapshot_steps": 2000}', encoding="utf-8")
    assert series(tmp_path, "goal", 1) == [(0, 40.0), (2000, 42.0), (4000, 43.0), (6000, 44.0)]


def test_a_plateau_of_ticket_points_waits_for_its_level(tmp_path):
    from deepttr.curriculum import steps_of, verdict

    def tickets(points, move="first"):
        return [{"step": 2000 * i, "move": move, "ticket_points_per_seat": p} for i, p in enumerate(points)]

    end = {"rule": "plateau", "measure": "tickets best", "reach": 50, "n": 5, "gain": 1.0}
    write(tmp_path, "tickets.jsonl", tickets([40.0, 41.0, 40.5, 41.0, 40.0, 40.5, 41.0, 40.0, 40.5, 41.0], "best")
          + tickets([90.0] * 10))
    assert verdict(tmp_path, end) == (None, {}), "level, but short of 50; the first choice is another measure"
    climb = [23.1, 46.9, 52.3, 61.5, 61.9, 64.6, 60.9, 60.5, 62.5, 65.6, 67.4, 70.0, 70.3]
    write(tmp_path, "tickets.jsonl", tickets(climb, "best"))
    assert verdict(tmp_path, end) == (None, {}), "past 50 and still rising 5.3 points"
    write(tmp_path, "tickets.jsonl", tickets(climb + [70.5, 71.0, 70.2, 70.8, 71.1, 70.6, 70.9, 71.0, 70.4, 71.2], "best"))
    assert verdict(tmp_path, end) == ("ended", {"ticket_points": 70.72, "rise": 0.88, "checks": 20, "step": 38_000, "top": 71.1}), \
        "the twentieth measure, no more than a point above the five before it, ends the phase"
    with pytest.raises(ValueError):
        verdict(tmp_path, {**end, "measure": "tickets argmax"})
    assert steps_of({"rule": "steps", "steps": 200}) == 200 and steps_of(end) == 0, "a resumed phase trains to its rule"
    write(tmp_path, "tickets.jsonl", tickets([37.8, 65.2, 68.4, 71.2, 71.9, 74.6, 72.2], "sample") + tickets([75.0] * 7))
    level = {"rule": "level", "measure": "tickets sample", "level": 72}
    assert verdict(tmp_path, level) == ("ended", {"ticket_points": 74.6, "level": 72.0, "checks": 6, "step": 10_000})
    assert verdict(tmp_path, {**level, "level": 80})[0] is None


def test_every_recipe_makes_a_phase_that_fits_together_on_the_ends_of_the_phases_before(tmp_path, monkeypatch):
    from deepttr import curriculum

    monkeypatch.setattr(curriculum, "measured_wins", lambda root, start, names, device: {(k, t): 0.5 for k in names for t in (2, 3, 4, 5)})
    steps = {}
    recipes = len(list(curriculum.RECIPES.glob("phase*.toml")))
    assert recipes >= curriculum.PHASES
    for n in range(1, recipes + 1):
        rec = curriculum.recipe(n)
        assert rec["phase"] == n and rec["name"] and len(rec["about"].split()) > 15
        cfg, chosen = curriculum.config_of(tmp_path, rec, (), None)
        assert cfg.init == (None if n == 1 else str(tmp_path / f"phase{n - 1:02d}" / "end.pt"))
        assert all(o.bot or o.player.endswith("end.pt") for o in cfg.league)
        if chosen:  # a championship phase: the opponents it places share out the table's total
            totals = curriculum.recipe(n)["places"]["totals"]
            placed = {o["name"] for o in rec["league"] if o["shares"] == "places"}
            assert set(chosen["shares"]) == placed and any(not o.bot and o.name in placed for o in cfg.league)
            for table, total in totals.items():
                assert abs(sum(o.shares[int(table)] for o in cfg.league if o.name in placed) - total) < 1e-3
        plan = curriculum.measure_plan(cfg, rec)
        assert plan["matches"][0]["tables"] == [2] and len(plan["matches"]) == (2 if cfg.league else 1)
        steps[n] = (cfg.steps, rec["end"]["rule"])
        (tmp_path / f"phase{n:02d}").mkdir()
        (tmp_path / f"phase{n:02d}" / "end.pt").write_bytes(b"")
    assert all(s == 0 and rule != "steps" for s, rule in steps.values()), "every phase ends by a rule on its measures"
    with pytest.raises(SystemExit):
        curriculum.config_of(tmp_path / "empty", curriculum.recipe(5), (), None)  # phase 4 has not ended there


def test_a_phase_ends_with_its_last_snapshot_or_at_full_price_with_that_steps(tmp_path):
    from deepttr.curriculum import end_network

    (tmp_path / "snapshots").mkdir()
    for step in (0, 2000, 12000):
        (tmp_path / "snapshots" / f"{step:08d}.pt").write_bytes(b"")
    assert end_network(tmp_path, {"end": {"rule": "steps"}}).name == "00012000.pt"
    assert end_network(tmp_path, {"end": {"rule": "plateau"}}, {"step": 2000}).name == "00002000.pt", "where the plateau held"
    (tmp_path / "full_price.json").write_text(json.dumps({"step": 2000, "end": str(tmp_path / "snapshots" / "00002000.pt")}),
                                              encoding="utf-8")
    assert end_network(tmp_path, {"end": {"rule": "full_price"}}).name == "00002000.pt"


def test_the_places_follow_one_minus_the_share_won_squared_within_each_table():
    from deepttr.curriculum import places

    wins = {("phase 5", 2): 0.75, ("phase 6", 2): 0.5, ("phase 6", 3): 0.2}
    shares = places(["phase 5", "phase 6", "phase 9"], wins, {2: 0.13, 3: 0.2})
    w2 = {"phase 5": 0.25 ** 2, "phase 6": 0.5 ** 2, "phase 9": 0.5 ** 2}  # phase 9 not met yet: even, 1/2
    assert shares["phase 5"][2] == round(0.13 * w2["phase 5"] / sum(w2.values()), 4)
    assert sum(s[3] for s in shares.values()) == pytest.approx(0.2, abs=1e-3)
    assert shares["phase 6"][3] > shares["phase 5"][3], "the network loses more to phase 6 at three: it meets it more"


def test_the_places_measure_plays_a_bot_as_a_network(engine, tmp_path, monkeypatch):
    import torch

    from deepttr import curriculum
    from deepttr import net as netmod
    from deepttr.net import DeepTTRNet, NetConfig

    torch.manual_seed(0)
    netmod.save(tmp_path / "start.pt", DeepTTRNet(engine.dims(), NetConfig(width=16, depth=1, heads=2)), step=0)
    monkeypatch.setattr(curriculum, "PLACES_GAMES", 10)
    wins = curriculum.measured_wins(tmp_path, tmp_path / "start.pt", {"card hoarder": "hoard", "phase 1": str(tmp_path / "start.pt")}, "cpu")
    assert set(wins) == {(k, t) for k in ("card hoarder", "phase 1") for t in (2, 3, 4, 5)}
    assert all(0 <= w <= 1 for w in wins.values())
