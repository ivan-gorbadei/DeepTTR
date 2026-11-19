"""A phase's configuration: its JSON round trip, and the settings that do not fit together."""
import json

import pytest

from deepttr.train.config import Opponent, TrainConfig

LEAGUE = (Opponent("card hoarder", "hoard", {2: 0.005, 3: 0.005}), Opponent("phase 5", "runs/five/latest.pt", {2: 0.1, 5: 0.3}))


def test_a_config_round_trips_through_json(tmp_path):
    cfg = TrainConfig(init="a.pt", steps=900, league=LEAGUE, critic=True, td=True, bonus=True, places_follow=True, lookahead=True,
                      look_tables=(2,), play_proven=True, devices=("cuda:0", "cuda:1"))
    cfg.check().save(tmp_path / "config.json")
    text = json.loads((tmp_path / "config.json").read_text())
    assert text["league"][1] == {"name": "phase 5", "player": "runs/five/latest.pt", "shares": {"2": 0.1, "5": 0.3}}
    again = TrainConfig.load(tmp_path / "config.json")
    assert again == cfg and again.league[0].bot and not again.league[1].bot
    assert TrainConfig.from_dict({}) == TrainConfig()
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"ppo_clip": 0.2})


@pytest.mark.parametrize("settings", [
    {"method": "search"},
    {"outcome_heads": "seats"},
    {"games": 1},
    {"save_every": 0},
    {"td": True},
    {"method": "teacher", "critic": True},
    {"method": "imitate", "ticket_playouts": True},
    {"method": "teacher", "league": LEAGUE},
    {"method": "teacher", "bonus": True},
    {"method": "imitate", "lookahead": True},
    {"played_baseline": True},
    {"critic_td": True},
    {"critic_brake": True},
    {"places_follow": True},
    {"lookahead": True, "look_points": 0.0},
    {"price_step": 0.2},
    {"price_step": 0.2, "price_steps": 100},
    {"tables": (2, 6)},
    {"league": (Opponent("look", "hoard", {2: 0.1}),)},
    {"league": (Opponent("self", "x.pt", {2: 0.1}),)},
    {"league": (Opponent("phase@5", "x.pt", {2: 0.1}),)},
    {"league": (Opponent("phase 5", "a.pt", {2: 0.1}), Opponent("Phase-5", "b.pt", {2: 0.1}))},
    {"league": (Opponent("a", "hoard", {2: 0.6}), Opponent("b", "x.pt", {2: 0.4}))},
    {"tables": (2, 3), "league": (Opponent("a", "x.pt", {4: 0.1}),)},
    {"frozen_best": True, "league": LEAGUE[:1]},
])
def test_settings_that_do_not_fit_together(settings):
    with pytest.raises(ValueError):
        TrainConfig(**settings).check()


def test_the_phases_kinds_of_settings_fit():
    TrainConfig(method="teacher", ticket_playouts=True, tables=(2,), outcome_heads="global", trail_weight=0.0).check()
    TrainConfig(method="imitate", rules={"route_price": 0.0}, price_step=0.2, price_steps=5750).check()
    TrainConfig(league=LEAGUE, critic=True, td=True, bonus=True).check()
    TrainConfig(league=LEAGUE, critic=True, td=True, played_baseline=True, critic_td=True, critic_brake=True, bonus=True,
                frozen_best=True).check()
    TrainConfig(league=LEAGUE, critic=True, td=True, played_baseline=True, critic_td=True, critic_brake=True, bonus=True,
                places_follow=True).check()
    TrainConfig(league=LEAGUE, critic=True, td=True, bonus=True, places_follow=True, lookahead=True, look_tables=(2,),
                look_points=10.0, lesson_reuse=32.0).check()
    TrainConfig(league=LEAGUE, critic=True, td=True, bonus=True, places_follow=True, lookahead=True, look_points=7.0, look_z=0.0,
                play_proven=True, look_trains_below=25, lesson_reuse=32.0).check()


def test_the_look_ahead_may_keep_to_some_of_the_tables():
    cfg = TrainConfig(lookahead=True, look_tables=(2,)).check()
    assert TrainConfig.from_dict(cfg.to_dict()).look_tables == (2,)
    for bad in (dict(look_tables=(2,)), dict(lookahead=True, look_tables=(6,))):
        with pytest.raises(ValueError):
            TrainConfig(**bad).check()

