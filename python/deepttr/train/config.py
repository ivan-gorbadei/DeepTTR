"""What a phase of training sets.

`TrainConfig` holds the settings that differ between the phases; what every phase that uses a
mechanism shares is a constant of the module that implements it. `Opponent` is a player of the
league. A run directory keeps its configuration as `config.json` (`TrainConfig.save`, `load`).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

BOTS = ("heuristic", "hoard")
METHODS = ("teacher", "imitate", "ppo")
TABLES = (2, 3, 4, 5)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]*")
RESERVED = ("self", "look")


@dataclass
class Opponent:
    """A player of the league: a bot of the engine (`hoard`, `heuristic`) or a frozen network (the
    path of a checkpoint), with its share of a worker's games at each table size (a size it does
    not name: none). `name` (letters, digits, spaces, '-', '_') names the opponent's lines in the
    log, `<name>@<table>`, and its shards."""

    name: str
    player: str
    shares: dict[int, float]

    @property
    def bot(self) -> bool:
        return self.player in BOTS


@dataclass
class TrainConfig:
    """A phase of training. The defaults are those of the policy-gradient phases with every
    optional mechanism off."""

    # the network the phase starts from, a checkpoint; None: random weights
    init: str | None = None
    # a network of random weights: its width, its layers and its attention heads; 0: `NetConfig`'s
    width: int = 0
    depth: int = 0
    heads: int = 0
    # the phase's training steps; 0: until the run directory holds a file STOP
    steps: int = 0

    # the games
    rules: dict = field(default_factory=dict)  # the settings that differ from the official rules (`_engine.Game`)
    tables: tuple[int, ...] = TABLES  # self-play's table sizes, each as often
    games: int = 1024  # the games a worker plays at once
    # how the policy learns: "teacher" - the scripted teacher's policy at every decision; "imitate" -
    # the moves of its own games, weighted by how far the player's score was above the usual at its
    # table size; "ppo" - PPO on each move's reward, in a league of opponents on duplicate deals
    method: str = "ppo"
    # with the teacher: a building lesson follows one joint plan for all the open tickets, and every
    # choice of tickets is played out from each of its options, the best option being the lesson
    ticket_playouts: bool = False
    league: tuple[Opponent, ...] = ()  # the opponents of the policy-gradient phases
    # the league's networks play their best move (`arena.best_choice`), not their first choice
    frozen_best: bool = False
    # the league's networks' shares of the games follow the phase's own measures of them
    # (`train.places`), each table keeping the league's total there
    places_follow: bool = False
    # the look-ahead teacher: a share of the learner's decisions and every choice of tickets are
    # played out, and a move that proves better than the first choice becomes a lesson
    lookahead: bool = False
    look_tables: tuple[int, ...] = ()  # the tables of the look-ahead's games; none: the run's tables
    look_points: float = 3.0  # the lead in points over the first choice a move keeps in the check to be a lesson
    look_z: float = 2.0  # and the standard errors the lead must have there (the engine's `look_z`); 0: the points alone
    # a move the check proved is played once more against the first choice, in this many further fresh worlds
    # (the engine's `look_confirm`), and is a lesson only if it still leads there by `look_confirm_points`
    # on average; 0: the check is enough
    look_confirm: int = 0
    look_confirm_points: float = 0.0
    # the look-ahead's game goes on with the move its check proved better (the engine's `play_proven`):
    # not the network's own move, neither its policy nor its critic learns from it (`forced` 1); the
    # moves after it they do
    play_proven: bool = False
    # the look-ahead looks at a decision only once some seat holds fewer trains than this (the engine's
    # `look_trains_below`): 25 of 45, the last third of a game; 0 at any moment
    look_trains_below: int = 0
    # the look-ahead looks at a decision other than a choice of tickets only once some route on the board
    # is claimed, by any seat, and at every choice of tickets from the opening on (the engine's
    # `look_after_claim`); not with look_trains_below
    look_after_claim: bool = False

    # the network and its training
    outcome_heads: str = "tokens"  # what the value, score and critic heads read: "global" or "tokens"
    window: int = 100_000  # the newest positions trained on
    ratio: float = 2.0  # training samples per new position
    lesson_reuse: float = 8.0  # training samples per new lesson, from the lessons' own store
    lr: float = 5e-5
    trail_weight: float = 0.1  # the weight of the longest trail's forecast in the loss
    critic: bool = False  # the critic head learns each game's reward and is PPO's baseline
    td: bool = False  # PPO's target is the TD(lambda) return over the critic's forecasts
    # PPO's expectation of a move is the critic's forecast when the move was played, not its
    # forecast now, which has learned the results of the games it trains on (`losses.played_baseline`)
    played_baseline: bool = False
    critic_td: bool = False  # the critic learns the lambda-return of `losses.CRITIC_LAMBDA`, not the game's result
    # every 25th deal of every pool's games is held out (`replay.held_deals`): the critic is measured
    # on them and on the games it trains on, and its loss's weight follows the gap
    # (`losses.adapt_critic_weight`)
    critic_brake: bool = False
    bonus: bool = False  # the reward's bonus for the network's own points (`losses.reward`)
    # the route price rises by `price_step` every `price_steps` steps from the rules' price; the
    # network of the step it becomes whole ends the phase
    price_step: float = 0.0
    price_steps: int = 0
    save_every: int = 50  # steps between two networks for the workers
    snapshot_steps: int = 2000  # steps between two snapshots

    # where it runs, not part of a phase: devices (none: every CUDA card, else Apple's MPS, else the
    # CPU; one self-play worker each, the trainer on the first), the engine's threads a pool (0:
    # `worker.THREADS`, or the cores if fewer), `torch.compile` (None: on a CUDA card with Triton)
    devices: tuple[str, ...] = ()
    threads: int = 0
    compile: bool | None = None

    def check(self) -> TrainConfig:
        """Itself, if its settings fit together; else ValueError."""
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"TrainConfig: {what}")

        need(self.method in METHODS, f"method one of {METHODS}, not {self.method!r}")
        need(min(self.width, self.depth, self.heads) >= 0, "width, depth and heads of 0 or more")
        need(not (self.width or self.depth or self.heads) or not self.init,
             "width, depth and heads only for a network of random weights (no init)")
        need(not (self.width and self.heads) or self.width % self.heads == 0, "a width the heads divide")
        need(self.tables and set(self.tables) <= set(TABLES), f"tables among {TABLES}")
        need(self.outcome_heads in ("global", "tokens"), "outcome_heads 'global' or 'tokens'")
        need(self.steps >= 0 and self.games >= 2 and self.window > 0 and self.ratio > 0 and self.lr > 0 and self.lesson_reuse > 0,
             "positive sizes")
        need(self.save_every > 0 and self.snapshot_steps > 0, "positive step counts")
        need(not self.ticket_playouts or self.method == "teacher", "ticket_playouts with the teacher")
        ppo = self.method == "ppo"
        for name, on in (("league", bool(self.league)), ("critic", self.critic), ("bonus", self.bonus), ("lookahead", self.lookahead)):
            need(not on or ppo, f"{name} with method 'ppo'")
        need(not self.td or self.critic, "td with the critic")
        for name, on in (("played_baseline", self.played_baseline), ("critic_td", self.critic_td), ("critic_brake", self.critic_brake)):
            need(not on or self.critic, f"{name} with the critic")
        need(not self.look_tables or (self.lookahead and set(self.look_tables) <= set(self.tables)),
             "look_tables with the look-ahead, among the run's tables")
        need(not self.play_proven or self.lookahead, "play_proven with the look-ahead")
        need(0 <= self.look_trains_below <= 45 and (not self.look_trains_below or self.lookahead),
             "look_trains_below: 0 to 45, with the look-ahead")
        need(not self.look_after_claim or (self.lookahead and not self.look_trains_below),
             "look_after_claim with the look-ahead, not with look_trains_below")
        need(self.look_points > 0, "look_points above 0")
        need(self.look_z >= 0, "look_z of 0 or more")
        need(self.look_confirm == 0 or (self.lookahead and self.look_confirm >= 2), "look_confirm: 0, or 2 or more with the look-ahead")
        need(self.look_confirm_points >= 0 and (self.look_confirm or not self.look_confirm_points),
             "look_confirm_points of 0 or more, with look_confirm")
        need(not self.frozen_best or any(not o.bot for o in self.league), "frozen_best with a network in the league")
        need(not self.places_follow or any(not o.bot for o in self.league), "places_follow with a network in the league")
        need((self.price_step > 0) == (self.price_steps > 0), "price_step and price_steps together")
        need(not self.price_steps or float(self.rules.get("route_price", 1.0)) < 1.0, "a price ramp from a route_price below 1")
        spelt = {o.name.replace(" ", "-").lower() for o in self.league}
        need(len(spelt) == len(self.league), "the league's names differ, also with '-' for a space and in any case")
        for o in self.league:
            need(bool(NAME.fullmatch(o.name)) and o.name == o.name.strip() and o.name not in RESERVED,
                 f"an opponent's name of letters, digits, spaces, '-' and '_', not {o.name!r}")
            need(set(o.shares) <= set(self.tables) and all(s >= 0 for s in o.shares.values()),
                 f"{o.name}: shares at the run's tables")
        for n in self.tables:
            need(sum(o.shares.get(n, 0.0) for o in self.league) < 1.0, f"the league's shares at a table of {n} below 1")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"TrainConfig: unknown settings {sorted(unknown)}")
        d = dict(d)
        if "league" in d:
            d["league"] = tuple(o if isinstance(o, Opponent) else
                                Opponent(o["name"], o["player"], {int(k): float(v) for k, v in o["shares"].items()})
                                for o in d["league"])
        for k in ("tables", "devices", "look_tables"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> TrainConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
