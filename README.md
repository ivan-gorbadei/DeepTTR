<h1 align="center">DeepTTR</h1>

<p align="center">A deep reinforcement learning agent for the board game Ticket to Ride</p>

<p align="center">
  <img src="docs/img/play.gif" width="880" alt="A game of three in the browser: the player claims Atlanta - Miami, then the two network seats claim a route and draw two face-up cards">
</p>

DeepTTR is a neural network that plays the board game Ticket to Ride: the base game on the full
USA map, by the official rules, at tables of two to five players. It was trained by deep
reinforcement learning, from its own games and without a single human one. It is a transformer
with 7.6 million parameters that sees only what a player in its seat sees, and no hand-written
strategy takes part in its play. Its policy alone picks a move in one forward pass. Against a
person, on a machine with a GPU, it also looks ahead: it plays its best candidate moves out to the
end of the game in sampled deals of the hidden cards, and gives up its first choice only for a
move the look-ahead has proved better.

Ticket to Ride is a game of hidden information and long plans. A player holds secret destination
tickets, collects cards for dozens of turns, and has to join the cities of several tickets into
one network of routes before the other players cut it. Earlier work on the full game ended at
scripted and search-based players. The strongest strategy it reports does not play that game at
all: it hoards cards, takes the longest routes and ignores its tickets. Learning agents were shown
only on reduced maps ([related work](docs/related-work.md)). The aim of this project was a
different level of play: a network that learns the whole game. A card hoarder now stands more than
700 Elo points below it.

Three ideas carry the training:

- A curriculum of skills. Training runs in nine phases. Each phase teaches one skill, starts from
  the network the previous phase ended with, and ends when its skill is measured as learned.
- A league and a championship. The network learns by proximal policy optimization against frozen
  opponents: scripted bots and its own earlier versions, the harder the more often. Every phase's
  end network is rated on one Elo scale.
- A limited Monte Carlo search. Candidate moves are played out to the end of the game in sampled
  hidden worlds. In training a move proved better than the network's own choice becomes a lesson
  for the policy, and the game goes on with it; at the table it is the move played.

## Contents

- [The network](#the-network)
- [Training](#training)
- [Results](#results)
- [Explain](#explain)
- [Play against it](#play-against-it)
- [Training charts](#training-charts)
- [Layout](#layout)
- [License and trademark](#license-and-trademark)

## The network

![The network: 209 tokens of seven kinds, six transformer layers whose attention is biased by the relations of the map, and the outputs read from the tokens they are about](docs/img/network.svg)

Every route, city, destination ticket and seat is a token, and so are the table, the face-up cards
and the last public moves. The board is built into the attention: each head learns a bias for
every kind of relation two tokens can have on the map, so each layer works on the graph of the
board and not on a flat list. Each output is read from the tokens it is about: the logit of a
claim comes from the token of its route, the logit of a ticket choice from the tokens of the
tickets.

| | |
|---|---|
| Input | 209 tokens: 100 routes, 36 cities, 30 tickets, 5 seats, the table, 5 face-up cards, the last 32 public events |
| Features per token | 36 a route, 8 a city, 5 a ticket, 40 a seat, 58 the table |
| Trunk | 6 transformer layers, width 256, 4 attention heads, MLP of 1,024 |
| The board in the attention | 16 relations between tokens, one learned bias per head and relation |
| Policy | 422 moves: 408 route claims, 5 face-up draws, the deck draw, the ticket draw, 7 ways to keep tickets |
| Other outputs | value and final score of every seat, a belief over who holds which ticket, five auxiliary forecasts, a critic |
| Parameters | 7,579,254 |
| A move | the first choice of the policy, one forward pass; on a GPU the play server adds the look-ahead |
| Hidden information | none in the input: the observation is what the seat sees, and a test checks that nothing else leaks into it |

[docs/architecture.md](docs/architecture.md) has the moves, the observation and every output in
full.

## Training

The reward for a ticket arrives dozens of turns after the choices that earn it. The first four
phases therefore teach the building blocks of the game one at a time, under scoring reduced to the
skill in question, and return the full rules step by step. From the fifth phase on the rules are
the official ones and the task is to win.

| Phase | Skill | How it is taught |
|---|---|---|
| 1 | Completing a ticket | Two players, only tickets score. The network imitates a scripted teacher that values a move by what it adds to the path of a ticket. |
| 2 | One network of routes for all tickets; which tickets to keep | The teacher now plans one path through the cities of all the tickets. The choice of tickets is learned from playouts of every option to the end of the game. |
| 3 | Every table size | No teacher from here on. The network plays itself at tables of two to five and imitates its own games that scored above the average of their table. |
| 4 | The full scoring | Route points are phased in from 0 to 100 %. At the end the rules are the official ones. |
| 5 | Beating the scripted bots | Proximal policy optimization with a learned critic, against a ticket builder, a card hoarder and the network of phase 4. |
| 6 | Scoring high | Against the card hoarder and the ends of phases 4 and 5, with a temporal-difference target for every move. |
| 7 | The championship | Against both bots and the ends of phases 5 and 6, each met the more often the harder it is. |
| 8 | Seeing further | Against the ends of phases 5 to 7, with the look-ahead teacher in games of its own at a table of two: lessons only from moves that the look-ahead has proved. |
| 9 | Playing the proven move | Against the ends of phases 5 to 8. The look-ahead works in the last third of a game at every table, and its game goes on with the move it proved. |

In the league every deal is played once from each seat, on the same cards and tickets, so the luck
of the deal cancels. The reward of a move is the margin of its seat over the strongest opponent at
the table, made zero-sum over the seats, with a bonus for the network's own points up to 160. From
the seventh phase on the share of games against an opponent follows (1 - w)², where w is the share
of games the network wins against it at that table size when the phase starts: it meets most the
opponents it loses to. Ratings come from duplicate matches fitted with a Bradley-Terry model
([docs/evaluation.md](docs/evaluation.md)).

In the last two phases a share of the games belongs to the look-ahead teacher. In them every
choice of tickets and up to a tenth of the other decisions are checked. The engine deals the
hidden cards and tickets again, consistently with everything the seat has seen, and plays the
network's first choice and its best alternatives out to the end of the game in eight such deals.
An alternative that comes out ahead is tried again on 24 fresh deals, and becomes a lesson only if
it is still better there: by ten points and two standard errors in phase 8, by seven points in
phase 9 (its recipe gives the thresholds of its first 72,827 steps). The lessons distil the
look-ahead into the policy. In phase 9 the look-ahead's game then
goes on with the proven move, so the network also learns to play the positions that move leads to.

This is a Monte Carlo search without a tree: the only branching is at the decision itself, and
every line below it is a whole game played by the policy. The second phase used an earlier,
simpler form of the same idea to learn which tickets to keep: 32 playouts of every choice, and the
choice that brought the most points from tickets became the lesson. No phase used a tree search.
Against a person the play server runs the same two-stage look-ahead, within eight seconds a move.

In all, training took 12.4 million games. The published network is phase 9 at step 380,000.

The recipes of the nine phases are in the repository, a file a phase. [Training
charts](#training-charts) shows how to run them and follow the run on a page of charts;
[docs/training.md](docs/training.md) has the charts of the run that made the published network.

## Results

Every phase's end network and the two bots on one Elo scale, from duplicate matches at a table of
two, 400 games a pair, everyone by its first choice; the ticket builder is the anchor at 0.

| Player | Elo | 95 % interval |
|---|---|---|
| Phase 9 (the published network) | +1234 | +1195 to +1273 |
| Phase 8 | +1126 | +1089 to +1163 |
| Phase 7 | +918 | +885 to +952 |
| Phase 6 | +797 | +765 to +829 |
| Phase 5 | +601 | +571 to +630 |
| Card hoarder | +522 | +493 to +550 |
| Phase 3 | +365 | +337 to +392 |
| Phase 2 | +347 | +319 to +374 |
| Phase 4 | +259 | +232 to +285 |
| Ticket builder | 0 | |
| Phase 1 | -278 | -314 to -243 |

Phases 2 to 4 learn under reduced scoring and phase 4 ends the moment route points are whole, so
their order on the official rules says little; from phase 5 on every phase is stronger than the
one before. Phase 9 wins 286 of 400 games against phase 8.

Against the bots at every table size, the network in one seat and the bot in all the others, 200
deals each played from every seat:

| Opponent | 2 players | 3 players | 4 players | 5 players |
|---|---|---|---|---|
| Card hoarder | 98.8 % | 98.3 % | 98.8 % | 97.9 % |
| Ticket builder | 100 % | 99.0 % | 99.0 % | 95.2 % |

The network learned the skills the phases were built to teach. Against the card hoarder at a table
of two it completes 3.1 of the 3.4 tickets it holds, draws new ones about once a game, and joins
its routes into one long trail: it ends with the longest trail in 98.5 % of games. It wins those
games by 127 points to 78: 80 points from routes, 37 from tickets and 10 for the longest trail.

Against people it plays at the level of a very strong human player.

## Explain

<p align="center">
  <img src="docs/img/explain.gif" width="880" alt="Explain Skills: the tickets the network prefers at the opening; New York - Seattle, Montreal - Vancouver and Santa Fe - Vancouver are ticked, and the board shows the routes the network builds with them">
</p>

Explain Skills reads the network's preferences from its own policy, with no match played. An
opening is dealt, the network is asked, and its probabilities are averaged over many deals. The
first list ranks every ticket by the chance that the network takes it as the third of an opening
offer rather than keeping only the other two. Tick one, two or three tickets: the second list
shows what the network chooses when another ticket comes with them, and with two or three ticked
it keeps exactly those at the opening and plays 128 games on against itself. The board then shows
the routes it builds for them, thicker the more often, and the table below the turn by which it
claims each. Every table size from two to five has its own view.

Explain Skills is a page of the chart server of [Training charts](#training-charts). Without a
training run of your own it explains the published network: in the folder of the clone, with the
environment of [Play against it](#play-against-it), run

```powershell
.venv\Scripts\python -m deepttr.charts runs/one
```

on Windows, or `.venv/bin/python -m deepttr.charts runs/one` on Linux and macOS, and open
http://127.0.0.1:8090/#explain. On a CPU the first ranking takes about a minute and the routes of
three tickets about two; `--prefs-device cuda` works them out on a GPU.

## Play against it

The surest test of its strength is to play it. You need Python 3.11 or newer and a
[Rust toolchain](https://rustup.rs); on Windows its installer also asks for the Visual Studio C++
build tools. No GPU is required: the network runs on a CUDA card if there is one, else on Apple's
MPS, else on the CPU.

On Windows, in PowerShell:

```powershell
git clone https://github.com/ivan-gorbadei/DeepTTR
cd DeepTTR
python -m venv .venv
.venv\Scripts\python -m pip install torch
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m deepttr.serve
```

On Linux or macOS, in a terminal:

```sh
git clone https://github.com/ivan-gorbadei/DeepTTR
cd DeepTTR
python3 -m venv .venv
.venv/bin/python -m pip install torch
.venv/bin/python -m pip install -e .
.venv/bin/python -m deepttr.serve
```

Then open http://127.0.0.1:8080/ in a browser. Every command runs the Python of the new
environment `.venv` by its path, so the environment never has to be activated. The server plays
the trained network that comes with the package (`python/deepttr/weights/deepttr.pt`). The line
`pip install -e .` compiles the engine and installs the package with all it needs; it takes a
minute or two.

On Windows the plain `pip install torch` gives a build for the CPU. With an NVIDIA card, use this
line in its place, with the index that [pytorch.org](https://pytorch.org/get-started/locally/)
gives for your driver:

```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
```

If the CPU build is installed already, add `--force-reinstall` to that line.

A game is for two to five players by the official rules: you choose how many before it starts,
and the network plays every other seat. Each of its moves is played out on the board in turn,
with a sound, and it sees what you would see in its seat and nothing else. Your tickets stand on
the map as pins, one colour a ticket. A bell and a banner announce the last round, your last turn,
and a network seat that is down to fewer than ten trains. With a GPU the network looks ahead
before every move, a second or two on a fast card. On a CPU it answers at once with its first
choice; `--look-worlds 8` turns the look-ahead on there for those who will wait.

With `--record games` the server keeps every finished game, with the player's consent. A recorded
game holds every move and replays exactly, so a series of games against people can be measured
afterwards.

To run the tests, install the package with `-e ".[test]"` in place of `-e .`, then run
`python -m pytest` with the same Python.

## Training charts

The nine phases of the training run in order with one command, in the folder of the clone and
with the environment of [Play against it](#play-against-it). A second command, in another window,
serves the charts of the run while it goes on and after it.

On Windows, in PowerShell:

```powershell
.venv\Scripts\python -m deepttr.curriculum runs/one
.venv\Scripts\python -m deepttr.charts runs/one
```

On Linux or macOS, in a terminal:

```sh
.venv/bin/python -m deepttr.curriculum runs/one
.venv/bin/python -m deepttr.charts runs/one
```

Then open http://127.0.0.1:8090/ in a browser. The page draws every phase's measures against the
training games, steps or hours: the skill the phase teaches, its wins against each opponent at each
table size, the scores and tickets at each table, how widely the policy spreads its moves, and what
the critic has learned by heart. It has smoothing, zoom, a crosshair across the charts, 95 %
intervals, a log scale, and each chart's numbers as CSV and its picture as PNG or SVG. It reads the
run's files again whenever they change, so it follows a run under way. Its Explain Skills page
explains the run's newest snapshot. For a run on another machine, start the page there with
`--host 0.0.0.0` and open it by that machine's address.

A phase trains on every CUDA card of the machine: on each a worker plays the games, and the first
also holds the trainer. Without one it trains on Apple's MPS or on the CPU, far more slowly. A file
`STOP` in the folder of the phase under way stops the run with its network saved, and the same
command goes on from there. The last phase has no end rule: it trains until such a file stops it.
`--check 200` trains every phase for 200 steps only, a test of the whole line.
`python -m deepttr.championship runs/one` rates the ends of the phases that have ended and the two
bots on one Elo scale; run again, it plays only the pairs it has not played yet. The command of the
phases runs it itself after each phase, beside the next one. The page shows the ratings on a page
of their own, Elo rating: the players in a table by rating. `python -m deepttr.charts.export
runs/one OUT` writes the charts as SVG files.

## Layout

```
engine/core/       the rules engine in Rust: map, state and rules, observation, bots, matches,
                   the look-ahead, self-play for training and the scripted teacher
engine/python/     the engine as a Python module, deepttr._engine
data/maps/usa/     the board: cities, routes, tickets, city coordinates
python/deepttr/    net.py (the network), look.py (the look-ahead), play.py (the duplicate match),
                   match.py, versus.py, elo.py (the rating scale), serve.py and web/ (the play
                   server), weights/ (the trained network), prefs.py (what Explain Skills reads),
                   train/ (the trainer and its self-play workers), recipes/ (the nine phases),
                   curriculum.py (the phases in order), measure.py (the measures of strength),
                   championship.py (the ratings of a run), charts/ (the page of a run's charts)
tests/             pytest; the engine's own tests run with cargo test -p deepttr-core in engine/
docs/              architecture.md, evaluation.md, related-work.md, training.md
```

[docs/architecture.md](docs/architecture.md) describes the moves, the observation and the network.
[docs/evaluation.md](docs/evaluation.md) describes the duplicate match, the baselines, the rating
scale and the rules as implemented. [docs/related-work.md](docs/related-work.md) lists earlier
Ticket to Ride agents.

## License and trademark

The code is under the [MIT License](LICENSE). [CITATION.cff](CITATION.cff) says how to cite it.

Ticket to Ride is a trademark of Days of Wonder, Inc. DeepTTR is an unofficial research project. It
is not affiliated with, endorsed or sponsored by the game's publisher, and it contains no artwork or
text of the published game. The board is stored as a graph; the map, the cards and the pieces on
the page are drawn for this project, the map from the cities' geographic coordinates with a
stylized relief.
