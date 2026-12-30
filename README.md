<h1 align="center">DeepTTR</h1>

<p align="center">A deep reinforcement learning agent for the board game Ticket to Ride</p>

<p align="center">
  <img src="docs/img/play.gif" width="880" alt="A game of three in the browser: the player claims Atlanta - Miami, then the two network seats claim a route and draw two face-up cards">
</p>

DeepTTR plays Ticket to Ride, the base game on the full USA map by the official rules, at tables of
two to five, and it beats people. Its author now loses to it almost every game. It has never seen
a human game: everything it knows comes from its own games, some twelve million of them.

For a computer this family game is hard. The cards and tickets in other hands are hidden, the
points for a ticket come dozens of turns after the choices that earn them, and any player can cut
the route you need. [Published work](docs/related-work.md) on the full game never got past a card
hoarder ([Õunmaa, 2022](https://theses.liacs.nl/pdf/2021-2022-OunmaaM.pdf)): a player that ignores
its tickets, hoards cards and buys the longest routes, and in that study still beat a tree search
and people. DeepTTR wins 98 % or more of its games against such a hoarder at every table size.

The project grew out of the papers I admire most: [AlphaGo](https://doi.org/10.1038/nature16961),
[AlphaZero](https://doi.org/10.1126/science.aar6404) and
[OpenAI Five](https://arxiv.org/abs/1912.06680). Large teams of researchers took machines to the
top of Go, chess and Dota 2, and I studied their work with admiration. DeepTTR is my attempt to
take the same road alone. Their recipes do not carry over as they are. AlphaGo started from 30
million positions of human games, and Ticket to Ride has no such record: the game is licensed to a
few platforms, and none of them releases its games. AlphaZero needs no human games, but its tree
search is made for games where nothing is hidden. OpenAI Five came closest, with hidden information
and self-play by proximal policy optimization, and it showed me what is realistic. The plan of
training I worked out myself:

1. Train in nine phases, each starting from the network the previous one ended with. The first
   four instil the basic skills: completing a ticket, joining all tickets into one network of
   routes and choosing which to keep, every table size, the full scoring. They learn from a
   scripted teacher, from playouts and from the network's own best games. From the fifth phase on
   the rules are the official ones, the task is to win, and the phases differ in their opponents
   and in how far the network looks ahead.
2. Put the network in a league: proximal policy optimization against scripted bots and its own
   earlier versions, meeting most often those it loses to, with every phase's end rated on one Elo
   scale.
3. Teach it to look ahead: candidate moves are played out to the end of the game in sampled deals
   of the hidden cards. A move proved better than the network's own choice becomes a lesson, and at
   the table it is the move played.

## Contents

- [Play against it](#play-against-it)
- [The network](#the-network)
- [Training](#training)
- [Results](#results)
- [Explain](#explain)
- [Run the training](#run-the-training)
- [Layout](#layout)
- [License and trademark](#license-and-trademark)

## Play against it

You need Python 3.11 or newer and a [Rust toolchain](https://rustup.rs); on Windows its installer
also asks for the Visual Studio C++ build tools. A GPU is not required.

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

Then open http://127.0.0.1:8080/ and choose how many players sit at the table; the network takes
every other seat. With `net-small` at the end of the last line it plays the small network.

With a GPU the network looks ahead before every move, for at most eight seconds; on a CPU it
answers at once with its first choice. On Windows the plain `pip install torch` gives a build for
the CPU. With an NVIDIA card, use this line in its place, with the index that
[pytorch.org](https://pytorch.org/get-started/locally/) gives for your driver, and add
`--force-reinstall` if the CPU build is installed already:

```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
```

## The network

The network was built in two sizes and both were trained from random weights by the same recipes.
The large one plays somewhat stronger: after phase 9 it stands 44 Elo points above the small one
and wins 59 % of their games at a table of two. It is the network the play server uses; the
small one comes with the package too.

| | Small network | Large network |
|---|---|---|
| Transformer layers | 6 | 12 |
| Width | 256 | 512 |
| Attention heads | 4 | 8 |
| MLP | 1,024 | 2,048 |
| Parameters | 7,579,254 | 48,883,898 |
| Games of training | 12.8 million | 12.1 million |
| Elo after phase 9 | +1182 | **+1226** |

![The network: 209 tokens of seven kinds, twelve transformer layers whose attention is biased by the relations of the map, and the outputs read from the tokens they are about](docs/img/network.svg)

Everything else is the same in both. Every route, city, destination ticket and seat is a token, and
so are the table, the face-up cards and the last public moves. The board is built into the
attention: each head learns a bias for every kind of relation two tokens can have on the map, so
each layer works on the graph of the board and not on a flat list. Each output is read from the
tokens it is about: the logit of a claim comes from the token of its route, the logit of a ticket
choice from the tokens of the tickets.

| | |
|---|---|
| Input | 209 tokens: 100 routes, 36 cities, 30 tickets, 5 seats, the table, 5 face-up cards, the last 32 public events |
| Features per token | 36 a route, 8 a city, 5 a ticket, 40 a seat, 58 the table |
| The board in the attention | 16 relations between tokens, one learned bias per head and relation |
| Policy | 422 moves: 408 route claims, 5 face-up draws, the deck draw, the ticket draw, 7 ways to keep tickets |
| Other outputs | value and final score of every seat, a belief over who holds which ticket, five auxiliary forecasts, a critic |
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

In phases 8 and 9 a share of the games belongs to the look-ahead teacher. In them every choice of
tickets and up to a tenth of the other decisions are checked. The engine deals the hidden cards and
tickets again, consistently with everything the seat has seen, and plays the network's first choice
and its best alternatives out to the end of the game in eight such deals. An alternative that comes
out ahead is tried again on 24 fresh deals, and becomes a lesson only if it is still better there:
by ten points and two standard errors in phase 8, by seven points in phase 9 (its recipe gives the
thresholds of its first 72,827 steps). The lessons distil the look-ahead into the policy. In phase 9
the look-ahead's game then goes on with the proven move, so the network also learns to play the
positions that move leads to.

This is a Monte Carlo search without a tree: the only branching is at the decision itself, and
every line below it is a whole game played by the policy. The second phase used an earlier,
simpler form of the same idea to learn which tickets to keep: 32 playouts of every choice, and the
choice that brought the most points from tickets became the lesson. No phase used a tree search.
Against a person the play server runs the same two-stage look-ahead, within eight seconds a move.

The large network then trained on in a tenth phase: 4.4 million more games against the ends of phases
6 to 9, with the look-ahead working through the whole game and not in its last third only. It
brought next to nothing. Its rating ended where phase 9 had left it, so the published network is that
of phase 9, and the measures of the tenth phase are in [Results](#more-of-the-same-stops-paying).

The recipes of the phases are in the repository, a file a phase.
[docs/training.md](docs/training.md) has the charts of both runs, phase by phase, side by side.

## Results

The ends of the phases of both networks and the two bots are on one Elo scale, from duplicate
matches at a table of two, 400 games a pair, everyone by its first choice. The ticket builder is
the anchor at 0, and the card hoarder stands at +517. The stronger network of each phase is in
bold.

| Phase | Small network | Large network | Advantage of the large network | Large network's wins in 400 games against the small one | Games, small | Games, large |
|---|---|---|---|---|---|---|
| 1 | **-286** | -364 | -78 | 158 | 0.69 M | 0.15 M |
| 2 | +360 | **+392** | +32 | 206 | 0.35 M | 0.23 M |
| 3 | +374 | **+411** | +36 | 226 | 0.15 M | 0.08 M |
| 4 | +290 | **+459** | +169 | 279 | 0.11 M | 0.12 M |
| 5 | **+599** | +583 | -16 | 187 | 2.01 M | 2.01 M |
| 6 | +765 | **+838** | +73 | 253 | 2.00 M | 2.00 M |
| 7 | +868 | **+990** | +121 | 287 | 2.00 M | 2.02 M |
| 8 | +1074 | **+1148** | +74 | 259 | 2.02 M | 2.00 M |
| 9 | +1182 | **+1226** | +44 | 239 | 3.44 M | 3.45 M |
| 10 | not run | +1227 | | | | 4.41 M |

![The rating of each phase's end, the small network and the large one](docs/img/training/curriculum-elo.svg)

The 95 % interval of a rating is 22 to 33 points to each side. Phases 1 to 3 end when their skill is
measured as learned, and the large network needed fewer games for each of them. Those phases and
phase 4 learn under reduced scoring, so their order on the official rules says little; from phase 5
to phase 9 every phase is stronger than the one before. After phase 5 the two networks are level;
from phase 6 on the large one leads.

The two networks after phase 9 at every table size: 200 deals, each played from every seat, the
large network in one seat and the small one in all the others. The utility is +1 for first place,
-1 for last and 0 between, so above zero the large network does better than the small ones at its
table.

| Table | Games | Large network first | Large network last | Mean score, large : small | Utility of the large network (95 % interval) |
|---|---|---|---|---|---|
| 2 players | 400 | 59.3 % | 40.8 % | 121.6 : 114.4 | +0.185 (+0.097 to +0.273) |
| 3 players | 600 | 38.7 % | 31.0 % | 124.3 : 121.0 | +0.076 (+0.017 to +0.135) |
| 4 players | 800 | 25.8 % | 24.9 % | 122.5 : 121.4 | +0.020 (-0.024 to +0.065) |
| 5 players | 1000 | 17.1 % | 17.4 % | 114.6 : 113.1 | +0.018 (-0.024 to +0.059) |

The large network is the stronger one at tables of two and three. At tables of four and five the
two finish level: the interval holds zero.

### More of the same stops paying

Phase 10 was the longest of all, 4.4 million games, and the rating stayed where it was: +1226 before
it, +1227 after it, each within 28 points. The look-ahead went on finding lessons and the network
went on learning them. What it gained shows in direct play on the same deals, 1,500 of them at every
table, each played from every seat:

| Table | Games | Phase 10 against phase 9: first places | Utility (95 % interval) | Phase 10 against the small network | Phase 9 against the small network |
|---|---|---|---|---|---|
| 2 players | 3000 | 55.1 % | +0.101 (+0.069 to +0.134) | +0.228 | +0.181 |
| 3 players | 4500 | 35.6 % | +0.065 (+0.044 to +0.086) | +0.138 | +0.095 |
| 4 players | 6000 | 25.4 % | +0.021 (+0.004 to +0.038) | +0.049 | +0.057 |
| 5 players | 7500 | 21.3 % | +0.030 (+0.015 to +0.044) | +0.040 | +0.030 |

It beats the network it started from by a little, and other opponents hardly more often than that
network did. During the training its share of first places rose from 26 to 29 % against the end of
phase 9 and only from 45 to 46 % against the end of phase 6. After some twelve million games this
network has little left to learn from this look-ahead.

### Against the bots

Against the bots, the network in one seat and the bot in all the others, 200 deals each played from
every seat. Both bots are scripted players written for this project, with no network in them. The
ticket builder plays for its tickets: it keeps the tightest set on offer and claims the routes on
their shortest paths. The card hoarder plays the strategy of HoardCards: it keeps the cheapest
tickets, never draws more, and claims the longest routes it can pay for. The share of games the
network wins:

| Opponent | Network | 2 players | 3 players | 4 players | 5 players |
|---|---|---|---|---|---|
| Card hoarder | large | 99.3 % | 99.8 % | 99.0 % | 98.1 % |
| | small | 98.5 % | 99.7 % | 97.9 % | 98.2 % |
| Ticket builder | large | 99.5 % | 98.8 % | 99.0 % | 96.2 % |
| | small | 100 % | 99.2 % | 99.1 % | 94.9 % |

The networks learned the skills the phases were built to teach. Against the card hoarder at a table
of two the large one completes 2.9 of the 3.1 tickets it holds, draws new ones three times in four
games on average, and joins its routes into one long trail: it ends with the longest trail in 98 %
of games. It wins those games by 125 points to 78: 80 points from routes, 35 from tickets and 10 for
the longest trail.

Against people it plays at a superhuman level.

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

Explain Skills is a page of the server of a run's measures, `deepttr.charts`
([Run the training](#run-the-training)). Without a training run of your own it explains the
published network: in the folder of the clone, with the
environment of [Play against it](#play-against-it), run

```powershell
.venv\Scripts\python -m deepttr.charts runs/one
```

on Windows, or `.venv/bin/python -m deepttr.charts runs/one` on Linux and macOS, and open
http://127.0.0.1:8090/#explain. On a fast CPU the first ranking takes about five minutes and the
routes of three tickets about ten; `--prefs-device cuda` works them out on a GPU.

## Run the training

The nine phases run in order with one command, in the folder of the clone and with the environment
of [Play against it](#play-against-it). The second command, in another window, serves the run's
measures in the browser at http://127.0.0.1:8090/, while the run goes on and after it.

```powershell
.venv\Scripts\python -m deepttr.curriculum runs/one
.venv\Scripts\python -m deepttr.charts runs/one
```

On Linux and macOS the same lines start with `.venv/bin/python`.

A phase trains on every CUDA card of the machine: on each a worker plays the games, and the first
also holds the trainer. Without one it trains on Apple's MPS or on the CPU, far more slowly. Without
more options the phases train the small network; `--width 512 --depth 12 --heads 8` trains the
large one, whose trainer holds about 52 GB of a card's memory. A file `STOP` in the folder of the
phase under way stops the run with its network saved, and the same command goes on from there.
`--check 200` trains every phase for 200 steps only, a test of the whole line. After each phase the
championship rates the ends of the phases so far and the two bots on one Elo scale, and the page
shows the ratings.

## Layout

```
engine/core/       the rules engine in Rust: map, state and rules, observation, bots, matches,
                   the look-ahead, self-play for training and the scripted teacher
engine/python/     the engine as a Python module, deepttr._engine
data/maps/usa/     the board: cities, routes, tickets, city coordinates
python/deepttr/    net.py (the network), look.py (the look-ahead), play.py (the duplicate match),
                   match.py, versus.py, elo.py (the rating scale), serve.py and web/ (the play
                   server), weights/ (the two networks), prefs.py (what Explain Skills reads),
                   train/ (the trainer and its self-play workers), recipes/ (the phases),
                   curriculum.py (the phases in order), measure.py (the measures of strength),
                   championship.py (the ratings of a run), charts/ (the page of a run's measures)
tests/             pytest; the engine's own tests run with cargo test -p deepttr-core in engine/
docs/              architecture.md, evaluation.md, related-work.md, training.md
```

To run the tests, install the package with `-e ".[test]"` in place of `-e .`, then run
`python -m pytest` with the same Python.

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
