# Evaluation

How strength is measured here, and what has been measured.

## The duplicate match

Ticket to Ride has a lot of luck in the deal: the starting tickets and cards decide many games
between players of similar strength. A duplicate match removes most of it.

A match sets contestant A against contestant B on a sequence of deals. A deal fixes the shuffled
train cards, the starting hands, the tickets dealt and who moves first. Each deal is played once
per seat: A takes each seat in turn and B holds all the others. At a table of two that is the same
deal twice with the seats swapped. At a table of four, A plays one seat against three copies of B,
four times.

The games of a deal also share everything random after the deal (the reshuffles of the discard
pile), so two identical contestants play the very same game in every seating.

A's utility of a game is `1 - 2 * rank / (players - 1)`: +1 for first place, -1 for last. Tied
places share the average rank, after the rules' tie-breaks. Averaged over the seatings of a deal the
utility is exactly 0 for equal contestants, whatever the deal.

The match reports A's mean utility over the deals with a 95 % interval (the deals are the
independent samples), the games A won (first place alone) and lost (last place alone), and the mean
scores.

A network plays its first choice, the legal move with the highest policy logit, with no search
(`--look a` gives side A the look-ahead of the play server instead). The
match is `deepttr.play.duplicate_match`, on the command line `python -m deepttr.match`. The engine
side is `engine/core/src/arena.rs`.

## The baselines

Three bots are built into the engine (`engine/core/src/bots.rs`). They read the full state, need no
network, and are the fixed opponents of every measurement.

`hoard` is a card hoarder. It keeps the fewest and cheapest tickets, never draws more, collects
cards until one of the longest routes still open can be paid for, claims it, and ends the game
early. The strategy is that of HoardCards in Õunmaa (2022), which won 85 of 100 four-player games
on the USA map against an MCTS player and two other scripted players. The bot is not that player:
HoardCards claims nothing for its first twenty rounds and then buys the longest routes left, and
this bot claims as soon as it can pay. Which of the two is stronger has not been measured.

`heuristic` is a ticket builder, this project's own baseline. It keeps the tickets that fit
together, claims routes on the shortest paths of its open tickets, and draws the colours those
paths need.

`random` plays uniformly random legal moves.

At a table of two the card hoarder beats the ticket builder 388 to 12 over 200 deals, with mean
scores of 95.9 and 46.1. Giving up tickets and racing for six-train routes is a strong plan
against a player who only builds.

## Results

Both networks at the end of phase 9 against the baselines: 200 deals per row, seed 1, first choice,
bfloat16 on a CUDA card. A win is a game the network finished first alone. At tables of three and
more it holds one seat and the bot all the others, so an even result would be 33 %, 25 % and 20 %.
Intervals are cut at 1, the highest utility there is.

The large network (`net`):

| Opponent | Table | Games | Won by the network | Mean duplicate utility (95 % interval) | Mean score, network : opponent |
|---|---|---|---|---|---|
| Card hoarder | 2 | 400 | 397 (99.3 %) | 0.985 (0.968, 1.000) | 124.7 : 77.9 |
| Card hoarder | 3 | 600 | 599 (99.8 %) | 0.998 (0.995, 1.000) | 130.6 : 74.1 |
| Card hoarder | 4 | 800 | 792 (99.0 %) | 0.988 (0.978, 0.997) | 125.1 : 70.4 |
| Card hoarder | 5 | 1000 | 981 (98.1 %) | 0.979 (0.967, 0.990) | 118.5 : 64.2 |
| Ticket builder | 2 | 400 | 398 (99.5 %) | 0.990 (0.976, 1.000) | 136.9 : 50.6 |
| Ticket builder | 3 | 600 | 593 (98.8 %) | 0.983 (0.970, 0.996) | 133.5 : 52.7 |
| Ticket builder | 4 | 800 | 792 (99.0 %) | 0.990 (0.982, 0.998) | 139.7 : 56.2 |
| Ticket builder | 5 | 1000 | 962 (96.2 %) | 0.968 (0.956, 0.979) | 128.1 : 52.5 |
| Random | 2 | 400 | 400 (100 %) | 1.000 (1.000, 1.000) | 127.9 : -43.0 |

The small network (`net-small`):

| Opponent | Table | Games | Won by the network | Mean duplicate utility (95 % interval) | Mean score, network : opponent |
|---|---|---|---|---|---|
| Card hoarder | 2 | 400 | 394 (98.5 %) | 0.970 (0.946, 0.994) | 127.7 : 78.1 |
| Card hoarder | 3 | 600 | 598 (99.7 %) | 0.995 (0.988, 1.000) | 130.2 : 73.8 |
| Card hoarder | 4 | 800 | 783 (97.9 %) | 0.971 (0.956, 0.986) | 125.2 : 70.5 |
| Card hoarder | 5 | 1000 | 982 (98.2 %) | 0.975 (0.963, 0.987) | 118.8 : 64.2 |
| Ticket builder | 2 | 400 | 400 (100 %) | 1.000 (1.000, 1.000) | 142.6 : 50.8 |
| Ticket builder | 3 | 600 | 595 (99.2 %) | 0.990 (0.981, 0.999) | 138.4 : 54.7 |
| Ticket builder | 4 | 800 | 793 (99.1 %) | 0.992 (0.985, 0.998) | 141.7 : 58.9 |
| Ticket builder | 5 | 1000 | 949 (94.9 %) | 0.959 (0.947, 0.972) | 126.4 : 53.4 |
| Random | 2 | 400 | 400 (100 %) | 1.000 (1.000, 1.000) | 132.1 : -42.7 |

Against each other, the large network in one seat and the small one in all the others:

| Table | Games | First alone | Last alone | Mean duplicate utility (95 % interval) | Mean score, large : small |
|---|---|---|---|---|---|
| 2 | 400 | 237 (59.3 %) | 163 (40.8 %) | 0.185 (0.097, 0.273) | 121.6 : 114.4 |
| 3 | 600 | 232 (38.7 %) | 186 (31.0 %) | 0.076 (0.017, 0.135) | 124.3 : 121.0 |
| 4 | 800 | 206 (25.8 %) | 199 (24.9 %) | 0.020 (-0.024, 0.065) | 122.5 : 121.4 |
| 5 | 1000 | 171 (17.1 %) | 174 (17.4 %) | 0.018 (-0.024, 0.059) | 114.6 : 113.1 |

The large network is the better player at tables of two and three. At four and five the interval
holds zero. At five it finishes first less often than one time in five, and last less often too.

How the two networks play, from the same 400 games against the card hoarder at a table of two
(`python -m deepttr.versus`), as means per game:

| | Large network | Small network | Card hoarder, against the large one |
|---|---|---|---|
| Final score | 124.7 | 127.7 | 77.9 |
| Route points | 80.1 | 79.8 | 96.8 |
| Ticket points | 34.8 | 38.1 | -19.2 |
| Tickets held at the end | 3.09 | 3.39 | 2.00 |
| Tickets completed | 2.88 | 3.17 | 0.00 |
| Ticket draws after the start | 0.75 | 0.99 | 0 |
| Holds the longest trail | 98.0 % of games | 97.3 % | 2.5 % |
| Routes claimed | 12.0 | 12.0 | 6.9 |
| of them six trains long | 2.4 | 2.4 | 6.1 |

The card hoarder scores more for its routes and loses on tickets: it completes none and pays for
the two it must keep. The networks complete nearly every ticket they hold and join their routes into
the longest trail in almost every game. The large one draws fewer tickets against this opponent and
wins a little more often with a few points less.

The large network trained on in a tenth phase, and its end against the end of phase 9, the published
network, on fresh deals (seed 21, 1,500 deals a table):

| Table | Games | First alone | Last alone | Mean duplicate utility (95 % interval) | Mean score, phase 10 : phase 9 |
|---|---|---|---|---|---|
| 2 | 3000 | 55.1 % | 44.9 % | 0.101 (0.069, 0.134) | 122.4 : 117.4 |
| 3 | 4500 | 35.6 % | 29.1 % | 0.065 (0.044, 0.086) | 126.0 : 122.6 |
| 4 | 6000 | 25.4 % | 23.4 % | 0.021 (0.004, 0.038) | 123.2 : 121.9 |
| 5 | 7500 | 21.3 % | 19.1 % | 0.030 (0.015, 0.044) | 114.0 : 112.8 |

The edge is there at every table and it is small. On the rating scale, where phase 10 meets the ends
before it and both bots, it does not show.

## The rating scale

Matches between many players are put on one scale by a Bradley-Terry model (`deepttr.elo`):
`P(a beats b) = 1 / (1 + 10^((R_b - R_a) / 400))`, with a game neither side won counted as half a
win. One player is the anchor at 0. Every other player has two virtual draws against the anchor, so
that a one-sided record still gives a finite estimate. The 95 % intervals come from the curvature
of the likelihood at its maximum.

```sh
python -m deepttr.match hoard heuristic --append games.jsonl
python -m deepttr.match net hoard --append games.jsonl
python -m deepttr.elo games.jsonl --anchor heuristic
```

A scale mixes only matches at one table size (`--players`, two by default).

The ratings in the [README](../README.md#results) come from 146 matches of 400 games. Within each run
every phase's end met every other and the two bots. Between the runs, the end of a phase met the ends
of the same phase and of the phases next to it. The end of the large network's phase 10 met the nine
ends before it, the two bots and the end of the small network's phase 9.

## Reproducing

```sh
python -m deepttr.match net hoard --deals 200 --players 2 --seed 1
python -m deepttr.match net net-small --deals 200 --players 2 --seed 1
python -m deepttr.versus net hoard --deals 200 --players 2 --seed 1
```

The deals depend only on `--seed` and `--first-deal`. The bots are deterministic given the deal,
and the engine uses no floating-point operation whose result depends on the platform, so a match
between bots gives the same games everywhere; the tests pin a few of them.

A network adds the device's arithmetic. On one device a match is exactly repeatable. Between float32
and bfloat16 the small network's move differed in 0.26 % of 3,044 recorded positions, which shifts a
result by a fraction of its interval. `--no-amp` runs float32 on any device.

## The rules as implemented

The engine plays the base game on the USA map (36 cities, 100 routes, 30 destination tickets) for
two to five players.

- 45 trains each; 110 train cards (12 of each of eight colours, 14 locomotives); four cards dealt;
  five face up.
- A turn is one of: claim a route; take two train cards; draw three tickets and keep at least one.
  A face-up locomotive is a whole turn and cannot be the second card. Three locomotives face up
  replace the whole row.
- At the start each player is dealt three tickets and keeps at least two. Tickets not kept go to
  the bottom of the ticket deck.
- A grey route takes cards of any one colour; locomotives are wild. Both tracks of a double route
  are open at tables of four and five, one only at tables of two and three, and no player takes
  both.
- When a player is left with two trains or fewer, every player, that one included, has one more
  turn.
- Routes score 1, 2, 4, 7, 10, 15 points for lengths 1 to 6. A completed ticket adds its points, a
  failed one subtracts them. The longest continuous trail scores 10, to each player who has it.
- Ties are broken by completed tickets, then by the longest trail.
- When both the deck and the discard pile are empty, a face-up card taken is not replaced, and its
  place stays empty for the rest of the game, even after the discard pile fills again. The published
  rules refill the row as soon as there are cards again. It happens in games where every player
  holds many cards at once, most often at tables of four and five.

Published editions and digital versions of the game differ in details, the number of starting
tickets for one. Scores from two engines can be compared only after their rules have been.

The engine can also play variants used as a training curriculum: routes that score nothing or a
share of their points, no longest-trail bonus, a failed ticket scored by the share of its shortest
path that was built, fewer trains. A variant has to be asked for (`rules=` in the Python API).
Every number in this document is by the rules above.
