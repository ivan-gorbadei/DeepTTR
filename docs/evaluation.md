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

The network against the baselines: 200 deals per row, seed 1, first choice, bfloat16 on a CUDA
card. A win is a game the network finished first alone. At tables of three and more it holds one
seat and the bot all the others, so an even result would be 33 %, 25 % and 20 %. Intervals are cut
at 1, the highest utility there is.

| Opponent | Table | Games | Won by the network | Mean duplicate utility (95 % interval) | Mean score, network : opponent |
|---|---|---|---|---|---|
| Card hoarder | 2 | 400 | 395 (98.8 %) | 0.975 (0.953, 0.997) | 126.7 : 77.6 |
| Card hoarder | 3 | 600 | 590 (98.3 %) | 0.977 (0.962, 0.992) | 129.5 : 74.5 |
| Card hoarder | 4 | 800 | 790 (98.8 %) | 0.982 (0.970, 0.993) | 124.3 : 70.4 |
| Card hoarder | 5 | 1000 | 979 (97.9 %) | 0.972 (0.959, 0.985) | 118.4 : 64.0 |
| Ticket builder | 2 | 400 | 400 (100 %) | 1.000 (1.000, 1.000) | 143.6 : 48.6 |
| Ticket builder | 3 | 600 | 594 (99.0 %) | 0.988 (0.979, 0.998) | 139.2 : 54.9 |
| Ticket builder | 4 | 800 | 792 (99.0 %) | 0.991 (0.984, 0.998) | 141.6 : 59.1 |
| Ticket builder | 5 | 1000 | 952 (95.2 %) | 0.955 (0.940, 0.970) | 125.9 : 53.9 |
| Random | 2 | 400 | 400 (100 %) | 1.000 (1.000, 1.000) | 131.6 : -43.8 |

How the two sides play, from the same 400 games against the card hoarder at a table of two
(`python -m deepttr.versus`), as means per game:

| | Network | Card hoarder |
|---|---|---|
| Final score | 126.7 | 77.6 |
| Route points | 79.8 | 96.7 |
| Ticket points | 37.0 | -19.2 |
| Tickets held at the end | 3.38 | 2.00 |
| Tickets completed | 3.11 | 0.00 |
| Ticket draws after the start | 0.97 | 0 |
| Holds the longest trail | 98.5 % of games | 1.5 % |
| Routes claimed | 12.1 | 6.9 |
| of them six trains long | 2.4 | 6.1 |

The card hoarder scores more for its routes and loses on tickets: it completes none and pays for
the two it must keep. The network draws tickets about once a game, completes nearly every ticket it
holds, and joins its routes into the longest trail in almost every game.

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

## Reproducing

```sh
python -m deepttr.match net hoard --deals 200 --players 2 --seed 1
python -m deepttr.versus net hoard --deals 200 --players 2 --seed 1
```

The deals depend only on `--seed` and `--first-deal`. The bots are deterministic given the deal,
and the engine uses no floating-point operation whose result depends on the platform, so a match
between bots gives the same games everywhere; the tests pin a few of them.

A network adds the device's arithmetic. On one device a match is exactly repeatable. Between
float32 and bfloat16 the move differed in 0.26 % of 3,044 recorded positions, which shifts a result
by a fraction of its interval. `--no-amp` runs float32 on any device.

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
