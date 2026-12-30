# Training

Two networks were trained, a small one and a large one, each from random weights by the same nine
phases. The large one then trained on in a tenth, which brought no gain on the rating scale
([below](#10-looking-from-the-first-route-on)). The small network has 6 layers of width 256, 4
attention heads and 5,997,164 trained parameters; the large one, the published network, has 12
layers of width 512, 8 heads and 42,574,000. Each phase teaches one skill, starts from the network
the phase before it ended with, and ends by a rule on a measure of that skill or on the games
played. The recipes of the phases are in `python/deepttr/recipes`, one file a phase, and one command
runs the nine in order:

```sh
python -m deepttr.curriculum runs/small
python -m deepttr.curriculum runs/large --width 512 --depth 12 --heads 8
```

The run's folder gets a folder for each phase: the trainer's log, the networks it saves every 2,000
steps, the measures of their strength, and the phase's record once it ends. A file `STOP` in the
folder of the phase under way stops the run, its network saved, and the same command goes on from
where it stopped. A phase uses every CUDA card of the machine, a worker playing games on each and
the trainer on the first; without one it runs on Apple's MPS or on the CPU, far more slowly. The
tenth phase runs only when asked for: the same command with `--phases 10`, on the folder of a
finished run. `--check 200` trains every phase for 200 steps only, a test of the recipes. The
trainer of the large network holds about 52 GB of its card, beside the worker that plays on the same
one. Where the two together run out of memory, `DEEPTTR_WORKER0_GIB` holds that worker to so many
GiB.

The charts of every phase are on a local page while the run goes on and after it:

```sh
python -m deepttr.charts runs/large
```

The page draws each phase's measures against the training games, steps or hours, with smoothing,
zoom, a crosshair across the charts, 95 % intervals and the data of every chart for download; a page
of its own, Elo rating, has the table of the ratings of the phase ends and the bots, which
`python -m deepttr.championship runs/large` plays; the command of the phases runs it after each phase.
Explain Skills shows what the run's newest network prefers at the opening. For a run on another
machine, start the page there with `--host 0.0.0.0` and open it by that machine's address.
`python -m deepttr.charts.export runs/large OUT` writes the charts as SVG files, and with
`--beside` a second run joins the first in every chart. Those below draw both networks that way; the
x axis is the training games of the phase, the league's included.

| Phase | Training games, small | Training games, large | Measure of the phase | Small: start, end | Large: start, end |
|---|---|---|---|---|---|
| 1 | 691,336 | 145,001 | starting tickets completed | 24 %, 97.5 % | 5 %, 97.5 % |
| 2 | 347,800 | 234,772 | ticket points a seat, best move | 23.1, 52.5 | 23.2, 53.4 |
| 3 | 153,601 | 77,949 | ticket points a seat, sampled moves | 36.1, 73.2 | 36.8, 72.3 |
| 4 | 110,723 | 116,609 | the price of a route | 0, 100 % | 0, 100 % |
| 5 | 2,011,844 | 2,014,633 | first places against the league | 40.7 %, 80.1 % | 42.1 %, 81.7 % |
| 6 | 2,004,004 | 2,000,598 | the same | 57.5 %, 72.4 % | 61.4 %, 75.1 % |
| 7 | 2,004,292 | 2,017,297 | the same | 65.5 %, 72.6 % | 68.1 %, 71.7 % |
| 8 | 2,016,438 | 2,000,615 | the same | 43.5 %, 50.0 % | 42.6 %, 48.5 % |
| 9 | 3,444,506 | 3,454,680 | the same | 44.7 %, 47.8 % | 43.4 %, 46.2 % |
| 10 | not run | 4,409,014 | the same | not run | 37.0 %, 37.7 % |

The start of phase 1 is its first training line, which the large network reached after fewer games.
From phase 5 on each network meets its own earlier phases, so those shares compare a network with its
own past and not the two networks with each other; [Ratings](#ratings) does that.

## The phases

### 1. Completing a ticket

Two players, and only tickets score: a ticket left unfinished scores the share of its shortest path
that is built. The network imitates a scripted teacher that values each move by what it adds to the
path of one of its tickets. The phase ends when the players complete 97.5 % of the tickets they keep
at the start. The small network took 691,336 games to it and the large one 145,001.

![The share of the starting tickets completed, rising to 97.5 %](img/training/phase01-built.svg)

### 2. One network of routes for all tickets; which tickets to keep

The teacher now plans one set of routes through the cities of all the open tickets, so that a route
several tickets share pays for each of them, and a failed ticket costs its points. Every choice of
tickets stops its game and is played out from each of its options in 32 copies, the hidden cards
dealt afresh; the option whose tickets score most on average is the lesson. Every snapshot plays
1,024 fixed deals of two players, the network in both seats by its best move: its first choice,
unless that lowers its score at once and it rates its next choice within 5.1 logits of the first -
the move of a search of one simulation valued by the score now. The phase ends once these ticket
points have reached 50 and the mean of the last five measures is no more than a point above the mean
of the five before. The best move rose from 23 ticket points a seat to 52.5 in the small network and
53.4 in the large one. By the end the players of the training games took 4.8 tickets a game, in both,
and built 4.0 or 4.1 of them.

![Ticket points of the best move on the same deals](img/training/phase02-points.svg)

### 3. Every table size

No teacher from here on. The network plays itself at tables of two to five players and learns from
the moves of its own games, each weighted by how far its player's final score stands above the
average at that table size. Only tickets score. The phase ends when the fixed deals of phase 2,
played by a sample of the policy as its games play, give 72 ticket points a seat. The large network
reached it in half the games of the small one.

![Ticket points of two on the same deals, moves as in training](img/training/phase03-sampled.svg)

### 4. The full scoring

Routes and the longest trail score again, and a failed ticket costs its points. The price of a
route, the share of its points a claim scores, starts at nothing and rises by a fifth every 5,750
steps; the phase ends at the step it is whole. At a table of two the points for routes and the
longest trail rose from 5 a game to 50 to 55 while those for tickets held at about 70, in both
networks.

![All the points of a game at a table of two](img/training/phase04-score2.svg)

### 5. Beating the scripted bots

Proximal policy optimization with a learned critic, at tables of two to five, against the ticket
builder, the card hoarder and the network of phase 4. Every deal is played once with the network in
each seat, so the luck of the deal cancels. The network of phase 4 plays its best move, as phase 2's
measure defines it. A move's reward is its seat's margin over the strongest other seat, less the
table's mean margin, with a bonus for the network's own points up to 160. A move's expectation is the
critic's forecast when the move was played; the critic learns lambda-returns of lambda 0.95, and a
share of every opponent's games is held out so that its loss weighs less while it learns the results
of the games it trains on by heart. The phase's goal is its share of first places against the three,
the mean over the tables, measured on the snapshots by a sample of the policy. The phase ends after
two million training games. Against the card hoarder at a table of two the small network ended at
52 % of first places and the large one at 76 %; at the larger tables both ended at 88 to 91 %.

![The goal: first places against the three opponents](img/training/phase05-plateau.svg)

![First places against the card hoarder at a table of two](img/training/phase05-vs-card-hoarder.svg)

### 6. Scoring high

Against the card hoarder and the ends of phases 4 and 5. A move's target is now the TD(lambda)
return, lambda 0.995, over the critic's forecasts of the positions after it, so the positions of one
game no longer share one target. Two million training games. At a table of two both networks' points
for routes and the longest trail rose, from 71 to 78 a game in the small one and from 74 to 82 in the
large one, and their points for tickets held.

![The goal against the card hoarder and the ends of phases 4 and 5](img/training/phase06-plateau.svg)

### 7. The championship

Against the two bots and the ends of phases 5 and 6 at once. Within a table an opponent's share of
the games, a bot's as a network's, follows (1 - w)², where w is the share of games the network that
starts the phase wins against it, measured before the start in 120 games a table, so the network
meets most the opponents it loses to. Two million training games. Against the end of its own phase 6
either network rose from 30 % of first places to 42 %, the mean over the tables.

![The goal against both bots and the ends of phases 5 and 6](img/training/phase07-plateau.svg)

### 8. Seeing further

Against the ends of phases 5, 6 and 7, placed as in phase 7. A look-ahead teacher works in a share of
the games, its own at a table of two. It plays out every choice of tickets and a tenth of the other
decisions: the network's first choice and up to three other options are each played to the end in
eight worlds, the hidden cards dealt afresh and every seat moving by samples of the policy. An option
that comes out ahead is played again with the first choice in 24 fresh worlds, and becomes a lesson
only if it is still ahead by ten points and by two standard errors; each lesson is trained on 32
times. Two million training games. At a table of two both networks came to take fewer tickets and to
build them more surely: the small one went from 6.1 tickets a game to 4.0, with 0.5 of them failed in
place of 1.0, and the large one from 5.0 to 3.7, with 0.5 in place of 0.8. The points for routes and
the longest trail rose, from 83 to 93 a game in the small network and from 84 to 90 in the large one.

![The goal against the ends of phases 5, 6 and 7](img/training/phase08-plateau.svg)

### 9. Playing the proven move

Phase 8's training, against the ends of phases 5, 6, 7 and 8. The look-ahead teacher works in the
last third of a game only, once some seat holds fewer than 25 trains, and in its own games at every
table, a tenth of the decisions at a table of two and fewer at the larger ones. An option becomes a
lesson if it is still ahead in the 24 fresh worlds by seven points on average, whatever the spread.
The phase's first 58,825 steps asked for ten points and two standard errors at a table of two only,
and its next 14,002 for five points at every table; its recipe has the settings it runs with now.
New in this phase, the look-ahead's game goes on with the move proven better, not with the move the
network drew. That move is not the network's own, so neither its policy nor its critic learns from
it; they learn from the moves after it. The small network's phase was stopped by hand after
3,444,506 training games, and that number is the recipe's end rule, by which the large network's
phase ended. At the end, at a table of two, the small network took 3.6 tickets a game and built 3.1,
the large one 3.8 and 3.3.

![The goal against the ends of phases 5 to 8](img/training/phase09-plateau.svg)

![Tickets taken a game at a table of two](img/training/phase09-tickets2.svg)

### 10. Looking from the first route on

The large network alone, from the end of its phase 9, against the ends of phases 6, 7, 8 and 9. The
look-ahead teacher now works through the whole game: at every choice of tickets from the opening on,
and at a tenth of the other decisions (fewer at the larger tables) once any player has claimed a
route. An option still has to lead by seven points in the 24 fresh worlds. From step 290,874 it also
had to hold in 72 further worlds, by two points. The reason was noise: from 446 checks of this phase
about three lessons in ten were estimated to be no better than the move they replaced, against one
in ten at the end of phase 9. The phase has no end rule and was stopped by hand after 479,131 steps
and 4,409,014 training games.

It did not make the network stronger on the rating scale. The goal, the share of first places
against its league by a sample of the policy, stood at 36.3 % on average until the second check came
in and rose slowly after it, to 37.8 % over the last 90,000 steps. So lessons with less noise still
taught the network something. The gain is largest against the end of phase 9, the network it started
from, 29 % for 27 %, and smallest against the end of phase 6, 46 % for 45 %; by its first choice at
a table of two, which is how the ratings are played, it does not show. At that table it took 3.7
tickets a game and built 3.3, as phase 9's end did. The matches of its end are in the
[README](../README.md#more-of-the-same-stops-paying).

![The goal against the ends of phases 6 to 9](img/training/phase10-plateau.svg)

## Ratings

Every phase's end of both networks and the two bots, rated on one Elo scale from duplicate matches at
a table of two, 400 games a pair, each player by its first choice, the ticket builder at 0. Within a
run everyone met everyone; between the runs a phase's end met the ends of the same phase and of the
ones next to it. The networks of the first three phases played under rules where only tickets score,
so they meet the official rules here for the first time. The table is in the
[README](../README.md#results).

![The rating of each phase's end, the small network and the large one](img/training/curriculum-elo.svg)

`python -m deepttr.championship runs/large` plays the matches within one run; the command of the
phases runs it after each phase, beside the next one. Matches between two runs go through
`python -m deepttr.match` and `python -m deepttr.elo` ([evaluation.md](evaluation.md#the-rating-scale)).
