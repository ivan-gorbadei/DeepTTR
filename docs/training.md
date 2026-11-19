# Training

The network was trained in nine phases. Each phase teaches one skill, starts from the network the
phase before it ended with, and ends by a rule on a measure of that skill. The recipes of the phases
are in `python/deepttr/recipes`, one file a phase, and one command runs them in order:

```sh
python -m deepttr.curriculum runs/one
```

The run's folder gets a folder for each phase: the trainer's log, the networks it saves every 2,000
steps, the measures of their strength, and the phase's record once it ends. A file `STOP` in the
folder of the phase under way stops the run, its network saved, and the same command goes on from
where it stopped. A phase uses every CUDA card of the machine, a worker playing games on each and
the trainer on the first; without one it runs on Apple's MPS or on the CPU, far more slowly.
`--check 200` trains every phase for 200 steps only, a test of the recipes.

The charts of every phase are on a local page while the run goes on and after it:

```sh
python -m deepttr.charts runs/one
```

The page draws each phase's measures against the training games, steps or hours, with smoothing,
zoom, a crosshair across the charts, 95 % intervals and the data of every chart for download; a page
of its own, Elo rating, has the table of the ratings of the phase ends and the bots, which
`python -m deepttr.championship runs/one` plays; the command of the phases runs it after each phase.
Explain Skills shows what the run's newest network prefers at the opening. For a run on another
machine, start the page there with `--host 0.0.0.0` and open it by that machine's address.
`python -m deepttr.charts.export runs/one OUT` writes the charts as SVG files. Those below are the
charts of the run that made the published network; the x axis is the training games of the phase,
the league's included.

## The phases

### 1. Completing a ticket

Two players, and only tickets score: a ticket left unfinished scores the share of its shortest path
that is built. The network imitates a scripted teacher that values each move by what it adds to the
path of one of its tickets. The phase ends when the players complete 97.5 % of the tickets they keep
at the start; at its first training line they completed 24 %. It took 691,336 games.

![The share of the starting tickets completed, rising from 24 % to 97.5 %](img/training/phase01-built.svg)

### 2. One network of routes for all tickets; which tickets to keep

The teacher now plans one set of routes through the cities of all the open tickets, so that a route
several tickets share pays for each of them, and a failed ticket costs its points. Every choice of
tickets stops its game and is played out from each of its options in 32 copies, the hidden cards
dealt afresh; the option whose tickets score most on average is the lesson. Every snapshot plays
1,024 fixed deals of two players, the network in both seats by its best move: its first choice,
unless that lowers its score at once and it rates its next choice within 5.1 logits of the first -
the move of a search of one simulation valued by the score now. The phase ends once these ticket
points have reached 50 and the mean of the last five measures is no more than a point above the mean
of the five before. The best move rose from 23.1 to 52.5 ticket points a seat, and the players of
the training games took 4.7 tickets a game where they had taken 3.2, and built 4.0 of them.

![Ticket points: the best move on the same deals and the average of the training games](img/training/phase02-points.svg)

![Tickets taken and built a player](img/training/phase02-tickets.svg)

### 3. Every table size

No teacher from here on. The network plays itself at tables of two to five players and learns from
the moves of its own games, each weighted by how far its player's final score stands above the
average at that table size. Only tickets score. The phase ends when the fixed deals of phase 2,
played by a sample of the policy as its games play, give 72 ticket points a seat; that measure rose
from 36.1 to 73.2. At a table of two a player then completed 6.5 of the 7.0 tickets it took.

![Ticket points a player at each table size](img/training/phase03-tables.svg)

![Ticket points of two on the same deals, moves as in training](img/training/phase03-sampled.svg)

### 4. The full scoring

Routes and the longest trail score again, and a failed ticket costs its points. The price of a
route, the share of its points a claim scores, starts at nothing and rises by a fifth every 5,750
steps; the phase ends at the step it is whole. At a table of two the points for routes and the
longest trail rose from 5 to 55 a game while those for tickets held at about 70.

![Points a game at a table of two: all of them, the tickets, the routes and the longest trail](img/training/phase04-score2.svg)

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
two million training games; the goal rose from 40.7 % to 80.1 %, and against the card hoarder from
14 % to 52 % at a table of two and from about 22 % to 87-92 % at the larger tables.

![The goal: first places against the three opponents](img/training/phase05-plateau.svg)

![First places against the card hoarder at each table size](img/training/phase05-vs-card-hoarder.svg)

### 6. Scoring high

Against the card hoarder and the ends of phases 4 and 5. A move's target is now the TD(lambda)
return, lambda 0.995, over the critic's forecasts of the positions after it, so the positions of one
game no longer share one target. Two million training games; the goal against the three rose from
57.5 % to 72.4 %.

![The goal against the card hoarder and the ends of phases 4 and 5](img/training/phase06-plateau.svg)

![Points a game at a table of two: all of them, the tickets, the routes and the longest trail](img/training/phase06-score2.svg)

### 7. The championship

Against the two bots and the ends of phases 5 and 6 at once. Within a table an opponent's share of
the games, a bot's as a network's, follows (1 - w)², where w is the share of games the network that
starts the phase wins against it, measured before the start in 120 games a table, so the network
meets most the opponents it loses to. Two million training games; the goal rose from 65.5 % to
72.6 %, and against the end of phase 6 from 30 % to 42 %, the mean over the tables.

![The goal against both bots and the ends of phases 5 and 6](img/training/phase07-plateau.svg)

![First places against the end of phase 6 at each table size](img/training/phase07-vs-phase-6.svg)

### 8. Seeing further

Against the ends of phases 5, 6 and 7, placed as in phase 7. A look-ahead teacher works in a share of
the games, its own at a table of two. It plays out every choice of tickets and a tenth of the other
decisions: the network's first choice and up to three other options are each played to the end in
eight worlds, the hidden cards dealt afresh and every seat moving by samples of the policy. An option
that comes out ahead is played again with the first choice in 24 fresh worlds, and becomes a lesson
only if it is still ahead by ten points and by two standard errors; each lesson is trained on 32
times. Two million training games; the goal against the three rose from 43.5 % to 50.0 %. At a table
of two the network's points for routes and the longest trail rose from 82 to 93 a game, and those for
tickets fell from 58 to 39: it took fewer tickets and built them more surely.

![The goal against the ends of phases 5, 6 and 7](img/training/phase08-plateau.svg)

![Points a game at a table of two: all of them, the tickets, the routes and the longest trail](img/training/phase08-score2.svg)

### 9. Playing the proven move

Phase 8's training, against the ends of phases 5, 6, 7 and 8. The look-ahead teacher works in the
last third of a game only, once some seat holds fewer than 25 trains, and in its own games at every
table, a tenth of the decisions at a table of two and fewer at the larger ones. An option becomes a
lesson if it is still ahead in the 24 fresh worlds by seven points on average, whatever the spread.
The phase's first 58,825 steps asked for ten points and two standard errors at a table of two only,
and its next 14,002 for five points at every table; its recipe has the settings it runs with now.
New in this phase, the look-ahead's game goes on with the move proven better, not with the move the
network drew. That move is not the network's own, so neither its policy nor its critic learns from
it; they learn from the moves after it. The phase has no end rule. The published network is its
snapshot at step 380,000, after 3.1 million training games; by then the goal against the four had
risen from 44.7 % to 46.9 %, and at a table of two the network took 3.7 tickets a game and built 3.2.

![The goal against the ends of phases 5 to 8](img/training/phase09-plateau.svg)

![Tickets a game at a table of two: taken, built and failed](img/training/phase09-tickets2.svg)

## Ratings

Every phase's end network and the two bots, rated on one Elo scale from duplicate matches at a table
of two: every player against every other, 400 games a pair, each by its first choice, the ticket
builder at 0. Phase 9 is the published snapshot. The networks of the first three phases played under
rules where only tickets score, so they meet the official rules here for the first time.

![The rating of each phase's end](img/training/curriculum-elo.svg)

![Wins against the two bots across all the phases](img/training/curriculum-bots.svg)

`python -m deepttr.championship runs/one` plays this championship for a run of the recipes; the
command of the phases runs it after each phase, beside the next one.
