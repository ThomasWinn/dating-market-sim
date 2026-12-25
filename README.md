# dating-market-sim

A simulated two-sided dating market where every person's true preferences are known. Because
the ground truth is known, you can:

- run any ranking algorithm and see how the whole market reacts, which a static dataset can't do
- measure how well a learned model recovers the true preferences
- compare every algorithm against perfect-information reference points

The problem splits into two halves, built separately:

1. **Preference estimation:** who likes whom? (Elo, matrix factorization, a reciprocal two-tower)
2. **Ranking and market design:** given those estimates, what does each person see? (naive,
   reciprocal product, TU, MODE)

The full plan is in [`dating-market-simulator.md`](dating-market-simulator.md).

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1 | Simulator (classroom mode) plus random, popularity, Elo, one-sided and reciprocal oracles, and Gale-Shapley | **Done** |
| 2 | Reproduce MODE's synthetic experiment, then run MODE inside the simulator | Next |
| 3 | Matrix factorization per direction, to estimate preferences from logs | Planned |
| 4 | Hinge-style reciprocal two-tower in PyTorch | Planned |

How Phase 1 was built, step by step and with the reasoning, is in
[`notes/build-log.md`](notes/build-log.md).

## How the market works

There are two sides, A and B. `P[a, b]` is the chance A likes B, and `Q[b, a]` is the chance B
likes A. Each person's score for someone mixes general appeal `u` (hidden) with fit to their
own type (based on displayed traits). The weight `w` sets the mix: high `w` means everyone
wants the same people. Side A (men) likes often and leans on looks; side B (women) is picky.

The defaults are looks-driven (`w` = 0.75 for side A, 0.6 for side B), because swiping mostly
is: physical attractiveness is the strongest predictor of a "yes" in speed-dating data
(Fisman et al. 2006), more so for men, and looks matter most in online dating (Hitsch,
Hortaçsu & Ariely 2010). Fitness is a strong looks signal (corr 0.6 with appeal).

Every day:

1. **Inbox review.** Each person reads incoming likes up to an attention budget (5 to 15) and
   likes back according to their true preference. A like-back is a match, and liking back is
   free.
2. **Browse.** A ranker picks each person's list of 10 profiles. They swipe through all of it,
   unless they use up their 8 daily likes first.
3. **Night.** Likes nobody got to vanish, and today's likes arrive in tomorrow's inboxes.

This is the plan's "classroom mode": simple, controlled rules. A more realistic Hinge mode
(scrolling, newest-first inboxes, likes that never expire) is in the plan's backlog.

## Rankers

| Ranker | Shows you... |
|---|---|
| Random | a fresh random order (the floor) |
| Popularity | the most-liked people first |
| Elo | people at a similar rating percentile on their own side |
| One-sided oracle | who you'd like most (true `P`) |
| Reciprocal oracle | who you'd most likely match with (true `P × Q`) |
| Gale-Shapley | one stable-matching partner a day (a top pick) |
| RECON | people who fit the type you've liked so far, and whose type you fit |

The oracles read the true preferences. They're reference points, not something an app could
run.

## Watch it run

A browser page replays any two rankers side by side on the same people, so you can see where the
likes go, who gets no matches, and why each person was shown.

```
uv run python experiments/export_replay.py
python3 -m http.server --directory viewer 8000
```

Then open <http://localhost:8000>.

## Phase 1 results

![Matches vs w](results/n2000/01_classroom_matches_vs_w.png)
![One-sided vs reciprocal oracle](results/n2000/01_classroom_oracles.png)
![Who gets left behind](results/n2000/01_classroom_u_deciles.png)

All numbers are for the default market at 2,000 per side, mean of 3 seeds.

1. **Asking "will they like me back?" is worth about 28% more matches and leaves far fewer
   dead likes.** The reciprocal oracle makes 95,341 matches vs. 74,284 for
   the one-sided oracle, and 23% of its likes die unread vs. 58%. Showing people who *you*
   like most sends everyone to the same few inboxes.
2. **Congestion beats compatibility.** Popularity ranking does worse than random (18,396 vs.
   44,765 matches) because 93% of its likes die in overflowing inboxes. Even the reciprocal
   oracle loses about 9% of the matches its pairs could have made, because popular people
   can't read all their likes.
3. **Better pairs per impression can still mean fewer matches.** Elo and Gale-Shapley both show
   pairs with better match odds than random, but their neighbourhoods are symmetric (if A is
   shown B, B is shown A), so they cover fewer distinct pairs. Elo lands below random, and
   Gale-Shapley's top pick makes about a third as many matches as the reciprocal top-1. Across
   every ranker, matches ≈ the sum of `P × Q` over the distinct pairs shown, minus what
   congestion eats.

The ranker order is the same at 500, 1,000 and 2,000 per side.

Compared with the plan's original defaults (`w` = 0.6 / 0.5, fitness corr 0.4), the more
looks-driven market makes fewer matches (reciprocal oracle −14%) and
roughly doubles the share of people with no match (3.0% → 6.8%).

### Limitations

- Opposite-side matching only, and everyone is active every day.
- Preferences are fixed for the whole run: nobody gets pickier as they get more likes.
- Every number is a placeholder until it's calibrated against real data. The fitness and
  ambition weights were scaled down 4× from the plan, so that `w` really controls how
  universal attraction is (build log, step 2).
- Each person's answer about each other person is drawn once, so a second look never changes
  the decision. There's no mood noise.
- Days run in synchronized rounds (everyone reviews, then everyone browses).

## Run it

```bash
uv sync
uv run pytest                                            # 84 tests, ~2 s
uv run python experiments/01_baselines_sweep.py          # 500/side, ~2 s
uv run python experiments/01_baselines_sweep.py --n 2000 # final numbers, ~1 min on 14 cores
uv run python experiments/01c_scale_check.py             # 500 / 1,000 / 2,000 per side
uv run python experiments/01d_top_pick.py                # Gale-Shapley as a daily top pick
uv run ruff check .
```

Charts and their CSV twins go to `results/n<size>/`. Seeds are fixed, so every result
regenerates exactly.

## Layout

```
sim/
  config.py       every number, per side, plus the classroom preset
  population.py   generate people: hidden appeal, traits, ideals, pickiness, attention
  preferences.py  true P and Q, calibrated like-rates, pre-drawn decisions
  market.py       the daily loop and the event log
  metrics.py      matches, Gini, dead likes, zero-match share, appeal deciles
  runner.py       parallel sweeps
  plots.py        shared chart style
rankers/          random, popularity, oracles, Elo, Gale-Shapley
experiments/      01 sweep, 01c scale check, 01d top pick
tests/            invariants and sanity checks from the plan
results/          charts and CSVs
notes/            the build log
```

## License

MIT
