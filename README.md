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
| 3 | Matrix factorization per direction, live in the market and tested on logs | **Done** |
| 4 | Hinge-style reciprocal two-tower in PyTorch, with a cold-start test | **Done** |

How Phase 1 was built, step by step and with the reasoning, is in
[`notes/build-log.md`](notes/build-log.md).

## How the market works

There are two sides, A and B. `P[a, b]` is the chance A likes B, and `Q[b, a]` is the chance B
likes A. Side A is 600 men who like often, and side B is 400 women who are picky.

What makes someone like someone:

- **General appeal** (hidden): how much everyone tends to like them.
- **Type, on the profile:** how close they are to your ideal on 12 traits, such as age, exercise, arts
  and nightlife.
- **Type, off the profile** (hidden): whether they have the vibe you go for. No profile shows it, so
  an algorithm can only find it through who likes whom.
- **Chemistry:** one-off clicks nothing predicts.

Every day:

1. **Inbox review.** Each person reads incoming likes up to an attention budget (5 to 15) and
   likes back according to their true preference, with a lower bar for someone who already likes
   them. A like-back is a match, and liking back is free.
2. **Browse.** A ranker picks each person's list of 10 profiles. They swipe through all of it,
   unless they use up their 8 daily likes first.
3. **Night.** Likes nobody got to vanish, and today's likes arrive in tomorrow's inboxes.

This is the plan's "classroom mode": simple, controlled rules. A more realistic Hinge mode
(scrolling, newest-first inboxes, likes that never expire) is in the plan's backlog.

## How real is it?

The people and their choices are fitted to real data, and the same measurements are run on both:

| | Real | Simulator |
|---|---|---|
| Averages, spreads and overlaps of the traits | [Columbia speed dating](https://sites.stat.columbia.edu/gelman/arm/examples/speed.dating/) | drawn from them |
| Pair-specific choice explained by visible traits | about 1% (speed dating) | 1.1% |
| Pair-specific choice that can be learned from likes | 7.4% (Libimseti) | 6.3% |
| Agreement on who is liked | 0.19 (speed dating) to 0.42 (Libimseti) | 0.28 |
| Mutual liking beyond popularity | 0.10 (speed dating), about 0.07 at our lower like rates | 0.07 |
| Likes accepted, men / women | 40.6% / 9.2% (Celdir et al.) | 41.0% / 9.2% |

"Pair-specific" means after removing how picky each person is and how popular the other one is.
`experiments/02_calibration.py` reprints the simulator's side of this table, and recomputes the
Libimseti column and most of the speed dating one if you have the raw data. Neither dataset is in this
repo, only averages, spreads and correlations.

Data: Fisman, Iyengar, Kamenica & Simonson (2006), *Gender Differences in Mate Selection*. Brozovsky &
Petricek (2007), *Recommender System for Online Dating Service* (Libimseti).

Know the limits of these sources: the speed daters were Columbia students, Libimseti is a Czech photo
rating site from 2006, and the accept rates come from a Korean app where messages cost money. The
60/40 split is a third-party estimate for Hinge. How often people like (40% of men's views, 10% of
women's), how many likes they read, and how serious they are about dating are still guesses.

## Rankers

| Ranker | Shows you... |
|---|---|
| Random | a fresh random order (the floor) |
| Popularity | the most-liked people first |
| Elo | people at a similar rating percentile on their own side |
| One-sided oracle | who you'd like most (true `P`) |
| Reciprocal oracle | who you'd most likely match with (you like them × they like you back) |
| Gale-Shapley | one stable-matching partner a day (a top pick) |
| RECON | people who fit the type you've liked so far, and whose type you fit |
| Matrix factorization | who you'd most likely match with, guessed from everyone's likes and passes |
| Two-tower | the same, guessed from profiles, swipes and like-backs together (Hinge's design) |

The oracles read the true preferences. They're reference points, not something an app could
run.

## Watch it run

A 3D page replays the saved runs. Pink figures are women and blue ones are men. Every like is a small
figure that runs to the person it's for, and a pile of likes becomes a tower. In the morning, matches stand
beside each other under a heart.

```
uv run python experiments/export_replay.py
python3 -m http.server --directory viewer 8000
```

Then open <http://localhost:8000> and take the one-minute tour, or look around yourself:

- **Pick an algorithm**, and use Compare results to see how all eight did on the same people.
- **Click anyone** to see who they were shown and why, and how many matches each algorithm gives them.
- **Turn on Real life** to have people join late, talk, leave as couples or give up (rules below).

It shows one run (seed 0). The results below average many. The older page, which shows two algorithms side
by side, is at <http://localhost:8000/classic/>.

## Phase 1 results

![Matches vs w](results/n2000/01_classroom_matches_vs_w.png)
![One-sided vs reciprocal oracle](results/n2000/01_classroom_oracles.png)
![Who gets left behind](results/n2000/01_classroom_u_deciles.png)

All numbers are for the default market at 2,000 per side on average (2,400 men, 1,600 women), mean of
3 seeds, unless noted.

| | Matches | Likes never read | Men with no match | Women with no match |
|---|---|---|---|---|
| Popularity | 24,240 | 93% | 41% | 6% |
| Elo | 53,068 | 15% | 14% | 0.2% |
| RECON | 60,674 | 29% | 16% | 0.1% |
| Random | 62,754 | 12% | 14% | 0.1% |
| One-sided oracle | 123,780 | 51% | 15% | 0.1% |
| Reciprocal oracle | 148,397 | 25% | 12% | 0.0% |

1. **Asking "will they like me back?" is worth 20% more matches.** It also halves the likes that
   die unread. Showing people who *you* like most sends everyone to the same few inboxes.
2. **Popularity ranking fails because of inbox limits, not taste.** With 5 to 15 likes read a day it
   makes fewer matches than random (2,753 vs. 4,010 at 500 per side), because 85% of its likes go
   unread. Let people read 20 to 40 a day and it wins, 4,444 to 3,982.
3. **Matching profiles doesn't beat random.** RECON learns your type from the profiles you liked, but
   profiles explain only about 1% of real choices, so its picks are only 4% likelier to match than
   random ones. It also shows many pairs to both people, so 17% fewer distinct pairs meet, and it
   ends 3% behind random (7% at 500 per side). Put people's whole type on their profile instead, and it
   pulls 3% ahead at 500 per side.
4. **There is a lot left to learn.** The reciprocal oracle makes over twice as many matches as any of
   the simple rankers. Matrix factorization, below, closes 65% of that gap.
5. **Better pairs per impression can still mean fewer matches.** Elo's and Gale-Shapley's lists are
   mutual (if A is shown B, B is shown A), so they cover fewer distinct pairs. Elo lands below
   random, and Gale-Shapley's daily pick makes well under half as many matches as the reciprocal top-1.

The order is the same at 500, 1,000 and 2,000 per side (RECON checked at 500 and 2,000).

## Phase 3 results: matrix factorization

![Matches per day, and what the model learns](results/n2000/04_mf.png)

It reads nothing but likes and passes, and starts each run knowing nobody. Points over random:

| | 500 per side (11 days) | 2,000 per side (44 days) |
|---|---|---|
| Knowing who is popular | +30 | +9 |
| Not sending everyone to the same people | +31 | +51 |
| Knowing people's taste | +14 | +29 |
| **Matrix factorization in total** | **+75%** | **+89%** |
| Reciprocal oracle | +136% | +136% |

1. **Much of the gain isn't taste.** The middle row comes from a control that serves everyone with some
   other person's learned taste. Those lists are wrong but different, so likes spread out, and that alone is
   worth a lot. Without the control, all of it would have looked like learned taste.
2. **Asking "will they like me back?" still pays when it has to be learned:** 33% more matches than the
   same model ranking only by who you'd like (21% at 500 per side).
3. **Taste takes far more data than popularity.** From 11 days of random's logs at 500 per side, the model
   recovers who is popular (correlation 0.88 to 0.99) but almost nothing about women's taste (0.02),
   because women like 10% of profiles. After 44 days at 2,000 per side that reaches 0.34, and 0.56 for men.
4. **A model's score on its own logs can pick the wrong model.** Predicting women's likes, one trained on
   popularity's logs scores 0.84 on its own held-out data, better than one trained on random's logs (0.80).
   On everyone, it's worse (0.78 vs. 0.80), and it guesses 7.7% likes where the truth is 5.6%. Those
   logs rarely include unpopular people. `experiments/06_exposure_bias.py` has the full table.

It learns 4 taste dimensions, which is also how many the simulator's hidden vibe has. A real app
wouldn't know that number. With 8, it made about 4% fewer matches at 500 per side in tuning, and about the same at 2,000.

## Phase 4 results: Hinge's two-tower model

![Newcomers, and offline scores against matches](results/n2000/05_two_tower.png)

This follows [Hinge's 2026 paper](https://doi.org/10.1145/3774935.3807906), the model that replaced their
matrix factorization. One tower describes what you go for, the other what you're like, and both read
profiles as well as swipes.

| Matches, compared with... | 500 per side (10 seeds) | 2,000 per side (3 seeds) |
|---|---|---|
| Random | +78% | +90% |
| Matrix factorization, one-sided | +23% | +34% |
| Matrix factorization, both ways | +1.5% | +0.7% |
| The same two-tower with profiles shuffled between people | +0.5% | +0.8% |

1. **Asking both ways is what pays, not the towers.** Hinge reported 15% more matches than a model that
   ranked by who you'd like, patched with hand-tuned rules. Against that kind of baseline this one wins by 23 to 34%. Against
   matrix factorization that already asks both ways, it's close to a tie.
2. **Profiles help with newcomers.** Hide a fifth of the people from training, and matrix factorization
   can't tell one from another (0.50, a coin flip). The two-tower ranks someone you'd like above someone
   you wouldn't 63% of the time. The best anyone could do from these profiles is 66%.
3. **For everyone else, profiles add almost nothing.** Shuffling them between people costs under 1%. Removing them
   costs 4 to 9%, but that's because profiles make people's lists differ, true or not. Without them the
   model starts out sending everyone to the same few people. Only the shuffled control shows this.
4. **The offline score misses that.** The version without profiles scores as well as the full one on held-out
   pairs (0.84 at 500 per side, 0.89 at 2,000) and still makes fewer matches.
5. **Skipping unanswered likes, as the paper does, would bias it here.** That was fine at Hinge, where
   nearly every like got an answer. Here many never do, and skipping them makes likes look rarer than
   they are. So answered likes count extra to make up for it.

Where it falls short:

- It's overconfident. In the run the viewer shows, it guesses that 12.6% of the pairs it shows would match,
  and 9.1% would. Matrix factorization guesses 8.7% against 9.0%.
- Hinge's cross layers are built but off, because one costs 5 to 7% of matches. Nobody here has a taste that
  depends on combinations of their own traits, so there's nothing for it to find. Real people might.
- These results test newcomers offline only. "Real life", below, has them join partway through.
- Real profiles have photos and writing, which say far more than 12 numbers. Hinge's gain from profiles
  could be much larger.

## Real life: joining, talking and leaving

In the basic market everyone is there from day 1 and nothing happens after a match. `Config.life` adds the
rest. It's off by default, so none of the results above use it.

| | Rule | Where it comes from |
|---|---|---|
| Join | 10% of people join on day 4 | guess |
| Talk | 13.5% of likely matches become a two-way conversation, more often between people who like each other a lot | [Tyson et al. 2016](https://arxiv.org/abs/1607.01952) for how often anyone writes, [Zhang & Yasseri 2016](https://arxiv.org/abs/1607.03320) for how often the other one answers |
| Leave as a couple | 19% of conversations swap numbers after 2 days, and both people leave | Zhang & Yasseri for the 19%, a guess for the rest |
| Give up | after 4 to 9 days in a row with no new like and no new match | guess |

500 per side, mean of 20 seeds:

| | Matches | Conversations | Men who gave up | Women who gave up |
|---|---|---|---|---|
| Popularity | 2,517 | 501 | 65% | 24% |
| Elo | 2,881 | 407 | 37% | 0.4% |
| RECON | 2,906 | 386 | 42% | 7% |
| Random | 3,123 | 408 | 37% | 1% |
| Matrix factorization | 4,554 | 744 | 51% | 5% |
| Two-tower | 4,701 | 749 | 48% | 3% |
| One-sided oracle | 5,177 | 879 | 39% | 4% |
| Reciprocal oracle | 6,409 | 1,024 | 31% | 1% |

1. **More matches doesn't mean fewer people give up.** The two learned models make about 50% more matches than
   random, and still lose more men: about half, against 37%. The extra matches mostly go to
   men who already had some: in the run the viewer shows, the most matched fifth of men get 79% of the matches with
   the two-tower and 71% with random.
2. **Popularity does worst on both.** It makes the fewest matches, and two thirds of men and a quarter of women give up.
3. **Profiles help newcomers on their first day.** With late joiners as the only change, a newcomer gets
   1.29 matches on day one with the two-tower and 0.82 with matrix factorization (+58%). Over the whole
   run the lead shrinks to 7%.
4. **Over a longer run, people leaving eats most of the lead.** At 2,000 per side and 44 days (3 seeds), the
   two-tower makes 90% more matches than random if everyone stays, and 11% more once they can leave.
   63% of men give up under it, against 50% with random, and popularity loses 86% of men and 75% of women.

How many give up depends directly on the patience guess, so compare the algorithms and don't read the
percentages as real ones. The messaging rates come from Tinder in 2016 and from one other app, and
the Tinder study measured messages sent to the researchers' own profiles.

### Limitations

- Opposite-side matching only, and everyone who's there is active every day.
- Preferences are fixed for the whole run: nobody gets pickier as they get more likes.
- Not every number is calibrated: see "How real is it?".
- Each person's answer about each other person is drawn once, so a second look never changes
  the decision. There's no mood noise.
- Days run in synchronized rounds (everyone reviews, then everyone browses).

## Run it

```bash
uv sync
uv run pytest                                            # 196 tests, ~40 s
node --test viewer/*.test.js                             # the viewer's 43 tests
uv run python experiments/01_baselines_sweep.py          # 500/side, ~3 s
uv run python experiments/01_baselines_sweep.py --n 2000 # final numbers, ~2 min on 14 cores
uv run python experiments/01c_scale_check.py             # 500 / 1,000 / 2,000 per side
uv run python experiments/01d_top_pick.py                # Gale-Shapley as a daily top pick
uv run python experiments/04_mf.py                       # matrix factorization, 500/side, ~15 s
uv run python experiments/05_two_tower.py                # two-tower, ~1 min (--n 2000: ~15 min)
uv run python experiments/06_exposure_bias.py            # training on different logs, ~15 s
uv run python experiments/07_real_life.py --seeds 20     # joining, talking and leaving, ~1.5 min
uv run python experiments/02_calibration.py              # simulated likes vs. real ones, ~15 s
uv run ruff check .
```

Charts and their CSV twins go to `results/n<size>/`. Seeds are fixed, so every result
regenerates exactly.

## Layout

```
sim/
  config.py       every number, per side, plus the classroom preset
  people.json     trait averages and correlations, written by experiments/fit_people.py
  population.py   generate people: traits, ideals, hidden appeal and vibe, pickiness, attention
  preferences.py  true P and Q, calibrated like-rates, pre-drawn decisions
  market.py       the daily loop and the event log
  life.py         joining late, conversations and leaving (off by default)
  replay.py       turns runs into the files the viewer reads
  calibration.py  measures how a set of likes behaves, real or simulated
  metrics.py      matches, Gini, dead likes, zero-match share, appeal deciles
  runner.py       parallel sweeps
  plots.py        shared chart style
rankers/          random, popularity, oracles, Elo, Gale-Shapley, RECON, matrix factorization,
                  two-tower
experiments/      01 sweep, 01c scale check, 01d top pick, 02 calibration, 04 matrix factorization,
                  05 two-tower, 06 exposure bias, 07 real life, people fit, viewer export
viewer/           the 3D page (classic/ is the older side-by-side one)
tests/            invariants and sanity checks from the plan
results/          charts and CSVs
notes/            the build log
```

## License

MIT
