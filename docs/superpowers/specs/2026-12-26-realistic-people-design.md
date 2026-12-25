# Realistic people

**Why.** Every number behind the people is a placeholder, so nobody can tell whether a result
says something about dating or about our guesses. Replace the guesses with measurements where
data exists, and say plainly where it doesn't.

## Approaches

- **A. Type comes only from visible traits.** Simple, but real profiles explain about 1% of who
  likes whom, so this would make RECON look better than it is.
- **B. A little from visible traits, more from hidden taste (chosen by Thomas).** Hidden taste
  shows up only in likes, so models that learn from behavior have something real to find.
- **C. Copy the 551 real speed daters.** Rejected: too few people, and they are real people.

## Targets

| What | Target | Source |
|---|---|---|
| Averages, spreads and overlaps of 12 traits | as measured | Columbia speed dating |
| Pair-specific choice explained by visible traits | 1% | speed dating, within rater and target |
| Pair-specific choice a matrix factorization can learn | 7% | Libimseti as yes/no, 3,000 x 3,000, 7% of pairs seen |
| Agreement on who is liked | 30% of within-person variance | midpoint of speed dating (18-20%) and Libimseti (42%) |
| Mutual liking beyond popularity | 0.07 | speed dating's 0.10, converted to our lower like rates |
| Likes accepted, men / women | 40.6% / 9.2% | Celdir et al., a Korean app where messages cost money |
| Men / women | 60 / 40 | third-party estimates for Hinge |

Like rates while browsing stay at 40% / 10%. No source here measures free swipes on an app.

## Design

- **Traits (all in [0, 1]):** age, serious, religion, going out, ambition, exercise, hiking, arts,
  music, gaming, reading, nightlife. Drawn from a correlated normal with each side's own average
  and spread, clipped. General appeal `u` is part of the same draw, so traits hint at it only as
  much as they do in the data. `experiments/fit_people.py` writes these summary numbers to
  `sim/people.json`; raw data is never committed.
- **"Serious" is our own guess** (average 0.5): the data asks why people came to one event.
- **Hidden taste:** each person has 4 unnamed numbers for their vibe and 4 for the vibe they want.
  Fit is the dot product. No ranker except the oracles may use them.
- **Type** = √v · visible fit + √(1 − v) · hidden fit, both standardized per viewer.
- **Liking back:** one lower bar per side, set so accepted likes hit the target. The same random draw
  decides both, so anyone you'd like while browsing you'd also like back.
- **Uneven sides:** `n_a`, `n_b`, default 600 / 400. `classroom(n)` keeps `n` as the average per side.
- **Viewer:** exact age, crowds sized by headcount, and for every person shown, how well they fit on
  profile and on hidden taste.

## Not doing

No new algorithms (matrix factorization is next), no conversations, no race or income traits, and no
change to the daily loop's rules.

## Done when

1. `experiments/02_calibration.py` prints every target beside the simulator's value, and tests hold
   them in range.
2. All tests pass, the exported runs agree with the viewer's counters, and the page is checked in Chrome.
3. README numbers and charts are regenerated from the new defaults.
