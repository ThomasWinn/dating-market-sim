# Matrix factorization

**Why.** Hidden taste shows up only in who likes whom. This is the first ranker that can learn it, and
it's what Hinge ran before its two-tower model. The question is how much of the gap between random and
the reciprocal oracle it closes.

## Model

One model per direction (men's likes, women's likes), trained on every like and pass so far:

    logit P̂[i, j] = base + pickiness_i + popularity_j + taste_i · vibe_j

Taste and vibe are a few learned numbers per person. Everything is pulled toward 0 unless swipes say
otherwise, so a newcomer starts out as an average person rather than being hidden.

## Approaches

- **Logistic, refit every night, starting from yesterday's answer (chosen).** Likes are yes/no and
  women like 10%, so probabilities near 0 matter, and the score multiplies two of them.
- **Plain squared error.** Simpler, but it predicts negative chances, which breaks the product.
- **Train once on old logs.** That is an offline test, not a ranker. The experiments use it to check
  what the model learned.

## Ranking

score(a, b) = P̂[a, b] · Q̂[b, a]: they like you, times you'd be liked back. It may read swipes and
nothing else: no traits (that's the two-tower's job), no true preferences.

## Settings

Number of taste dimensions, penalties and exploration are chosen on seeds 100 and up. Every reported
number uses seeds 0 and up.

## Done when

1. `experiments/04_mf.py` reports how well the model recovers true preferences on pairs nobody has seen,
   and its matches beside random, RECON and the oracles.
2. `experiments/06_exposure_bias.py` compares a model trained on random's logs with one trained on Elo's.
3. The viewer has it, with its two guesses as the reason each person was shown.
4. README and build log updated, all tests pass, page checked in Chrome.
