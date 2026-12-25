"""Measure how a set of likes behaves, so real and simulated ones can be compared the same way.

A yes from i to j splits into three parts:

    how picky i is  +  how popular j is  +  what's specific to the pair

    agreement        popularity's share of the variance left once pickiness is removed
    mutual           correlation of the pair parts in the two directions
    held_out_shares  agreement and the share of the pair part that a matrix factorization can
                     predict, both on held-out likes. Works when most pairs were never seen
"""

import numpy as np

HELD_OUT = 0.15


def pair_part(likes: np.ndarray) -> np.ndarray:
    """A full (n, m) table with row and column averages removed."""
    x = likes.astype(float)
    return x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + x.mean()


def auc(guess: np.ndarray, likes: np.ndarray) -> float:
    """Chance that a random yes has a higher guess than a random no. 0.5 is a coin flip."""
    ranks = np.argsort(np.argsort(guess)) + 1
    yes = likes.sum()
    return float((ranks[likes].sum() - yes * (yes + 1) / 2) / (yes * (len(likes) - yes)))


def agreement(likes: np.ndarray) -> float:
    """Two-way variance components: popularity / (popularity + pair part)."""
    n, m = likes.shape
    pair = (pair_part(likes) ** 2).sum() / ((n - 1) * (m - 1))
    popularity = likes.mean(axis=0).var(ddof=1) - pair / n
    return float(popularity / (popularity + pair))


def mutual(a_likes_b: np.ndarray, b_likes_a: np.ndarray) -> float:
    return float(np.corrcoef(pair_part(a_likes_b).ravel(), pair_part(b_likes_a.T).ravel())[0, 1])


def held_out_shares(
    rows: np.ndarray, cols: np.ndarray, likes: np.ndarray, shape: tuple[int, int]
) -> tuple[float, float]:
    """(agreement, learnable): how much each step cuts the squared error on the held-out 15%.

        own average  →  + popularity (agreement)  →  + matrix factorization (learnable)

    Alternating least squares on the training 85%, keeping the best of a few sizes and penalties.
    """
    n, m = shape
    rng = np.random.default_rng(0)
    test = rng.random(len(rows)) < HELD_OUT
    r, c, y = rows[~test], cols[~test], likes[~test].astype(float)

    # Averages, shrunk as if everyone had 3 extra average answers.
    base, row_avg, col_avg = y.mean(), np.zeros(n), np.zeros(m)
    for _ in range(15):
        row_avg = np.bincount(r, y - base - col_avg[c], n) / (np.bincount(r, minlength=n) + 3)
        col_avg = np.bincount(c, y - base - row_avg[r], m) / (np.bincount(c, minlength=m) + 3)
    own_avg = np.bincount(r, y - base, n) / (np.bincount(r, minlength=n) + 3)
    own_error = ((likes - base - own_avg[rows])[test] ** 2).mean()
    left = likes - base - row_avg[rows] - col_avg[cols]
    before = (left[test] ** 2).mean()

    seen, target = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    seen[r, c], target[r, c] = 1, left[~test]

    def solve(seen, target, factors, penalty):
        k = factors.shape[1]
        squares = (factors[:, :, None] * factors[:, None, :]).reshape(-1, k * k)
        left_side = (seen @ squares).reshape(-1, k, k) + penalty * np.eye(k, dtype=np.float32)
        return np.linalg.solve(left_side, (target @ factors)[..., None])[..., 0]

    errors = [before]  # predicting nothing beyond the averages is always an option
    for k in (4, 12):
        for penalty in (4, 12, 30):
            v = np.random.default_rng(1).normal(0, 0.3, (m, k)).astype(np.float32)
            for _ in range(12):
                u = solve(seen, target, v, penalty)
                v = solve(seen.T, target.T, u, penalty)
            guess = (u[rows[test]] * v[cols[test]]).sum(axis=1)
            errors.append(((left[test] - guess) ** 2).mean())
    return float(1 - before / own_error), float(1 - min(errors) / before)
