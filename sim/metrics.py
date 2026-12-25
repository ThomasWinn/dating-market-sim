"""Market metrics."""

import numpy as np

from sim.life import QUIT


def gini(x: np.ndarray) -> float:
    """Gini = Σ_i (2i − n − 1) · x_(i) / (n · Σ x), with x sorted ascending and i = 1..n.

    Equivalently: the mean |x_i − x_j| over all ordered pairs, divided by 2 · mean(x).
    0 = everyone has the same amount; (n - 1) / n = one person has everything.
    Worked example (tested): [1, 2, 3] has mean pair gap 8/9 and mean 2, so Gini = 2/9.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def by_decile(values: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Mean of `values` within each tenth of people sorted by `key` (lowest key first)."""
    order = np.argsort(key, kind="stable")
    return np.array([values[chunk].mean() for chunk in np.array_split(order, 10)])


def summarize(world, res) -> dict[str, float]:
    """One row of metrics for a finished run. Side-prefixed keys are per side (a_, b_).

    matches              matched pairs
    gini_matches         gini(matches per user), both sides pooled
    zero_match_pct       100 · share of users with no match
    dead_like_share      likes never read (where the pair never matched) / likes sent
    s_gini_likes_received  gini(browse likes each person on side s received)
    s_like_rate          likes / profiles viewed while browsing
    s_accept_rate        likes returned / likes read
    s_exposure           mean over users of share of the other side seen
    s_u_decile_d         mean matches for the d-th tenth of side s by hidden appeal u

    With real life on (see life.py):
    chats                matches where both people wrote
    couples              pairs who swapped numbers and left
    s_quit_pct           100 · share of side s who gave up
    newcomer_matches     matches per newcomer from the day after they joined
    newcomer_first_day   matches per newcomer from the likes of their first day alone, when a
                         ranker has nothing but their profile to go on
    regular_matches      matches per other person over the same days
    """
    m = res.matched
    browse, inbox = res.browse, res.inbox
    matches = {"a": m.sum(axis=1), "b": m.sum(axis=0)}
    # A like "died" if it was never reviewed and the pair never matched anyway.
    to_a = inbox["side"] == 0
    pair_matched = m[
        np.where(to_a, inbox["recipient"], inbox["sender"]),
        np.where(to_a, inbox["sender"], inbox["recipient"]),
    ]
    dead = (inbox["day_reviewed"] < 0) & ~pair_matched

    out = {
        "matches": int(m.sum()),
        "gini_matches": gini(np.concatenate([matches["a"], matches["b"]])),
        "zero_match_pct": 100 * float(np.mean(np.concatenate([matches["a"], matches["b"]]) == 0)),
        "dead_like_share": float(dead.mean()) if len(dead) else 0.0,
    }
    for i, s in enumerate(("a", "b")):
        people = world.a if s == "a" else world.b
        n, mine = people.n, browse["side"] == i
        views, likes = int(mine.sum()), int(browse["liked"][mine].sum())
        received = np.bincount(
            browse["shown"][(browse["side"] == 1 - i) & browse["liked"]], minlength=n
        )
        to_me = inbox["side"] == i
        read = to_me & (inbox["day_reviewed"] >= 0)
        out |= {
            f"{s}_gini_matches": gini(matches[s]),
            f"{s}_zero_match_pct": 100 * float(np.mean(matches[s] == 0)),
            f"{s}_gini_likes_received": gini(received),
            f"{s}_like_rate": likes / views if views else 0.0,
            f"{s}_likes_sent_per_user": likes / n,
            f"{s}_views_per_user_day": views / (n * res.days),
            f"{s}_dead_like_share": float(dead[to_me].mean()) if to_me.any() else 0.0,
            f"{s}_accept_rate": float(inbox["liked_back"][read].mean()) if read.any() else 0.0,
            f"{s}_exposure": float(res.exposure[s].mean()),
        }
        for d, v in enumerate(by_decile(matches[s], people.u)):
            out[f"{s}_u_decile_{d}"] = float(v)
    return out | (life_summary(res.life) if res.life else {})


def life_summary(life) -> dict[str, float]:
    chats, new = life.chats, {s: life.joined[s] > 0 for s in ("a", "b")}
    # Newcomers' first possible match is the day after they join. Count everyone from there.
    start = life.cfg.join_day + 1
    is_new = np.concatenate([new["a"], new["b"]])

    def per_person(when: np.ndarray) -> np.ndarray:
        return np.concatenate([np.bincount(chats[s][when], minlength=len(new[s])) for s in new])

    got, first = per_person(chats["day"] >= start), per_person(chats["day"] == start)
    return {
        "chats": int(chats["talked"].sum()),
        "couples": int(chats["couple"].sum()),
        "a_quit_pct": 100 * float((life.why["a"] == QUIT).mean()),
        "b_quit_pct": 100 * float((life.why["b"] == QUIT).mean()),
        "newcomer_matches": float(got[is_new].mean()) if is_new.any() else 0.0,
        "newcomer_first_day": float(first[is_new].mean()) if is_new.any() else 0.0,
        "regular_matches": float(got[~is_new].mean()),
    }
