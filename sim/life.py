"""What the basic market leaves out: people who join late, matches that go somewhere or go quiet,
and people who leave. Off unless Config.life is set, and each part has its own switch.

    Join     a random `newcomer_share` of each side is missing until `join_day`
    Talk     a match becomes a two-way conversation with chance
                 talk(a, b) = σ(logit P[a, b] + t) · σ(logit Q[b, a] + t)
             t is one number that makes talk_rate of likely matches talk. So who talks depends on
             how much each would have liked the other without being liked first
    Couple   number_rate of conversations lead to swapped numbers `chat_days` later, and both leave
    Quit     someone leaves after `patience` days in a row with no new like and no new match

Talk, couple, patience and who joins late are drawn once per world, so every ranker faces the same
luck. When someone leaves, likes to and from them that nobody has read are gone.
"""

import numpy as np

from sim.preferences import SIDES, World, _sigmoid, rng_for

STAYED, COUPLE, QUIT = 0, 1, 2


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def talk_probs(world: World, rate: float) -> np.ndarray:
    """(n_a, n_b): the chance each pair would talk if they matched."""
    a, b = _logit(world.P), _logit(world.Q.T)
    # The chance a pair can match at all: a first, or b first, minus both.
    likely = world.P * world.Q_back.T + world.Q.T * world.P_back - world.P * world.Q.T
    likely = likely / likely.sum()
    lo, hi = -30.0, 30.0
    for _ in range(50):
        mid = (lo + hi) / 2
        talk = _sigmoid(a + mid) * _sigmoid(b + mid)
        lo, hi = (mid, hi) if (talk * likely).sum() < rate else (lo, mid)
    return talk


class Life:
    """Who is around, and what became of each match. The market calls it as the days go by."""

    def __init__(self, world: World) -> None:
        self.cfg = cfg = world.cfg.life
        rng = rng_for(world.seed, "life")
        n = {s: world.n(s) for s in SIDES}
        self.joined = {s: np.zeros(n[s], int) for s in SIDES}  # first day around
        for s in SIDES:
            late = rng.permutation(n[s])[: round(cfg.newcomer_share * n[s])]
            self.joined[s][late] = cfg.join_day
        shape = n["a"], n["b"]
        talk_draw, couple_draw = rng.random(shape), rng.random(shape)
        self.talks = talk_draw < talk_probs(world, cfg.talk_rate)
        self.clicks = self.talks & (couple_draw < cfg.number_rate)
        patience = rng_for(world.seed, "patience")
        lo, hi = cfg.patience or (0, 0)
        self.patience = {s: patience.integers(lo, hi + 1, n[s]) for s in SIDES}

        self.here = {s: self.joined[s] == 0 for s in SIDES}
        self.left = {s: np.full(n[s], -1) for s in SIDES}  # last day around, or -1
        self.why = {s: np.full(n[s], STAYED) for s in SIDES}
        self.dry = {s: np.zeros(n[s], int) for s in SIDES}  # days in a row with no news
        self.chats = {k: np.zeros(0, int) for k in ("a", "b", "day", "talked", "couple")}

    def match(self, day: int, a: np.ndarray, b: np.ndarray) -> None:
        new = {"a": a, "b": b, "day": np.full(len(a), day), "talked": self.talks[a, b]}
        new["couple"] = np.zeros(len(a), int)  # filled in if they get that far
        self.chats = {k: np.concatenate([v, new[k].astype(int)]) for k, v in self.chats.items()}

    def _leave(self, s: str, who, day: int, why: int) -> None:
        self.here[s][who] = False
        self.left[s][who] = day
        self.why[s][who] = why

    def end_of_day(self, day: int, news: dict[str, np.ndarray]) -> None:
        """`news` is who got a like or a match today, per side. Repeats are fine."""
        chats = self.chats
        for i in np.nonzero(chats["day"] == day - self.cfg.chat_days)[0]:
            a, b = chats["a"][i], chats["b"][i]
            if self.clicks[a, b] and self.here["a"][a] and self.here["b"][b]:
                chats["couple"][i] = 1
                self._leave("a", a, day, COUPLE)
                self._leave("b", b, day, COUPLE)
        for s in SIDES:
            self.dry[s][self.here[s]] += 1
            self.dry[s][news[s]] = 0
            if self.cfg.patience:
                done = self.here[s] & (self.dry[s] >= self.patience[s])
                self._leave(s, done, day, QUIT)
            self.here[s] |= (self.joined[s] == day + 1) & (self.left[s] < 0)
