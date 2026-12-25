"""Hinge's two-tower model (Turkel et al., UMAP 2026): learn who likes whom, and who likes back,
from profiles and swipes together.

Everyone shares one pair of towers. Each tower turns a person into a list of numbers:

    rater(a, browsing or answering)     what a goes for
    profile(b)                          what b is like

    P(a likes b)      = σ(rater(a, browsing)  · profile(b))
    P(b likes a back) = σ(rater(b, answering) · profile(a))
    score(a, b)       = P(a likes b) · P(b likes a back)          the chance they match

A tower's inputs are a few learned numbers for that person (their ID), the traits on their profile and
which side they're on. Cross layers multiply inputs together (DCN-V2, Wang et al. 2021), so "serious
people who hike" can mean more than serious plus hiking. They're off by default: see tt_cross_layers.

    x ← x₀ · (Wx + c) + x

Training minimizes, over every profile shown while browsing:

    BCE(P(like), liked)  +  λ · BCE(P(like) · P(likes back), matched)  +  penalties

- The second part skips likes nobody has answered, since they aren't a no, and counts the answered
  ones extra to make up for it. The paper only skips them, but there nearly every like got an answer.
- Answers are never trained on alone, because only people who were liked get to answer. Predicting the
  whole match uses every pair (Ma et al. 2018, ESMM).
- Each step swaps some people's ID for a shared "unknown" one. That teaches the towers to work from the
  profile alone, which is how newcomers are scored.
- It may use displayed traits, sides and swipes. Never read u, w, vibes, P, Q or the decisions.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import logsigmoid, softplus

from rankers.base import MarketState, Ranker, Swipes
from sim.config import Config
from sim.preferences import OTHER, SIDES


@dataclass
class Ratings:
    """What one side did while browsing, and how it was answered: (n, n_other) yes/no tables."""

    seen: np.ndarray
    liked: np.ndarray
    answered: np.ndarray
    matched: np.ndarray


class Tower:
    def __init__(self, n: int, features: int, zero_output: bool, cfg: Config, rng) -> None:
        def random(*shape, sd):
            return sd * torch.randn(shape, generator=rng)

        self.n, self.cfg, self.rng = n, cfg, rng
        self.known = torch.zeros(n, dtype=torch.bool)  # who has any history to learn from
        width = cfg.tt_id_dims + features
        self.ids = random(n + 1, cfg.tt_id_dims, sd=0.3)  # the last row is "unknown"
        self.cross = [
            (random(width, width, sd=0.01), torch.zeros(width)) for _ in range(cfg.tt_cross_layers)
        ]
        self.out = random(width, 1 + cfg.tt_dims, sd=0 if zero_output else 0.3)
        self.out[:, 0] = 0
        self.params = [self.ids, self.out, *(p for layer in self.cross for p in layer)]
        for p in self.params:
            p.requires_grad_()

    def _run(self, ids: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        start = x = torch.cat([ids, features], dim=1)
        for w, c in self.cross:
            x = start * (x @ w + c) + x
        return x @ self.out

    def __call__(self, features: torch.Tensor, hide: float) -> tuple[torch.Tensor, torch.Tensor]:
        """(numbers per person, penalty). Column 0 is a plain average (pickiness or popularity) and
        the rest is taste or vibe. `hide` is the share of people treated as unknown this time.

        The penalty is on how far a person is from what their profile alone would give. So people
        start out as their profile suggests, and swipes have to argue them away from it."""
        profile_only = self._run(self.ids[-1:].expand(self.n, -1), features)
        apart = (self._run(self.ids[:-1], features) - profile_only) * self.known[:, None]
        penalty = self.cfg.tt_average_penalty / 2 * (apart[:, 0] ** 2).sum()
        penalty = penalty + self.cfg.tt_taste_penalty / 2 * (apart[:, 1:] ** 2).sum()
        keep = torch.rand(self.n, generator=self.rng) >= hide
        return profile_only + apart * keep[:, None], penalty


class TwoTowerModel:
    def __init__(
        self,
        traits: dict[str, np.ndarray],
        rng: np.random.Generator,
        cfg: Config,
        use_ids: bool = True,
        use_traits: bool = True,
    ) -> None:
        torch.set_num_threads(1)  # experiments already run one market per core
        self.cfg, self.use_ids = cfg, use_ids
        self.rng = torch.Generator().manual_seed(int(rng.integers(2**31)))
        n_a, n_b = (len(traits[s]) for s in SIDES)
        self.n, self.rows = n_a + n_b, {"a": slice(0, n_a), "b": slice(n_a, n_a + n_b)}

        side = np.repeat([[1.0], [-1.0]], [n_a, n_b], axis=0)
        both = np.concatenate([traits[s] for s in SIDES])
        both = (both - both.mean(axis=0)) / both.std(axis=0)
        inputs = np.hstack([side, both * use_traits])
        self.features = torch.tensor(inputs, dtype=torch.float32)

        width = inputs.shape[1]
        # The rater tower starts at zero, so before any swipes everyone looks the same.
        self.rater = Tower(self.n, width + 1, True, cfg, self.rng)
        self.profile = Tower(self.n, width, False, cfg, self.rng)
        self.base = torch.zeros(1, requires_grad=True)
        params = [self.base, *self.rater.params, *self.profile.params]
        self.optimizer = torch.optim.Adam(params, cfg.tt_learning_rate)

    def _logits(self, hide: float = 0) -> tuple[dict[tuple[str, bool], torch.Tensor], torch.Tensor]:
        """{(side, answering): (n, n_other) logits of that side liking the other}, and the penalty."""
        profile, penalty = self.profile(self.features, hide)
        out = {}
        for answering in (False, True):
            flag = torch.full((self.n, 1), 1.0 if answering else -1.0)
            rater, extra = self.rater(torch.cat([self.features, flag], dim=1), hide)
            penalty = penalty + extra
            for s in SIDES:
                r, p = rater[self.rows[s]], profile[self.rows[OTHER[s]]]
                out[s, answering] = self.base + r[:, :1] + p[:, 0] + r[:, 1:] @ p[:, 1:].T
        return out, penalty

    def fit(self, ratings: dict[str, Ratings], steps: int) -> None:
        """Continue training from the current numbers, on everything logged so far."""
        n_shown = int(sum(r.seen.sum() for r in ratings.values()))
        if not n_shown:
            return
        if self.use_ids:
            rated = [
                r.seen.any(axis=1) | ratings[OTHER[s]].answered.any(axis=0)
                for s, r in ratings.items()
            ]
            shown = [ratings[OTHER[s]].seen.any(axis=0) for s in SIDES]
            self.rater.known = torch.tensor(np.concatenate(rated))
            self.profile.known = torch.tensor(np.concatenate(shown))

        def on(pairs, *tables):
            return torch.tensor(np.flatnonzero(pairs)), *(
                torch.tensor(t[pairs], dtype=torch.float32) for t in tables
            )

        rows = {}
        for s, r in ratings.items():
            # A pass can't become a match, so only unanswered likes are missing from the second loss.
            # The answered ones stand in for them, or likes would look rarer than they are.
            weight = np.where(r.answered, r.liked.sum() / max(r.answered.sum(), 1), 1.0)
            settled = r.seen & (~r.liked | r.answered)
            rows[s] = on(r.seen, r.liked), on(settled, r.matched, weight)
        cfg = self.cfg
        for _ in range(steps):
            logits, penalty = self._logits(cfg.tt_unknown_share)
            like_loss = match_loss = 0
            for s, ((shown, liked), (settled, matched, weight)) in rows.items():
                like, back = logits[s, False].reshape(-1), logits[OTHER[s], True].T.reshape(-1)
                like_loss += softplus(like[shown]).sum() - liked @ like[shown]
                match = logsigmoid(like[settled]) + logsigmoid(back[settled])
                no_match = torch.log(-torch.expm1(match.clamp(max=-1e-6)))
                match_loss -= weight @ (matched * match + (1 - matched) * no_match)
            size = sum((p**2).sum() for t in (self.rater, self.profile) for p in t.params)
            loss = like_loss + cfg.tt_match_weight * match_loss
            loss = (loss + penalty + cfg.tt_weight_penalty / 2 * size) / n_shown
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    @torch.no_grad()
    def all_logits(self) -> dict[tuple[str, bool], np.ndarray]:
        return {k: v.numpy().astype(float) for k, v in self._logits()[0].items()}

    def like_logits(self, side: str) -> np.ndarray:
        return self.all_logits()[side, False]

    def back_logits(self, side: str) -> np.ndarray:
        """How likely each person on `side` is to like each candidate back."""
        return self.all_logits()[side, True]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(x / 2))


class TwoTowerRanker(Ranker):
    name = "two_tower"
    use_ids = use_traits = True

    def traits(self) -> dict[str, np.ndarray]:
        return {"a": self.world.a.traits, "b": self.world.b.traits}

    def reset(self, world, rng) -> None:
        super().reset(world, rng)
        self.ratings = {
            s: Ratings(*np.zeros((4, world.n(s), world.n(OTHER[s])), bool)) for s in SIDES
        }
        self.model = TwoTowerModel(self.traits(), rng, world.cfg, self.use_ids, self.use_traits)
        self._guess()

    def _guess(self) -> None:
        self.guess = {k: _sigmoid(x) for k, x in self.model.all_logits().items()}

    def observe(self, swipes: Swipes) -> None:
        """Every night: add the day's swipes, then keep training from yesterday's numbers."""
        for i, s in enumerate(SIDES):
            mine = swipes.side == i
            browsing, answering = mine & ~swipes.answering, mine & swipes.answering
            pair = swipes.swiper[browsing], swipes.target[browsing]
            self.ratings[s].seen[pair] = True
            self.ratings[s].liked[pair] = swipes.liked[browsing]
            # An answer belongs to the like it answers: target liked swiper first.
            pair = swipes.target[answering], swipes.swiper[answering]
            self.ratings[OTHER[s]].answered[pair] = True
            self.ratings[OTHER[s]].matched[pair] = swipes.liked[answering]
        self.model.fit(self.ratings, self.world.cfg.tt_steps)
        self._guess()

    def chances(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """The model's guess that each person on `side` likes each candidate, and is liked back."""
        return self.guess[side, False], self.guess[OTHER[side], True].T

    def scores(self, side: str, state: MarketState) -> np.ndarray:
        like, back = self.chances(side)
        # The noise only breaks ties: on day 0 the model thinks everyone is the same.
        return like * back + 1e-9 * self.rng.random(like.shape)


class IdsOnlyTwoTower(TwoTowerRanker):
    """Ignores profiles, so early on it can only send everyone to the same popular people."""

    name = "two_tower_ids"
    use_traits = False


class ShuffledProfilesTwoTower(TwoTowerRanker):
    """A control: everyone has some other person's profile, so profiles say nothing.

    Any profile makes people's lists differ, which spreads likes out. What the real model makes beyond
    this one is what the information on profiles is worth.
    """

    name = "two_tower_shuffled"

    def traits(self) -> dict[str, np.ndarray]:
        return {s: self.rng.permutation(t) for s, t in super().traits().items()}


class TraitsOnlyTwoTower(TwoTowerRanker):
    """Treats everyone as a newcomer: profiles, but no memory of any one person."""

    name = "two_tower_traits"
    use_ids = False
