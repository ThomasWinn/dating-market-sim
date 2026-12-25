from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rankers.baselines import RandomRanker
from sim.config import Config, classroom, symmetric
from sim.market import Inbox, Log, Market, simulate
from sim.metrics import summarize
from sim.preferences import build_world
from sim.runner import RANKERS

CFG = Config(n_a=240, n_b=160, days=10)


@pytest.fixture(scope="module")
def run():
    world = build_world(CFG, seed=0)
    res = simulate(world, RandomRanker())
    browse, inbox = res.to_frames()
    return world, res, browse, inbox


def test_nobody_is_shown_the_same_person_twice(run):
    _, _, browse, _ = run
    assert not browse.duplicated(["side", "viewer", "shown"]).any()


def test_nobody_is_shown_someone_waiting_in_their_inbox(run):
    _, _, browse, inbox = run
    # In classroom mode a like sent on day d sits in the inbox on day d + 1 only.
    waiting = inbox.assign(day=inbox.day_sent + 1)[["side", "recipient", "sender", "day"]]
    waiting.columns = ["side", "viewer", "shown", "day"]
    assert browse.merge(waiting, on=["side", "viewer", "shown", "day"]).empty


def test_nobody_is_shown_someone_they_already_reviewed(run):
    _, _, browse, inbox = run
    reviewed = inbox[inbox.day_reviewed >= 0][["side", "recipient", "sender", "day_reviewed"]]
    reviewed.columns = ["side", "viewer", "shown", "day_reviewed"]
    both = browse.merge(reviewed, on=["side", "viewer", "shown"])
    assert (both.day < both.day_reviewed).all()  # browsing earlier is fine; later is not


def test_daily_likes_respect_the_cap(run):
    _, _, browse, _ = run
    assert browse.groupby(["day", "side", "viewer"]).liked.sum().max() <= CFG.like_cap


def test_reviews_respect_attention_budget(run):
    world, _, _, inbox = run
    reviewed = inbox[inbox.day_reviewed >= 0]
    per_day = reviewed.groupby(["day_reviewed", "side", "recipient"]).size().reset_index(name="k")
    for side, people in enumerate((world.a, world.b)):
        mine = per_day[per_day.side == side]
        assert len(mine) and (mine.k <= people.attention[mine.recipient]).all()


def test_classroom_reviews_only_yesterdays_likes(run):
    _, _, _, inbox = run
    reviewed = inbox[inbox.day_reviewed >= 0]
    assert (reviewed.day_reviewed - reviewed.day_sent == 1).all()


def test_every_like_is_accounted_for_once(run):
    _, _, browse, inbox = run
    assert len(inbox) == browse.liked.sum()


def test_matches_are_mutual_likes(run):
    world, res, _, inbox = run
    a, b = np.nonzero(res.matched)
    assert len(a) > 0
    # Somebody liked first, and the other one liked back.
    a_first = world.DA[a, b] & world.DB_back[b, a]
    b_first = world.DB[b, a] & world.DA_back[a, b]
    assert (a_first | b_first).all()
    # ...and each one came from a like-back in somebody's inbox.
    backs = inbox[inbox.liked_back]
    pairs = set(
        zip(
            np.where(backs.side == 0, backs.recipient, backs.sender),
            np.where(backs.side == 0, backs.sender, backs.recipient),
        )
    )
    assert pairs == set(zip(a, b))


def test_browse_log_marks_matches(run):
    _, res, browse, _ = run
    a = np.where(browse.side == 0, browse.viewer, browse.shown)
    b = np.where(browse.side == 0, browse.shown, browse.viewer)
    np.testing.assert_array_equal(browse.matched, res.matched[a, b])


def test_same_seed_same_run():
    world = build_world(CFG, seed=3)
    one, two = simulate(world, RandomRanker()), simulate(world, RandomRanker())
    np.testing.assert_array_equal(one.matched, two.matched)


@pytest.mark.parametrize("side", ["a", "b"])
def test_random_ranker_realizes_target_like_rates(side, run):
    world, res, _, _ = run
    people = world.a if side == "a" else world.b
    assert summarize(world, res)[f"{side}_like_rate"] == pytest.approx(
        people.like_rate.mean(), abs=0.03
    )


def test_likes_are_accepted_at_the_real_rate_in_a_run():
    worlds = (build_world(Config(), seed) for seed in range(3))
    rows = pd.DataFrame([summarize(w, simulate(w, RandomRanker())) for w in worlds]).mean()
    assert rows.a_accept_rate == pytest.approx(0.406, abs=0.03)  # Celdir et al.
    assert rows.b_accept_rate == pytest.approx(0.092, abs=0.015)


def test_symmetric_market_gives_symmetric_sides():
    cfg = symmetric(replace(CFG, n_a=300, n_b=300))
    # Zero-match share is noisy per seed (SD ~1.5 points), so average 8 seeds, not 3.
    worlds = (build_world(cfg, seed) for seed in range(8))
    rows = pd.DataFrame([summarize(w, simulate(w, RandomRanker())) for w in worlds]).mean()
    # Absolute tolerances in each metric's own units (zero_match_pct is in percent).
    tolerance = {
        "like_rate": 0.02,
        "views_per_user_day": 0.1,
        "gini_likes_received": 0.02,
        "gini_matches": 0.03,
        "zero_match_pct": 1.5,
        "dead_like_share": 0.015,
    }
    for metric, tol in tolerance.items():
        assert rows[f"a_{metric}"] == pytest.approx(rows[f"b_{metric}"], abs=tol), metric


def test_classroom_preset_keeps_exposure_under_30_percent():
    world = build_world(classroom(500), seed=0)
    res = simulate(world, RandomRanker())
    for side in "ab":
        assert res.exposure[side].mean() <= 0.30


def test_already_matched_likes_dont_use_attention():
    """If A and B liked each other the same day, side A reviews first and they match. B's copy
    of A's like is then resolved: B shouldn't spend attention on it."""
    world = build_world(CFG, seed=0)
    m = Market(world, RandomRanker())
    budget = world.b.attention[0]
    senders = np.arange(budget + 1)  # one more like than B0 can read
    m.inbox["b"] = Inbox(np.zeros(len(senders), int), senders, np.zeros(len(senders), int))
    m.matched[0, 0] = True  # A0 and B0 already matched
    m.review(day=1)
    log = pd.DataFrame(Log._join(m.log.inbox))
    reviewed = log[log.day_reviewed >= 0]
    assert 0 not in set(reviewed.sender)  # the resolved like was dropped, not read
    assert len(reviewed) == budget  # and B0 still read a full budget of other likes


@pytest.mark.parametrize("name", RANKERS)
def test_every_ranker_runs_with_uneven_sides(name):
    world = build_world(Config(n_a=90, n_b=40, days=4), seed=0)
    res = simulate(world, RANKERS[name]())
    assert res.matched.shape == (90, 40)
    browse = pd.DataFrame(res.browse)
    for side, viewers, shown in ((0, 90, 40), (1, 40, 90)):
        mine = browse[browse.side == side]
        assert mine.viewer.max() < viewers and mine.shown.max() < shown
    assert summarize(world, res)["matches"] == res.matched.sum() > 0


def test_symmetric_evens_out_the_headcount():
    cfg = symmetric(Config(n_a=600, n_b=400))
    assert (cfg.n_a, cfg.n_b) == (500, 500)


def test_rankers_are_told_which_swipes_answer_a_like():
    world, days = build_world(CFG, seed=0), []
    ranker = RandomRanker()
    ranker.observe = days.append
    res = simulate(world, ranker)
    for day, swipes in enumerate(days):
        assert swipes.answering.sum() == (res.inbox["day_reviewed"] == day).sum()
        assert (~swipes.answering).sum() == (res.browse["day"] == day).sum()
