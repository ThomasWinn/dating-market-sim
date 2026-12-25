import json

import numpy as np
import pytest

from rankers.base import Ranker
from rankers.baselines import PopularityRanker, RandomRanker, ReciprocalOracle
from rankers.elo import EloRanker
from rankers.mf import MFRanker
from rankers.recon import ReconRanker
from rankers.two_tower import TwoTowerRanker
from sim.config import AGE_RANGE, TRAITS, Config, LifeConfig
from sim.market import simulate
from sim.metrics import summarize
from sim.preferences import OTHER, SIDES, build_world, hidden_fit, visible_fit
from sim.replay import CATALOG, build_replay, export, midrank_percentile
from sim.runner import RANKERS

CFG = Config(n_a=72, n_b=48, days=4)
AVAILABLE = [name for name, _, _ in CATALOG if name in RANKERS]


@pytest.fixture(scope="module")
def world():
    return build_world(CFG, seed=0)


def columns(replay: dict) -> dict[str, np.ndarray]:
    return {k: np.array(v) for k, v in replay["browse"].items()}


def test_midrank_percentile_averages_ties():
    pct = midrank_percentile(np.array([10, 40, 20, 30]))
    np.testing.assert_allclose(pct, [0.125, 0.875, 0.375, 0.625])
    np.testing.assert_allclose(midrank_percentile(np.full(4, 1500.0)), [0.5] * 4)


@pytest.mark.parametrize("name", AVAILABLE)
def test_recording_reasons_does_not_change_the_run(world, name):
    plain, rep = simulate(world, RANKERS[name]()), build_replay(world, RANKERS[name]())
    for table in ("browse", "inbox"):
        for k, v in getattr(plain, table).items():
            np.testing.assert_array_equal(rep[table][k], v.astype(int))


@pytest.mark.parametrize("name", AVAILABLE)
def test_summary_matches_summarize(world, name):
    want = summarize(world, simulate(world, RANKERS[name]()))
    assert build_replay(world, RANKERS[name]())["summary"] == {
        k: pytest.approx(want[k]) for k in ("matches", "zero_match_pct", "dead_like_share")
    }


def test_popularity_reason_is_likes_received_before_today(world):
    b = columns(build_replay(world, PopularityRanker()))
    for i in np.flatnonzero(b["day"] == 2)[::50]:
        earlier = (b["day"] < 2) & (b["side"] == b["side"][i]) & (b["shown"] == b["shown"][i])
        assert b["r1"][i] == b["liked"][earlier].sum()


def test_elo_reason_is_both_percentiles_that_morning(world):
    ranker, morning = EloRanker(), []
    observe = ranker.observe

    def keep_then_observe(swipes):
        morning.append({s: ranker.rating[s].copy() for s in SIDES})
        observe(swipes)

    ranker.observe = keep_then_observe
    b = columns(build_replay(world, ranker))
    for i in np.flatnonzero((b["day"] == 3) & (b["side"] == 1))[::50]:
        me, them = (midrank_percentile(morning[3][s]) for s in ("b", "a"))
        assert b["r1"][i] == pytest.approx(me[b["viewer"][i]], abs=1e-4)
        assert b["r2"][i] == pytest.approx(them[b["shown"][i]], abs=1e-4)


def test_reciprocal_reason_is_both_true_chances(world):
    b = build_replay(world, ReciprocalOracle())["browse"]
    i = b["side"].index(1)  # a viewer on side B: catches a missing transpose
    v, s = b["viewer"][i], b["shown"][i]
    assert b["r1"][i] == pytest.approx(world.Q[v, s], abs=1e-4)
    assert b["r2"][i] == pytest.approx(world.P_back[s, v], abs=1e-4)


@pytest.mark.parametrize("kind", [MFRanker, TwoTowerRanker])
def test_learned_reason_is_both_guesses_that_morning(kind, world):
    ranker, morning = kind(), {}
    scores = ranker.scores

    def keep(side, state):
        morning[state.day, side] = scores(side, state)
        return morning[state.day, side]

    ranker.scores = keep
    b = columns(build_replay(world, ranker))
    rows = np.flatnonzero(b["day"] == CFG.days - 1)
    for i in np.random.default_rng(0).choice(rows, 10, replace=False):
        score = morning[CFG.days - 1, SIDES[b["side"][i]]][b["viewer"][i], b["shown"][i]]
        assert b["r1"][i] * b["r2"][i] == pytest.approx(score, abs=1e-3)


def test_recon_reason_uses_both_directions(world):
    ranker, morning = ReconRanker(), {}
    scores = ranker.scores

    def keep(side, state):
        morning[state.day, side] = scores(side, state)
        return morning[state.day, side]

    ranker.scores = keep
    b = columns(build_replay(world, ranker))
    known = np.array([x is not None and y is not None for x, y in zip(b["r1"], b["r2"])])
    rows = np.flatnonzero((b["day"] == CFG.days - 1) & known)
    for i in np.random.default_rng(0).choice(rows, 10, replace=False):
        r1, r2 = b["r1"][i], b["r2"][i]
        score = morning[CFG.days - 1, SIDES[b["side"][i]]][b["viewer"][i], b["shown"][i]]
        assert (2 * r1 * r2 / (r1 + r2) if r1 + r2 else 0) == pytest.approx(score, abs=1e-3)


def test_recon_reason_is_missing_until_someone_has_liked_anyone(world):
    replay = build_replay(world, ReconRanker())
    browse, inbox = replay["browse"], replay["inbox"]
    first_like = {}  # (side, person) -> day of their first like, sent or given back
    likes = [
        *zip(browse["side"], browse["viewer"], browse["day"], browse["liked"]),
        *zip(inbox["side"], inbox["recipient"], inbox["day_reviewed"], inbox["liked_back"]),
    ]
    for side, person, day, liked in likes:
        if liked:
            first_like[side, person] = min(day, first_like.get((side, person), day))

    rows = zip(*(browse[k] for k in ("side", "viewer", "shown", "day", "r1", "r2")))
    for side, viewer, shown, day, r1, r2 in rows:
        assert (r1 is None) == (first_like.get((side, viewer), 99) >= day)
        assert (r2 is None) == (first_like.get((1 - side, shown), 99) >= day)


def test_replay_says_which_world_it_came_from(world):
    replay = build_replay(world, RandomRanker())
    assert (replay["n"], replay["seed"]) == ([72, 48], 0)


def test_every_profile_shown_says_how_well_it_fits(world):
    b = columns(build_replay(world, RandomRanker()))
    for side in (0, 1):
        viewers, others = (getattr(world, s) for s in (SIDES[side], OTHER[SIDES[side]]))
        i = np.flatnonzero(b["side"] == side)[7]
        for column, fit in (("profile_fit", visible_fit), ("hidden_fit", hidden_fit)):
            row = fit(viewers, others)[b["viewer"][i]]
            assert b[column][i] == pytest.approx((row <= row[b["shown"][i]]).mean(), abs=0.02)


def test_only_exploring_rankers_have_exploration_slots(world):
    assert build_replay(world, PopularityRanker())["explore_slots"] == [9]
    assert build_replay(world, RandomRanker())["explore_slots"] == []


class Stub(Ranker):
    name = "random"

    def scores(self, side, state):
        raise NotImplementedError


class Broken(Stub):
    def scores(self, side, state):
        raise ValueError("bug")


def test_people_file_describes_everyone(tmp_path):
    export(tmp_path, CFG, 0, {"random": RandomRanker})
    people = json.loads((tmp_path / "people.json").read_text())
    assert (people["n"], people["days"], people["seed"]) == ([72, 48], 4, 0)
    assert people["traits"] == list(TRAITS)
    assert people["age_range"] == list(AGE_RANGE)
    assert [r["name"] for r in people["rankers"] if r["available"]] == ["random"]
    for s, n in zip(SIDES, (72, 48)):
        assert np.shape(people["sides"][s]["traits"]) == (n, len(TRAITS))
        assert len(people["sides"][s]["appeal"]) == n


def test_people_file_has_each_persons_results_under_every_ranker(tmp_path, world):
    export(tmp_path, CFG, 0, {"random": RandomRanker, "popularity": PopularityRanker})
    results = json.loads((tmp_path / "people.json").read_text())["results"]
    assert list(results) == ["random", "popularity"]
    res = simulate(world, PopularityRanker())
    mine = results["popularity"]
    assert mine["summary"]["matches"] == res.matched.sum()
    assert mine["matches"] == [res.matched.sum(1).tolist(), res.matched.sum(0).tolist()]
    for side in (0, 1):
        n = (72, 48)[side]
        to_me = res.browse["side"] == 1 - side
        shown = np.bincount(res.browse["shown"][to_me], minlength=n)
        likes = np.bincount(res.browse["shown"][to_me & res.browse["liked"]], minlength=n)
        assert mine["shown"][side] == shown.tolist()
        assert mine["likes"][side] == likes.tolist()


def test_replay_says_who_came_and_went(tmp_path):
    cfg = Config(n_a=120, n_b=80, days=8, life=LifeConfig())
    world = build_world(cfg, 0)
    replay, res = build_replay(world, RandomRanker()), simulate(world, RandomRanker())
    life = replay["life"]
    export(tmp_path, cfg, 0, {"random": RandomRanker})
    assert json.loads((tmp_path / "people.json").read_text())["join_day"] == cfg.life.join_day
    for i, s in enumerate(SIDES):
        assert life["joined"][i] == res.life.joined[s].tolist()
        assert life["left"][i] == res.life.left[s].tolist()
        assert life["why"][i] == res.life.why[s].tolist()
    assert life["chats"] == {k: v.tolist() for k, v in res.life.chats.items()}
    assert replay["summary"]["chats"] == sum(life["chats"]["talked"])
    json.dumps(replay)  # no numpy numbers left behind


def test_the_basic_market_has_no_life_in_its_replay(world):
    assert "life" not in build_replay(world, RandomRanker())


def test_stub_is_unavailable_and_its_old_file_is_removed(tmp_path):
    assert export(tmp_path, CFG, 0, {"random": RandomRanker})["random"] is True
    assert (tmp_path / "random.json").exists()
    assert export(tmp_path, CFG, 0, {"random": Stub}) == {n: False for n, _, _ in CATALOG}
    assert [p.name for p in tmp_path.iterdir()] == ["people.json"]


def test_a_real_bug_is_not_hidden(tmp_path):
    with pytest.raises(ValueError, match="bug"):
        export(tmp_path, CFG, 0, {"random": Broken})
