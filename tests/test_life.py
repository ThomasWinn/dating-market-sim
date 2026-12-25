from dataclasses import replace

import numpy as np
import pytest

from rankers.baselines import PopularityRanker, RandomRanker
from sim.config import Config, LifeConfig
from sim.life import COUPLE, QUIT, STAYED, Life, talk_probs
from sim.market import Market, simulate
from sim.metrics import summarize
from sim.preferences import build_world

CFG = Config(n_a=240, n_b=160, days=10, life=LifeConfig())
NOTHING = replace(LifeConfig(), newcomer_share=0.0, talk_rate=0.0, patience=None)


@pytest.fixture(scope="module")
def run():
    world = build_world(CFG, seed=0)
    return world, simulate(world, RandomRanker())


def test_life_with_every_switch_off_changes_nothing():
    off, on = (build_world(replace(CFG, life=life), seed=0) for life in (None, NOTHING))
    one, two = simulate(off, PopularityRanker()), simulate(on, PopularityRanker())
    np.testing.assert_array_equal(one.matched, two.matched)
    for key in one.browse:
        np.testing.assert_array_equal(one.browse[key], two.browse[key])
    assert one.life is None


def test_newcomers_do_nothing_and_are_shown_to_nobody_before_they_join(run):
    _, res = run
    b = res.browse
    for i, s in enumerate("ab"):
        joined, n = res.life.joined[s], len(res.life.joined[s])
        assert (joined > 0).sum() == round(CFG.life.newcomer_share * n)
        assert set(joined) == {0, CFG.life.join_day}
        mine = b["side"] == i
        assert (b["day"][mine] >= joined[b["viewer"][mine]]).all()
        assert (b["day"][~mine] >= joined[b["shown"][~mine]]).all()
        assert (joined[b["viewer"][mine]] > 0).any()  # and they do take part afterwards


def test_people_who_left_do_nothing_and_are_shown_to_nobody(run):
    _, res = run
    b, inbox = res.browse, res.inbox
    for i, s in enumerate("ab"):
        # left is the last day they were around. -1 = never left
        last = np.where(res.life.left[s] < 0, 99, res.life.left[s])
        assert (last < 99).any()
        mine = b["side"] == i
        assert (b["day"][mine] <= last[b["viewer"][mine]]).all()
        assert (b["day"][~mine] <= last[b["shown"][~mine]]).all()
        read = inbox["day_reviewed"] >= 0
        for who, on_side in (("recipient", inbox["side"] == i), ("sender", inbox["side"] != i)):
            rows = read & on_side
            assert (inbox["day_reviewed"][rows] <= last[inbox[who][rows]]).all()


def test_every_like_is_still_accounted_for_once(run):
    _, res = run
    assert len(res.inbox["side"]) == res.browse["liked"].sum()


def test_every_match_is_one_chat_record(run):
    _, res = run
    chats = res.life.chats
    assert set(zip(chats["a"], chats["b"])) == set(zip(*np.nonzero(res.matched)))
    assert len(chats["a"]) == res.matched.sum()


def test_couples_talked_first_and_leave_together(run):
    _, res = run
    life, chats = res.life, res.life.chats
    together = chats["couple"].astype(bool)
    assert together.any()
    assert chats["talked"][together].all()
    a, b, day = chats["a"][together], chats["b"][together], chats["day"][together]
    assert (life.left["a"][a] == day + CFG.life.chat_days).all()
    assert (life.left["b"][b] == day + CFG.life.chat_days).all()
    assert (life.why["a"][a] == COUPLE).all() and (life.why["b"][b] == COUPLE).all()
    # nobody is in two couples, and nobody left as a couple alone
    assert len(set(a)) == len(a) and len(set(b)) == len(b)
    assert (life.why["a"] == COUPLE).sum() == len(a) == (life.why["b"] == COUPLE).sum()


def test_quitters_had_a_dry_spell_as_long_as_their_patience(run):
    world, res = run
    draws = Life(world)
    for i, s in enumerate("ab"):
        quit_ = np.nonzero(res.life.why[s] == QUIT)[0]
        for person in quit_:
            last, dry = res.life.left[s][person], draws.patience[s][person]
            assert last - res.life.joined[s][person] + 1 >= dry
            got = (res.inbox["side"] == i) & (res.inbox["recipient"] == person)
            assert not (got & (res.inbox["day_sent"] > last - dry)).any()
            chats = res.life.chats
            assert not ((chats["ab"[i]] == person) & (chats["day"] > last - dry)).any()
    assert (res.life.why["a"] == QUIT).any()
    assert ((res.life.left["a"] < 0) == (res.life.why["a"] == STAYED)).all()


def test_dry_spell_counts_whole_days_and_a_like_resets_it():
    cfg = replace(CFG, life=replace(NOTHING, patience=(2, 2)))
    life = Life(build_world(cfg, seed=0))
    nobody, everyone_but_0 = np.array([], int), np.arange(1, 240)
    women = np.arange(160)
    life.end_of_day(0, {"a": everyone_but_0, "b": women})
    assert life.here["a"].all()
    life.end_of_day(1, {"a": np.arange(240), "b": women})  # man 0 gets a like just in time
    assert life.here["a"].all()
    life.end_of_day(2, {"a": everyone_but_0, "b": women})
    life.end_of_day(3, {"a": everyone_but_0, "b": women})
    assert list(np.nonzero(~life.here["a"])[0]) == [0]
    assert life.left["a"][0] == 3 and life.why["a"][0] == QUIT
    life.end_of_day(4, {"a": nobody, "b": women})
    assert life.here["a"].sum() == 239  # one quiet day isn't enough for the rest


def test_a_newcomers_dry_spell_starts_when_they_join():
    cfg = replace(CFG, life=replace(LifeConfig(), patience=(2, 2), talk_rate=0.0))
    life = Life(build_world(cfg, seed=0))
    new = np.nonzero(life.joined["a"])[0]
    old = np.nonzero(life.joined["a"] == 0)[0]
    women = np.arange(160)
    for day in range(cfg.life.join_day + 1):
        life.end_of_day(day, {"a": old, "b": women})
    assert life.here["a"][new].all()
    life.end_of_day(cfg.life.join_day + 1, {"a": old, "b": women})
    assert not life.here["a"][new].any()


def test_talk_chance_hits_its_target_and_favors_pairs_who_both_like_each_other():
    world = build_world(CFG, seed=0)
    talk = talk_probs(world, 0.135)
    # How often random swiping makes each pair match, whoever goes first.
    likely = world.P * world.Q_back.T + world.Q.T * world.P_back - world.P * world.Q.T
    assert (talk * likely).sum() / likely.sum() == pytest.approx(0.135, abs=1e-6)
    mutual = world.P * world.Q.T
    top = mutual > np.quantile(mutual, 0.9)
    assert talk[top].mean() > 3 * talk[~top].mean()


def test_talk_rate_in_a_run_is_near_the_real_one():
    rows = []
    for seed in range(4):
        world = build_world(replace(Config(), life=LifeConfig()), seed)
        rows.append(summarize(world, simulate(world, RandomRanker())))
    share = sum(r["chats"] for r in rows) / sum(r["matches"] for r in rows)
    assert share == pytest.approx(0.135, abs=0.025)
    couples = sum(r["couples"] for r in rows) / sum(r["chats"] for r in rows)
    assert 0.08 < couples <= 0.22  # 19%, minus pairs where someone left first or time ran out


def test_every_ranker_faces_the_same_luck():
    world = build_world(CFG, seed=0)
    one, two = Life(world), Life(world)
    np.testing.assert_array_equal(one.talks, two.talks)
    np.testing.assert_array_equal(one.joined["b"], two.joined["b"])


def test_life_summary_counts_people(run):
    world, res = run
    row, life = summarize(world, res), res.life
    assert row["chats"] == life.chats["talked"].sum()
    assert row["couples"] == life.chats["couple"].sum()
    assert row["a_quit_pct"] == pytest.approx(100 * (life.why["a"] == QUIT).mean())
    # Matches per person after the join day, for newcomers and for everyone else.
    late = life.chats["day"] > CFG.life.join_day
    new_a, new_b = life.joined["a"] > 0, life.joined["b"] > 0
    got = new_a[life.chats["a"][late]].sum() + new_b[life.chats["b"][late]].sum()
    assert row["newcomer_matches"] == pytest.approx(got / (new_a.sum() + new_b.sum()))
    first = life.chats["day"] == CFG.life.join_day + 1
    got_first = new_a[life.chats["a"][first]].sum() + new_b[life.chats["b"][first]].sum()
    assert row["newcomer_first_day"] == pytest.approx(got_first / (new_a.sum() + new_b.sum()))
    regular = 2 * late.sum() - got
    assert row["regular_matches"] == pytest.approx(regular / ((~new_a).sum() + (~new_b).sum()))


def test_without_life_the_summary_has_no_life_numbers():
    world = build_world(replace(CFG, life=None), seed=0)
    assert "chats" not in summarize(world, simulate(world, RandomRanker()))


def test_market_never_shows_a_life_ranker_who_is_missing():
    """Rankers only see who's around through `eligible`, so check the mask they're given."""
    world = build_world(CFG, seed=0)
    ranker, seen = RandomRanker(), []
    lists = ranker.lists

    def spy(side, state, eligible, k):
        seen.append((state.day, side, eligible.any(axis=0).copy(), eligible.any(axis=1).copy()))
        return lists(side, state, eligible, k)

    ranker.lists = spy
    market = Market(world, ranker)
    market.run()
    for day, side, candidates, viewers in seen:
        other = "b" if side == "a" else "a"
        for s, mask in ((other, candidates), (side, viewers)):
            assert not mask[market.life.joined[s] > day].any()
