import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";

import {
  chatOf,
  crowdLayout,
  defaultPicks,
  indexReplay,
  matchCounts,
  personHistory,
  reasonText,
  sampleLikes,
  statsThrough,
} from "./replay.js";

// Two men and three women, two days, then the review-only day 2. Nothing ever happens to B2.
// Day 0: A0 likes B0. A1 likes B0. B1 is shown A0 and passes.
// Day 1: B0 reads A0's like and likes back (a match). A1's like goes unread. A0 likes B1.
// Day 2: B1 reads A0's like and declines.
const PEOPLE = {
  n: [2, 3],
  days: 2,
  seed: 0,
};
const raw = () => ({
  n: [2, 3],
  seed: 0,
  ranker: "popularity",
  explore_slots: [9],
  browse: {
    day: [0, 0, 0, 1],
    side: [0, 0, 1, 0],
    viewer: [0, 1, 1, 0],
    shown: [0, 0, 0, 1],
    position: [0, 0, 0, 0],
    liked: [1, 1, 0, 1],
    r1: [3, 3, 1, 0],
    r2: [0, 0, 0, 0],
    profile_fit: [0.9, 0.5, 0.5, 0.1],
    hidden_fit: [0.2, 0.5, 0.5, 0.8],
  },
  inbox: {
    side: [1, 1, 1],
    recipient: [0, 0, 1],
    sender: [0, 1, 0],
    day_sent: [0, 0, 1],
    day_reviewed: [1, -1, 2],
    liked_back: [1, 0, 0],
  },
});
const replay = () => indexReplay(raw(), PEOPLE);

function assertStats(got, matches, zeroMatchPct, unreadPct) {
  assert.equal(got.matches, matches);
  assert.ok(Math.abs(got.zeroMatchPct - zeroMatchPct) < 0.01, `no match: ${got.zeroMatchPct}`);
  assert.ok(Math.abs(got.unreadPct - unreadPct) < 0.01, `unread: ${got.unreadPct}`);
}

test("events land on the day they happen", () => {
  const r = replay();
  assert.deepEqual(r.likesByDay[0], [
    { side: 0, from: 0, to: 0 },
    { side: 0, from: 1, to: 0 },
  ]);
  assert.deepEqual(r.likesByDay[1], [{ side: 0, from: 0, to: 1 }]);
  assert.deepEqual(r.matchesByDay, [[], [{ side: 0, from: 0, to: 0 }], []]);
  assert.deepEqual(r.expiredByDay, [[], [{ side: 0, from: 1, to: 0 }], []]);
});

test("counters on each day", () => {
  const r = replay();
  assertStats(statsThrough(r, 0), 0, 100, 0);
  assertStats(statsThrough(r, 1), 1, 60, 50);
  assertStats(statsThrough(r, 2), 1, 60, 100 / 3);
});

test("going back a day leaves nothing behind", () => {
  const r = replay();
  statsThrough(r, 2);
  assertStats(statsThrough(r, 1), 1, 60, 50);
  assert.deepEqual(matchCounts(r, 2).map((c) => [...c]), [[1, 0], [1, 0, 0]]);
  assert.deepEqual(matchCounts(r, 0).map((c) => [...c]), [[0, 0], [0, 0, 0]]);
});

test("an unread like doesn't count as unread if the pair matched anyway", () => {
  // Both like each other on day 0. A reads first and matches; B's copy is never reviewed.
  const r = indexReplay(
    {
      n: [2, 3],
      seed: 0,
      ranker: "random",
      explore_slots: [],
      browse: {
        day: [0, 0], side: [0, 1], viewer: [0, 0], shown: [0, 0],
        position: [0, 0], liked: [1, 1], r1: [0, 0], r2: [0, 0],
        profile_fit: [0, 0], hidden_fit: [0, 0],
      },
      inbox: {
        side: [0, 1], recipient: [0, 0], sender: [0, 0],
        day_sent: [0, 0], day_reviewed: [1, -1], liked_back: [1, 0],
      },
    },
    PEOPLE,
  );
  assertStats(statsThrough(r, 1), 1, 60, 0);
  assert.deepEqual(r.expiredByDay[1], []);
  for (const side of [0, 1]) {
    const seen = personHistory(r, side, 0, 1).days[0].shown[0];
    assert.equal(seen.outcome, "matched");
  }
});

test("a person's history, by day", () => {
  const h = personHistory(replay(), 0, 0, 2);
  assert.deepEqual(h.days.map((d) => d.day), [0, 1]);
  assert.deepEqual(h.days[0].shown, [
    {
      id: 0,
      position: 0,
      outcome: "matched",
      reason: "3 people had liked them by that morning",
      profileFit: 0.9,
      hiddenFit: 0.2,
    },
  ]);
  assert.equal(h.matches, 1);

  const early = personHistory(replay(), 0, 0, 0).days;
  assert.equal(early.length, 1);
  assert.equal(early[0].shown[0].outcome, "waiting");
});

test("every outcome of being shown someone", () => {
  const outcome = (side, id, throughDay, onDay) =>
    personHistory(replay(), side, id, throughDay).days.find((d) => d.day === onDay).shown[0].outcome;
  assert.equal(outcome(1, 1, 2, 0), "passed");
  assert.equal(outcome(0, 1, 0, 0), "waiting");
  assert.equal(outcome(0, 1, 1, 0), "unread");
  assert.equal(outcome(0, 0, 1, 1), "waiting");
  assert.equal(outcome(0, 0, 2, 1), "declined");
  assert.equal(outcome(0, 0, 2, 0), "matched");
});

test("likes received and read", () => {
  const h = personHistory(replay(), 1, 1, 2);
  assert.deepEqual([h.matches, h.likesReceived, h.likesRead], [0, 1, 1]);
  const b0 = personHistory(replay(), 1, 0, 2);
  assert.deepEqual([b0.matches, b0.likesReceived, b0.likesRead], [1, 2, 1]);
  assert.equal(personHistory(replay(), 1, 0, 0).likesRead, 0);
});

test("someone nothing happened to gets zeros", () => {
  const empty = raw();
  for (const table of [empty.browse, empty.inbox]) for (const k in table) table[k] = [];
  const h = personHistory(indexReplay(empty, PEOPLE), 0, 1, 2);
  assert.deepEqual(h, { days: [], likesReceived: 0, likesRead: 0, matches: 0 });
});

test("reasons in plain words", () => {
  const cases = [
    ["popularity", 42, 0, "42 people had liked them by that morning"],
    ["popularity", 1, 0, "1 person had liked them by that morning"],
    ["popularity", 0, 0, "0 people had liked them by that morning"],
    ["elo", 0.81, 0.79, "Similar ratings: you're at 81%, they're at 79%"],
    ["reciprocal_oracle", 0.5, 0.2, "50% chance you like them × 20% they like you back = 10%"],
    ["mf", 0.5, 0.2, "Our guess: 50% chance you like them × 20% they like you back = 10%"],
    ["two_tower", 0.5, 0.2, "Our guess: 50% chance you like them × 20% they like you back = 10%"],
    ["one_sided_oracle", 0.5, 0, "50% chance you like them"],
    ["recon", 0.4, 0.1, "They fit your type 40%, you fit theirs 10%: 16% combined"],
    ["recon", 0, 0, "They fit your type 0%, you fit theirs 0%: 0% combined"],
    ["recon", null, 0.1, "You fit their type 10%. You haven't liked anyone yet"],
    ["recon", 0.4, null, "They fit your type 40%. They haven't liked anyone yet"],
    ["recon", null, null, "Random draw: neither of you has liked anyone yet"],
    ["random", 0, 0, "Random draw"],
  ];
  for (const [ranker, r1, r2, want] of cases) assert.equal(reasonText(ranker, r1, r2, false), want);
  assert.equal(reasonText("elo", 0.81, 0.1, true), "Random exploration slot");
});

test("only the exploration slot is labelled as one", () => {
  const r = raw();
  r.browse.position = [9, 0, 0, 0];
  assert.equal(
    personHistory(indexReplay(r, PEOPLE), 0, 0, 0).days[0].shown[0].reason,
    "Random exploration slot",
  );
});

test("the most appealing person stands in the middle of their crowd", () => {
  const dist = (xyz, i, cx) => Math.hypot(xyz[3 * i] - cx, xyz[3 * i + 2]);
  for (const [side, cx] of [[0, -16], [1, 16]]) {
    const xyz = crowdLayout([0.1, 0.9, 0.5], side, 3);
    assert.ok(dist(xyz, 1, cx) < dist(xyz, 2, cx));
    assert.ok(dist(xyz, 2, cx) < dist(xyz, 0, cx));
  }
});

test("crowds of any size stay apart and in view", () => {
  for (const n of [500, 2000]) {
    const appeal = Array.from({ length: n }, (_, i) => i / n);
    const xs = [0, 1].map((side) => [...crowdLayout(appeal, side, n)].filter((_, i) => i % 3 === 0));
    assert.ok(Math.max(...xs[0]) < -3 && Math.min(...xs[1]) > 3, `${n} per side overlap`);
    assert.ok(Math.min(...xs[0]) > -30 && Math.max(...xs[1]) < 30, `${n} per side out of view`);
  }
});

test("the smaller side makes a smaller crowd, packed just as tightly", () => {
  const width = (n, largest) =>
    Math.max(...crowdLayout(Array.from({ length: n }, (_, i) => i / n), 1, largest)) - 16;
  assert.ok(Math.abs(width(800, 1200) / width(1200, 1200) - Math.sqrt(800 / 1200)) < 0.02);
});

test("a run from a different export is refused", () => {
  assert.throws(() => indexReplay({ ...raw(), seed: 1 }, PEOPLE), /different export/);
  assert.throws(() => indexReplay({ ...raw(), n: [3, 2] }, PEOPLE), /different export/);
});

test("sampling is capped, even and repeatable", () => {
  const likes = Array.from({ length: 1000 }, (_, i) => ({ side: 0, from: i, to: 0 }));
  assert.equal(sampleLikes(likes.slice(0, 10), 250).length, 10);
  const got = sampleLikes(likes, 250);
  assert.equal(got.length, 250);
  assert.equal(new Set(got.map((l) => l.from)).size, 250);
  assert.ok(got.at(-1).from >= 990);
  assert.deepEqual(sampleLikes(likes, 250), got);
});

test("default picks fall back to what's available", () => {
  const names = ["random", "popularity", "elo", "reciprocal_oracle"];
  const only = (...ok) => names.map((name) => ({ name, available: ok.includes(name) }));
  assert.deepEqual(defaultPicks(only(...names)), ["reciprocal_oracle", "popularity"]);
  assert.deepEqual(defaultPicks(only("random", "elo", "reciprocal_oracle")), ["reciprocal_oracle", "random"]);
  assert.deepEqual(defaultPicks(only("popularity", "elo")), ["elo", "popularity"]);
  assert.deepEqual(defaultPicks(only("elo")), ["elo", "elo"]);
  assert.equal(defaultPicks(only()), null);
});

const DATA = new URL("./data/", import.meta.url);
const load = (name) => JSON.parse(readFileSync(new URL(`${name}.json`, DATA)));
test(
  "final counters equal the simulator's summary, for every exported algorithm",
  { skip: !existsSync(new URL("people.json", DATA)) && "run experiments/export_replay.py first" },
  () => {
    const people = load("people");
    const names = people.rankers.filter((r) => r.available).map((r) => r.name);
    assert.ok(names.length > 0);
    for (const name of names) {
      const { summary, ...rest } = load(name);
      const got = statsThrough(indexReplay(rest, people), people.days);
      assertStats(got, summary.matches, summary.zero_match_pct, 100 * summary.dead_like_share);
      assert.equal(people.results[name].summary.matches, summary.matches);
    }
    const life = load("life/people");
    for (const { name } of life.rankers.filter((r) => r.available)) {
      const { summary, ...rest } = load(`life/${name}`);
      const got = statsThrough(indexReplay(rest, life), life.days);
      assertStats(got, summary.matches, summary.zero_match_pct, 100 * summary.dead_like_share);
      const [men, women] = life.n;
      const quit = (men * summary.a_quit_pct + women * summary.b_quit_pct) / 100;
      assert.deepEqual([got.chats, got.couples], [summary.chats, summary.couples]);
      assert.ok(Math.abs(got.gaveUp - quit) < 0.01);
    }
  },
);

// Real life: B2 joins on day 1. A1 gives up after day 0. A0 and B0 talked and left after day 1.
const lifeReplay = () => {
  const r = raw();
  r.life = {
    joined: [[0, 0], [0, 0, 1]],
    left: [[1, 0], [1, -1, -1]],
    why: [[1, 2], [1, 0, 0]],
    chats: { a: [0], b: [0], day: [1], talked: [1], couple: [1] },
  };
  return indexReplay(r, PEOPLE);
};

test("real life counts conversations, couples and people who gave up, by day", () => {
  const r = lifeReplay();
  const pick = (d) => (({ chats, couples, gaveUp }) => [chats, couples, gaveUp])(statsThrough(r, d));
  assert.deepEqual(pick(0), [0, 0, 0]);
  assert.deepEqual(pick(1), [1, 0, 1]); // gone the morning after their last day
  assert.deepEqual(pick(2), [1, 1, 1]);
});

test("people who haven't joined yet don't count as having no match", () => {
  assertStats(statsThrough(lifeReplay(), 0), 0, 100, 0);
  // Day 1: A0 and B0 matched. A1, B1 and the newcomer B2 have nobody: 3 of 5.
  assertStats(statsThrough(lifeReplay(), 1), 1, 60, 50);
});

test("each match says whether they talked", () => {
  const r = lifeReplay();
  assert.deepEqual(chatOf(r, 0, 0, 0), { day: 1, talked: true, couple: true });
  assert.deepEqual(chatOf(r, 1, 0, 0), { day: 1, talked: true, couple: true });
  assert.equal(chatOf(r, 0, 1, 1), undefined);
});
