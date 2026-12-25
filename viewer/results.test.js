import assert from "node:assert/strict";
import { test } from "node:test";

import { MEASURES, chartRows, headline, measuresFor, personRows, why } from "./results.js";

const summary = (matches, zero, dead, more = {}) => ({
  matches, zero_match_pct: zero, dead_like_share: dead, ...more,
});
const people = () => ({
  n: [2, 2],
  rankers: [
    { name: "random", label: "Random", available: true },
    { name: "popularity", label: "Popularity", available: true },
    { name: "two_tower", label: "Two-tower", available: true },
    { name: "mf", label: "Matrix factorization", available: false },
    { name: "reciprocal_oracle", label: "Reciprocal (cheating)", available: true },
  ],
  results: {
    random: { summary: summary(1000, 20, 0.3), matches: [[1, 0], [0, 1]], likes: [[2, 0], [3, 4]] },
    popularity: { summary: summary(700, 38, 0.8), matches: [[0, 0], [5, 0]], likes: [[0, 9], [9, 9]] },
    two_tower: { summary: summary(1800, 21, 0.45), matches: [[4, 2], [1, 1]], likes: [[1, 1], [1, 1]] },
    reciprocal_oracle: { summary: summary(2400, 14, 0.4), matches: [[1, 1], [1, 1]], likes: [[1, 1], [1, 1]] },
  },
});

test("the chart has a bar per finished algorithm, best first, with the cheaters apart", () => {
  const rows = chartRows(people(), MEASURES.matches);
  assert.deepEqual(rows.map((r) => r.name), ["two_tower", "random", "popularity", "reciprocal_oracle"]);
  assert.deepEqual(rows.map((r) => r.cheats), [false, false, false, true]);
  assert.equal(rows[3].share, 1); // the longest bar fills the row
  assert.equal(rows[0].share, 0.75);
  assert.equal(rows[0].text, "1,800");
});

test("when lower is better, the lowest comes first", () => {
  const rows = chartRows(people(), MEASURES.noMatch);
  assert.deepEqual(rows.map((r) => r.name).slice(0, 3), ["random", "two_tower", "popularity"]);
  assert.equal(rows[0].text, "20%");
});

test("the headline compares with random, in words that match the numbers", () => {
  assert.match(headline(people(), "two_tower"), /^Two-tower made 80% more matches than random/);
  assert.match(headline(people(), "two_tower"), /the most of any real algorithm/);
  assert.match(headline(people(), "popularity"), /^Popularity made 30% fewer matches than random/);
  assert.match(headline(people(), "popularity"), /38% of people never got one/);
  assert.match(headline(people(), "random"), /^Random made 1,000 matches/);
  const cheat = headline(people(), "reciprocal_oracle");
  assert.match(cheat, /140% more/);
  assert.doesNotMatch(cheat, /real algorithm/);
});

test("a photo finish is called a tie, not a win", () => {
  const p = people();
  p.results.mf = { ...p.results.two_tower, summary: summary(1801, 20, 0.4) };
  p.rankers[3].available = true;
  for (const name of ["mf", "two_tower"]) assert.match(headline(p, name), /tied for the most of any real algorithm/);
});

test("every algorithm has a reason, and its numbers come from the run", () => {
  const p = people();
  for (const name of ["random", "popularity", "elo", "recon", "mf", "two_tower", "one_sided_oracle", "reciprocal_oracle"]) {
    assert.ok(why(name, summary(1, 2, 0.79)).length > 30, name);
  }
  assert.match(why("popularity", p.results.popularity.summary), /80%/);
});

test("real life adds its own measures", () => {
  assert.deepEqual(measuresFor(people()), ["matches", "noMatch", "unread"]);
  const p = people();
  for (const r of Object.values(p.results)) Object.assign(r.summary, { chats: 5, couples: 1, a_quit_pct: 40, b_quit_pct: 2, newcomer_first_day: 1.2 });
  assert.deepEqual(measuresFor(p), ["matches", "noMatch", "unread", "chats", "menQuit", "womenQuit", "newcomers"]);
  assert.equal(chartRows(p, MEASURES.newcomers)[0].text, "1.2");
});

test("one person's results under every algorithm, in menu order", () => {
  const rows = personRows(people(), 0, 0);
  assert.deepEqual(rows.map((r) => [r.name, r.matches, r.likes]), [
    ["random", 1, 2], ["popularity", 0, 0], ["two_tower", 4, 1], ["reciprocal_oracle", 1, 1],
  ]);
  assert.equal(rows[2].share, 1);
  assert.equal(personRows(people(), 0, 1).find((r) => r.name === "random").share, 0);
});

test("someone with no matches anywhere gets empty bars, not a crash", () => {
  const p = people();
  for (const r of Object.values(p.results)) r.matches = [[0, 0], [0, 0]];
  assert.ok(personRows(p, 0, 0).every((r) => r.share === 0));
});
