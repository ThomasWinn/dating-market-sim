import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { indexReplay } from "./replay.js";
import { crowdSpots, placeLikes } from "./stage.js";
import { tourSteps } from "./tour.js";

const DATA = new URL("./data/", import.meta.url);
const skip = !existsSync(new URL("life/people.json", DATA)) && "no exported runs";
const read = (name) => JSON.parse(readFileSync(new URL(`${name}.json`, DATA)));

function load() {
  const people = read("people");
  const spots = ["a", "b"].map((s, side) => crowdSpots(people.sides[s].appeal, side));
  const popular = indexReplay(read("popularity"), people);
  return { people, life: read("life/people"), popular: { ...popular, ...placeLikes(popular, spots) } };
}

test("the tour takes about a minute and only uses algorithms that exist", { skip }, () => {
  const { people, life, popular } = load();
  const steps = tourSteps(people, life, popular);
  const seconds = steps.reduce((s, x) => s + x.seconds, 0);
  assert.ok(seconds >= 45 && seconds <= 80, `${seconds} seconds`);
  for (const s of steps) {
    assert.ok(people.results[s.ranker], s.ranker);
    assert.ok(s.time >= 0 && s.time <= people.days + 1);
    assert.ok(s.text.length < 230, `too long to read: ${s.text}`);
  }
});

test("the numbers the tour says out loud are the ones in the data", { skip }, () => {
  const { people, life, popular } = load();
  const steps = tourSteps(people, life, popular);
  const [star, lonely, same] = ["star", "lonely", "same"].map((id) => steps.find((s) => s.id === id));

  const day = Math.floor(star.time);
  const likes = [...popular.received[day][1]];
  assert.equal(likes[star.person.id], Math.max(...likes));
  assert.ok(star.text.includes(`${likes[star.person.id]} `));

  const { popularity, two_tower } = people.results;
  assert.equal(popularity.matches[0][lonely.person.id], 0);
  assert.deepEqual(same.person, lonely.person);
  assert.equal(same.ranker, "two_tower");
  assert.ok(same.text.includes(`${two_tower.matches[0][same.person.id]} matches`));
  const none = (r) => r.matches[0].filter((m) => m === 0).length;
  assert.ok(lonely.text.includes(String(none(popularity))));
  assert.ok(same.text.includes(String(none(two_tower))), "says how many it still leaves out");
});
