import assert from "node:assert/strict";
import { test } from "node:test";

import {
  MORNING,
  crowdSpots,
  declutter,
  farScale,
  inTheWay,
  liftAt,
  parsePerson,
  placeLikes,
  presence,
  towerHeight,
} from "./stage.js";

const near = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-9, `${msg ?? ""} ${a} vs ${b}`);

test("the most appealing person stands in the middle and nobody overlaps", () => {
  const appeal = Array.from({ length: 300 }, (_, i) => ((i * 7919) % 300) / 300);
  const spots = crowdSpots(appeal, 0);
  const middle = [0, 1].map((k) => spots.reduce((s, p) => s + p[k], 0) / spots.length);
  const far = spots.map(([x, z]) => Math.hypot(x - middle[0], z - middle[1]));
  assert.equal(far.indexOf(Math.min(...far)), appeal.indexOf(Math.max(...appeal)));
  for (let i = 0; i < 300; i++) {
    for (let j = 0; j < i; j++) {
      assert.ok(Math.hypot(spots[i][0] - spots[j][0], spots[i][1] - spots[j][1]) > 1.8);
    }
  }
});

test("men and women stand on their own sides, however uneven", () => {
  const men = crowdSpots(Array(600).fill(0).map((_, i) => i), 0);
  const women = crowdSpots(Array(400).fill(0).map((_, i) => i), 1);
  assert.ok(Math.max(...men.map((p) => p[0])) < Math.min(...women.map((p) => p[0])) - 1);
});

test("a tower only appears once the likes don't fit in a ring", () => {
  assert.equal(towerHeight(0), 0);
  assert.equal(towerHeight(11), 0);
  assert.ok(towerHeight(12) > 0);
  assert.ok(towerHeight(400) > towerHeight(200));
});

// Man 0 likes women 0 and 1 on day 0. Woman 0 likes him back, woman 1 never reads it.
const replay = () => ({
  n: [2, 2],
  days: 2,
  inbox: {
    side: [1, 1, 0],
    recipient: [0, 1, 1],
    sender: [0, 0, 1],
    day_sent: [0, 0, 1],
    day_reviewed: [1, -1, 2],
    liked_back: [1, 0, 0],
  },
  matchDay: new Map([[0, 1]]),
});
const SPOTS = [[[-10, 0], [-14, 0]], [[10, 0], [14, 0]]];

test("every like gets a place by the person it's for, and an outcome", () => {
  const { minis, received } = placeLikes(replay(), SPOTS);
  assert.deepEqual(minis.map((d) => d.length), [2, 1, 0]);
  assert.deepEqual([...received[0][1]], [1, 1]);
  assert.deepEqual([...received[1][0]], [0, 1]);
  const [a, b] = [...minis[0]].sort((x, y) => x.to - y.to);
  assert.deepEqual([a.outcome, b.outcome, minis[1][0].outcome], ["matched", "unread", "declined"]);
  for (const m of [a, b]) {
    const [x, z] = SPOTS[1][m.to];
    assert.ok(Math.hypot(m.x - x, m.z - z) < 1.5);
  }
  assert.ok(a.byTo && a.byFrom && !b.byTo);
});

test("someone's matches line up without standing on each other", () => {
  const n = 23;
  const inbox = {
    side: Array(n).fill(1), recipient: Array(n).fill(0), sender: [...Array(n).keys()],
    day_sent: Array(n).fill(0), day_reviewed: Array(n).fill(1), liked_back: Array(n).fill(1),
  };
  const matchDay = new Map([...Array(n).keys()].map((i) => [i * 2, 1]));
  const men = [...Array(n).keys()].map((i) => [-10 - 3 * i, 0]);
  const { minis } = placeLikes({ n: [n, 2], days: 2, inbox, matchDay }, [men, SPOTS[1]]);
  const at = minis[0].map((m) => m.byTo);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      assert.ok(Math.hypot(at[i].x - at[j].x, at[i].z - at[j].z) > 0.5, `${i} on ${j}`);
    }
  }
});

test("people rise as the day's likes arrive and sink again in the morning", () => {
  const received = [[[0], [100]], [[0], [0]], [[0], [0]]];
  const run = { days: 2, received };
  const top = towerHeight(100);
  near(liftAt(run, 1, 0, MORNING), 0, "before anyone sets off");
  near(liftAt(run, 1, 0, 0.99), top, "by night");
  near(liftAt(run, 1, 0, 1.0), top, "still up at dawn");
  near(liftAt(run, 1, 0, 1.0 + MORNING - 0.001), 0, "back down");
  near(liftAt(run, 0, 0, 0.99), 0, "nobody liked him");
});

test("in the basic market everyone is always there", () => {
  assert.deepEqual(presence(undefined, 0, 5, 3.2), { here: true, why: 0, move: 0, size: 1 });
});

test("people pop in on the day they join and take a moment to leave after their last day", () => {
  const life = { joined: [[0, 3]], left: [[4, -1]], why: [[2, 0]] };
  assert.equal(presence(life, 0, 1, 2.99).here, false);
  assert.ok(presence(life, 0, 1, 3.02).size < 1);
  assert.equal(presence(life, 0, 1, 3.5).size, 1);
  assert.deepEqual(presence(life, 0, 0, 4.99), { here: true, why: 0, move: 0, size: 1 });
  const going = presence(life, 0, 0, 5.05);
  assert.ok(going.here && going.why === 2 && going.move > 0 && going.move < 1);
  assert.equal(presence(life, 0, 0, 5.3).here, false);
});

test("only people between the camera and the person you picked are in the way", () => {
  const camera = { x: 0, y: 4.4, z: 8 };
  const target = [0, 0];
  assert.equal(inTheWay(camera, target, [0.3, 4]), true);
  assert.equal(inTheWay(camera, target, [0, 7.5]), true, "right in front of the lens");
  assert.equal(inTheWay(camera, target, [0, -4]), false, "behind them");
  assert.equal(inTheWay(camera, target, [6, 2]), false, "off to the side");
  assert.equal(inTheWay(camera, target, [0, 0]), false, "the person themselves");
  assert.equal(inTheWay({ x: 0, y: 40, z: 40 }, target, [0, 10]), false, "seen from high above");
});

test("people are drawn life size up close and bigger from far away, never touching", () => {
  assert.equal(farScale(10), 1);
  assert.ok(farScale(120) > 1.2);
  assert.ok(farScale(1000) <= 1.45);
});

test("labels never cover each other or a panel, and earlier ones win", () => {
  const box = (x, y) => ({ x, y, w: 100, h: 20 });
  const panel = { x: 500, y: 0, w: 300, h: 300 };
  assert.deepEqual(
    declutter([box(0, 0), box(50, 10), null, box(0, 40), box(450, 100)], [panel]),
    [true, false, false, true, false],
  );
});

test("search understands the ways people write a name", () => {
  const n = [600, 400];
  for (const text of ["Woman 52", "woman 52", " w52 ", "W 52", "women 52", "girl 52", "#w52"]) {
    assert.deepEqual(parsePerson(text, n), { side: 1, id: 51 }, text);
  }
  for (const text of ["man 7", "M7", "men 7", "guy 7"]) {
    assert.deepEqual(parsePerson(text, n), { side: 0, id: 6 }, text);
  }
});

test("search says what's wrong when it can't find someone", () => {
  const n = [600, 400];
  assert.match(parsePerson("woman 401", n).error, /1 to 400/);
  assert.match(parsePerson("man 0", n).error, /1 to 600/);
  assert.match(parsePerson("52", n).error, /Man 52 or Woman 52/);
  assert.match(parsePerson("hello", n).error, /Woman 52/);
  assert.equal(parsePerson("  ", n), null);
});
