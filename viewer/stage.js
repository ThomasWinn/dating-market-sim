// Where everything stands and who can be seen, worked out from (run, time) alone, so the timeline can
// jump anywhere. Drawing it is scene.js. Distances are in floor units: a person is about 1.8 tall.

export const MORNING = 0.4; // share of each day spent answering yesterday's likes
export const FACE = [Math.PI / 2 - 0.6, -Math.PI / 2 + 0.6]; // toward the other side and the camera
const SPACING = 1.85;
const CENTER = [-49, 43];

export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const ease = (x) => x * x * (3 - 2 * x);

// The most appealing person stands in the middle of their own crowd.
export function crowdSpots(appeal, side) {
  const order = appeal.map((_, i) => i).sort((i, j) => appeal[j] - appeal[i]);
  const spots = [];
  order.forEach((id, k) => {
    const r = SPACING * Math.sqrt(k + 0.5);
    spots[id] = [CENTER[side] + r * Math.cos(k * 2.39996), r * Math.sin(k * 2.39996)];
  });
  return spots;
}

// Up to RING likes stand around someone. More than that and they stack into a tower with the person
// on top.
const RING = 11;
const LAYER = [[0, 1], [0.62, 6], [1.2, 12]]; // radius, how many fit: 19 a layer
const LAYER_SIZE = 19;
const LAYER_HEIGHT = 0.62;
export const towerHeight = (likes) =>
  likes <= RING ? 0 : Math.ceil(likes / LAYER_SIZE) * LAYER_HEIGHT;

function placeAround(k, likes) {
  if (likes <= RING) return { radius: 1.2, angle: (k * 2 * Math.PI) / RING + 0.4, y: 0 };
  const layer = Math.floor(k / LAYER_SIZE);
  k %= LAYER_SIZE;
  let radius, room;
  for ([radius, room] of LAYER) {
    if (k < room) break;
    k -= room;
  }
  return { radius, angle: (k * 2 * Math.PI) / room + layer * 0.4, y: layer * LAYER_HEIGHT };
}

// The k-th match's place in front of someone, like a group photo: rows of 4, 6, 8...
function placeBeside(k, side, [x, z]) {
  let row = 0;
  for (; k >= 4 + 2 * row; row++) k -= 4 + 2 * row;
  const radius = 1.25 + 0.62 * row;
  const step = (k % 2 ? 1 : -1) * (Math.floor(k / 2) + 0.5);
  const a = FACE[side] + (step * 0.72) / radius;
  return { x: x + radius * Math.sin(a), z: z + radius * Math.cos(a) };
}

// Every like as a small figure: where it runs to, what came of it, and where the two people's
// small figures stand if it became a match. Also likes received: received[day][side][person].
export function placeLikes({ n, days, inbox, matchDay }, spots) {
  const minis = Array.from({ length: days + 1 }, () => []);
  const received = minis.map(() => n.map((size) => new Uint16Array(size)));
  inbox.side.forEach((toSide, i) => {
    const [day, from, to] = [inbox.day_sent[i], inbox.sender[i], inbox.recipient[i]];
    const pair = toSide ? from * n[1] + to : to * n[1] + from;
    const read = inbox.day_reviewed[i] >= 0 || matchDay.get(pair) <= day + 1;
    const outcome = inbox.liked_back[i] ? "matched" : read ? "declined" : "unread";
    received[day][toSide][to]++;
    // h spreads departures through the day. The golden ratio keeps them even.
    minis[day].push({ day, side: 1 - toSide, from, to, outcome, h: (i * 0.618034) % 1 });
  });
  const next = (counter, side, id) => {
    const key = side * 100000 + id;
    const k = counter.get(key) ?? 0;
    counter.set(key, k + 1);
    return k;
  };
  minis.forEach((likes, day) => {
    const [arrived, matched] = [new Map(), new Map()];
    likes.sort((a, b) => a.h - b.h); // first to arrive gets the lowest place
    for (const m of likes) {
      const toSide = 1 - m.side;
      const total = received[day][toSide][m.to];
      const [x, z] = spots[toSide][m.to];
      const { radius, angle, y } = placeAround(next(arrived, toSide, m.to), total);
      m.x = x + radius * Math.cos(angle);
      m.z = z + radius * Math.sin(angle);
      Object.assign(m, { y, angle, tower: total > RING });
      [m.fx, m.fz] = spots[m.side][m.from];
      if (m.outcome === "matched") {
        m.byTo = placeBeside(next(matched, toSide, m.to), toSide, spots[toSide][m.to]);
        m.byFrom = placeBeside(next(matched, m.side, m.from), m.side, spots[m.side][m.from]);
      }
    }
  });
  return { minis, received };
}

export const sink = (f) => ease(clamp((f - 0.1) / 0.12));

// How high this person is standing on their likes.
export function liftAt({ days, received }, side, id, time) {
  const day = Math.floor(time);
  const f = time - day;
  if (f < MORNING) return day ? towerHeight(received[day - 1][side][id]) * (1 - sink(f)) : 0;
  return day < days ? towerHeight(received[day][side][id]) * clamp((f - MORNING - 0.33) / 0.24) : 0;
}

// Is this person around? `move` runs from 0 to 1 as they leave, and `why` says how they left.
const ALWAYS = { here: true, why: 0, move: 0, size: 1 };
const LEAVING = 0.22; // of a day
export function presence(life, side, id, time) {
  if (!life) return ALWAYS;
  const since = time - life.joined[side][id];
  if (since < 0) return { here: false, why: 0, move: 0, size: 0 };
  const last = life.left[side][id];
  const gone = time - (last + 1);
  if (last >= 0 && gone >= 0) {
    return { here: gone < LEAVING, why: life.why[side][id], move: clamp(gone / LEAVING), size: 1 };
  }
  const popping = life.joined[side][id] > 0 && since < 0.12;
  return popping ? { ...ALWAYS, size: ease(since / 0.12) } : ALWAYS;
}

// Would someone at [x, z] block the camera's view of the person at `target`? The view gets wider
// toward the person, to leave room for the matches standing with them.
export function inTheWay(camera, target, [x, z]) {
  if (camera.y > 14) return false;
  const [dx, dz] = [target[0] - camera.x, target[1] - camera.z];
  const length = Math.hypot(dx, dz);
  const along = ((x - camera.x) * dx + (z - camera.z) * dz) / length;
  const aside = Math.abs((x - camera.x) * dz - (z - camera.z) * dx) / length;
  return along > -1 && along < length - 0.8 && aside < 1 + (2 * Math.max(0, along)) / length;
}

export const farScale = (distance) => 1 + 0.45 * ease(clamp((distance - 40) / 70));

// Which labels to show so none cover each other or a panel. Boxes come most important first.
export function declutter(boxes, panels) {
  const taken = [...panels];
  const hits = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  return boxes.map((box) => {
    if (!box || taken.some((t) => hits(box, t))) return false;
    taken.push(box);
    return true;
  });
}

// "Woman 52", "w52" or "man 7" -> {side, id}, or {error} in plain words. Null if there's no text.
export function parsePerson(text, n) {
  const typed = text.trim().toLowerCase();
  if (!typed) return null;
  const [, word, number] = typed.match(/^#?([a-z]*)\s*#?(\d+)$/) ?? [];
  if (!number) return { error: 'Type a name like "Woman 52" or "Man 7".' };
  if (!word) return { error: `Man ${number} or Woman ${number}? Type which one.` };
  const side = [/^(m|man|men|guy|boy)$/, /^(w|woman|women|f|girl)$/].findIndex((r) => r.test(word));
  if (side < 0) return { error: 'Type a name like "Woman 52" or "Man 7".' };
  if (number < 1 || number > n[side]) {
    return { error: `${side ? "Women" : "Men"} go from 1 to ${n[side]}.` };
  }
  return { side, id: number - 1 };
}
