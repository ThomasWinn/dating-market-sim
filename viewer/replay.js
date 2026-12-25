// Everything the page shows, worked out from an exported run. Every function here depends only
// on (replay, day), so moving the timeline in any direction gives the same answer.
//
// Sides are 0 (men, side A) and 1 (women, side B), and n is how many people each side has. Timeline days run 0..days: on each day people
// first review yesterday's likes, then browse. The last day is review only.

const GOLDEN_ANGLE = 2.39996;
const pairKey = (n, side, id, otherId) =>
  side === 0 ? id * n[1] + otherId : otherId * n[1] + id;

// Adds per-day events to an exported <ranker>.json. A like or match is {side, from, to}, where
// `side` and `from` are the person who sent the like.
export function indexReplay(raw, people) {
  const { n, days } = people;
  const { browse, inbox } = raw;
  if (String(raw.n) !== String(n) || raw.seed !== people.seed) {
    throw new Error(`${raw.ranker} comes from a different export than people.json`);
  }
  const perDay = () => Array.from({ length: days + 1 }, () => []);
  const likesByDay = perDay();
  const matchesByDay = perDay();
  const expiredByDay = perDay();
  const matchDay = new Map(); // pair -> day they matched
  const likeRow = [new Map(), new Map()]; // [sender's side]: pair -> row in inbox

  browse.day.forEach((day, i) => {
    if (browse.liked[i]) {
      likesByDay[day].push({ side: browse.side[i], from: browse.viewer[i], to: browse.shown[i] });
    }
  });

  const like = (i) => ({ side: 1 - inbox.side[i], from: inbox.sender[i], to: inbox.recipient[i] });
  inbox.side.forEach((side, i) => {
    const pair = pairKey(n, side, inbox.recipient[i], inbox.sender[i]);
    likeRow[1 - side].set(pair, i);
    if (inbox.liked_back[i]) {
      matchDay.set(pair, inbox.day_reviewed[i]);
      matchesByDay[inbox.day_reviewed[i]].push(like(i));
    }
  });

  // A like not read the day after it was sent is gone, unless the two matched anyway.
  inbox.side.forEach((side, i) => {
    const day = inbox.day_sent[i] + 1;
    const matched = matchDay.get(pairKey(n, side, inbox.recipient[i], inbox.sender[i]));
    if (inbox.day_reviewed[i] < 0 && !(matched <= day)) expiredByDay[day].push(like(i));
  });

  return { ...raw, n, days, likesByDay, matchesByDay, expiredByDay, matchDay, likeRow };
}

export const COUPLE = 1; // why someone left, as in sim/life.py
export const QUIT = 2;

// What became of a match in real life: {day, talked, couple}. Undefined if they never matched.
export function chatOf(replay, side, id, otherId) {
  const { a, b, day, talked, couple } = replay.life.chats;
  replay.chatRow ??= new Map(a.map((_, i) => [pairKey(replay.n, 0, a[i], b[i]), i]));
  const i = replay.chatRow.get(pairKey(replay.n, side, id, otherId));
  return i === undefined ? undefined : { day: day[i], talked: talked[i] === 1, couple: couple[i] === 1 };
}

export function matchCounts(replay, day) {
  const counts = replay.n.map((size) => new Uint16Array(size));
  for (const { side, from, to } of replay.matchesByDay.slice(0, day + 1).flat()) {
    counts[side][from]++;
    counts[1 - side][to]++;
  }
  return counts;
}

export function statsThrough(replay, day) {
  const counts = matchCounts(replay, day);
  const { life } = replay;
  const joined = (side, id) => !life || life.joined[side][id] <= day;
  const around = counts.flatMap((c, side) => [...c].filter((_, id) => joined(side, id)));
  const unmatched = around.filter((c) => c === 0).length;

  // Unread share = likes that expired and whose pair still hasn't matched / likes due by today.
  const due = replay.likesByDay.slice(0, day).flat().length;
  const unread = replay.expiredByDay
    .slice(0, day + 1)
    .flat()
    .filter((l) => !(replay.matchDay.get(pairKey(replay.n, l.side, l.from, l.to)) <= day)).length;

  return {
    matches: replay.matchesByDay.slice(0, day + 1).flat().length,
    zeroMatchPct: (100 * unmatched) / around.length,
    unreadPct: due ? (100 * unread) / due : 0,
    ...(life && lifeStats(life, day)),
  };
}

// People are gone from the morning after their last day.
function lifeStats({ chats, left, why }, day) {
  const gone = (side, reason) =>
    why[side].filter((w, id) => w === reason && left[side][id] < day).length;
  return {
    chats: chats.day.filter((d, i) => d <= day && chats.talked[i]).length,
    couples: gone(0, COUPLE),
    gaveUp: gone(0, QUIT) + gone(1, QUIT),
  };
}

// Who this person was shown each day, in order, and what came of it. Outcomes: "passed",
// "waiting" (liked, not due to be read yet), "unread", "declined", "matched".
export function personHistory(replay, side, id, day) {
  const { n, browse, inbox } = replay;

  const outcome = (i) => {
    if (!browse.liked[i]) return "passed";
    const pair = pairKey(n, side, id, browse.shown[i]);
    if (replay.matchDay.get(pair) <= day) return "matched";
    if (browse.day[i] + 1 > day) return "waiting";
    return inbox.day_reviewed[replay.likeRow[side].get(pair)] < 0 ? "unread" : "declined";
  };

  const byDay = new Map();
  browse.day.forEach((d, i) => {
    if (d > day || browse.side[i] !== side || browse.viewer[i] !== id) return;
    if (!byDay.has(d)) byDay.set(d, []);
    const position = browse.position[i];
    byDay.get(d).push({
      id: browse.shown[i],
      position,
      outcome: outcome(i),
      reason: reasonText(
        replay.ranker,
        browse.r1[i],
        browse.r2[i],
        replay.explore_slots.includes(position),
      ),
      profileFit: browse.profile_fit[i],
      hiddenFit: browse.hidden_fit[i],
    });
  });

  let likesReceived = 0;
  let likesRead = 0;
  inbox.side.forEach((s, i) => {
    if (s !== side || inbox.recipient[i] !== id) return;
    if (inbox.day_sent[i] <= day) likesReceived++;
    if (inbox.day_reviewed[i] >= 0 && inbox.day_reviewed[i] <= day) likesRead++;
  });

  return {
    days: [...byDay].map(([d, shown]) => ({ day: d, shown })),
    likesReceived,
    likesRead,
    matches: matchCounts(replay, day)[side][id],
  };
}

const pct = (x) => `${Math.round(100 * x)}%`;

const mutualChance = (r1, r2) =>
  `${pct(r1)} chance you like them × ${pct(r2)} they like you back = ${pct(r1 * r2)}`;

// null = that person hadn't liked anyone yet, so RECON didn't know their type.
function reconReason(r1, r2) {
  if (r1 === null && r2 === null) return "Random draw: neither of you has liked anyone yet";
  if (r1 === null) return `You fit their type ${pct(r2)}. You haven't liked anyone yet`;
  if (r2 === null) return `They fit your type ${pct(r1)}. They haven't liked anyone yet`;
  const combined = r1 + r2 ? (2 * r1 * r2) / (r1 + r2) : 0;
  return `They fit your type ${pct(r1)}, you fit theirs ${pct(r2)}: ${pct(combined)} combined`;
}

export function reasonText(ranker, r1, r2, isExploration) {
  if (isExploration) return "Random exploration slot";
  switch (ranker) {
    case "random":
      return "Random draw";
    case "popularity":
      return `${r1} ${r1 === 1 ? "person" : "people"} had liked them by that morning`;
    case "elo":
      return `Similar ratings: you're at ${pct(r1)}, they're at ${pct(r2)}`;
    case "recon":
      return reconReason(r1, r2);
    case "mf":
    case "two_tower":
      return `Our guess: ${mutualChance(r1, r2)}`;
    case "one_sided_oracle":
      return `${pct(r1)} chance you like them`;
    case "reciprocal_oracle":
      return mutualChance(r1, r2);
  }
  throw new Error(`No reason text for ${ranker}`);
}

// At most `max` likes, evenly spaced through the day's list.
export function sampleLikes(likes, max) {
  if (likes.length <= max) return likes;
  return Array.from({ length: max }, (_, i) => likes[Math.floor((i * likes.length) / max)]);
}

// x, y, z per person: a sunflower spiral with the most appealing person in the middle. Both
// crowds pack equally tightly, so the side with more people takes more room. When the larger side
// has over 500 people they pack tighter, so the crowds still fit and don't overlap.
export function crowdLayout(appeal, side, largestSide) {
  const order = appeal.map((_, i) => i).sort((i, j) => appeal[j] - appeal[i]);
  const xyz = new Float32Array(3 * appeal.length);
  const spacing = 0.55 * Math.min(1, Math.sqrt(500 / largestSide));
  order.forEach((person, k) => {
    const radius = spacing * Math.sqrt(k);
    xyz[3 * person] = (side === 0 ? -16 : 16) + radius * Math.cos(k * GOLDEN_ANGLE);
    xyz[3 * person + 2] = radius * Math.sin(k * GOLDEN_ANGLE);
  });
  return xyz;
}

export function defaultPicks(rankers) {
  const available = rankers.filter((r) => r.available).map((r) => r.name);
  if (!available.length) return null;
  const wanted = ["reciprocal_oracle", "popularity"];
  const picks = wanted.map((name) => (available.includes(name) ? name : null));
  return picks.map((p, i) => {
    if (p) return p;
    const next = available.find((name) => !picks.includes(name)) ?? available[0];
    picks[i] = next;
    return next;
  });
}
