// What the results panel and the person card say. Everything comes from people.json, which holds how
// every algorithm's run ended.

const count = (x) => Math.round(x).toLocaleString("en-US");
const percent = (x) => `${Math.round(x)}%`;

export const MEASURES = {
  matches: { label: "Matches", of: (s) => s.matches, text: count },
  noMatch: { label: "No match", of: (s) => s.zero_match_pct, text: percent, lower: true, note: "People who never got a match. Lower is better." },
  unread: { label: "Unread likes", of: (s) => 100 * s.dead_like_share, text: percent, lower: true, note: "Likes that nobody ever read. Lower is better." },
  chats: { label: "Conversations", of: (s) => s.chats, text: count, note: "Matches where both people wrote." },
  menQuit: { label: "Men who gave up", of: (s) => s.a_quit_pct, text: percent, lower: true, note: "They left after days with no new like or match. Lower is better." },
  womenQuit: { label: "Women who gave up", of: (s) => s.b_quit_pct, text: percent, lower: true, note: "They left after days with no new like or match. Lower is better." },
  newcomers: { label: "New people's first day", of: (s) => s.newcomer_first_day, text: (x) => x.toFixed(1), note: "Matches per new person from their first day, when the algorithm has only their profile to go on." },
};
const REAL_LIFE = ["chats", "menQuit", "womenQuit", "newcomers"];

const cheats = (name) => name.endsWith("_oracle");
const available = (people) => people.rankers.filter((r) => people.results[r.name]);

export function measuresFor(people) {
  const [first] = Object.values(people.results);
  return Object.keys(MEASURES).filter((k) => !REAL_LIFE.includes(k) || "chats" in first.summary);
}

// Best first, with the algorithms that cheat at the end.
export function chartRows(people, { of, text, lower }) {
  const rows = available(people).map(({ name, label }) => ({
    name, label, cheats: cheats(name), value: of(people.results[name].summary),
  }));
  const most = Math.max(...rows.map((r) => r.value)) || 1;
  return rows
    .map((r) => ({ ...r, share: r.value / most, text: text(r.value) }))
    .sort((a, b) => a.cheats - b.cheats || (lower ? a.value - b.value : b.value - a.value));
}

export function headline(people, name) {
  const { label } = people.rankers.find((r) => r.name === name);
  const { matches, zero_match_pct } = people.results[name].summary;
  const nobody = `${percent(zero_match_pct)} of people never got one.`;
  if (name === "random" || !people.results.random) return `${label} made ${count(matches)} matches. ${nobody}`;
  const change = Math.round(100 * (matches / people.results.random.summary.matches - 1));
  const versus = change ? `${Math.abs(change)}% ${change > 0 ? "more" : "fewer"} matches than random` : "as many matches as random";
  // Within 1% of the best is a tie: that's well inside the luck of one run.
  const real = chartRows(people, MEASURES.matches).filter((r) => !r.cheats);
  const first = real.filter((r) => r.value >= 0.99 * real[0].value).map((r) => r.name);
  const rank = !first.includes(name) ? "" : `, ${first.length > 1 ? "tied for " : ""}the most of any real algorithm`;
  return `${label} made ${versus}${rank}. ${nobody}`;
}

export function why(name, { dead_like_share }) {
  const unread = percent(100 * dead_like_share);
  return {
    random: "It treats everyone the same, so likes are spread out. But most of the people it shows aren't a good fit.",
    popularity: `It sends everyone to the same few people, who can't read that many likes. ${unread} of likes were never read.`,
    elo: "It shows people with a similar rating to yours. That spreads likes out, but it knows nothing about your type.",
    recon: "It learns your type from the profiles you like. Profiles say little about who people really like, so here it doesn't help.",
    mf: "It learns from everyone's likes: if you and someone else like the same people, you get shown what they liked. Someone new has no likes to learn from.",
    two_tower: "It learns from likes and from profiles, and asks if they'd like you back. The profile helps it place someone new.",
    one_sided_oracle: "It knows exactly who you'd like, but not if they'd like you. No real app could know this.",
    reciprocal_oracle: "It knows both people's true tastes. No real app could, so it shows roughly how good an algorithm could get.",
  }[name];
}

// How one person did under every algorithm, in the menu's order.
export function personRows(people, side, id) {
  const rows = available(people).map(({ name, label }) => {
    const { matches, likes } = people.results[name];
    return { name, label, matches: matches[side][id], likes: likes[side][id] };
  });
  const most = Math.max(...rows.map((r) => r.matches)) || 1;
  return rows.map((r) => ({ ...r, share: r.matches / most }));
}
