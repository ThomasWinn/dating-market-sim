// The one-minute tour. Its people and numbers are picked from the runs, never typed in by hand.
// Each step says which run and moment to show, how fast to play it, where to look, and what to say.
// `bestMorning` means the morning that person got the most matches, instead of `time`.
import { MORNING } from "./stage.js";

const biggest = (list) => list.reduce((best, x, i) => (x > list[best] ? i : best), 0);
const none = (matches) => matches.filter((m) => m === 0).length;
const pct = (x) => `${Math.round(x)}%`;

export function tourSteps(people, life, popular) {
  const { popularity, two_tower, random } = people.results;
  const total = people.n[0] + people.n[1];

  // The most liked woman on day 5, and how many of those likes she read the next morning.
  const day = Math.min(4, people.days - 2);
  const likes = [...popular.received[day][1]];
  const star = biggest(likes);
  const { inbox } = popular;
  const read = inbox.side.filter((s, i) => s === 1 && inbox.recipient[i] === star && inbox.day_reviewed[i] === day + 1).length;

  // Of the men popularity leaves with nobody, the one two-tower helps the most.
  const helped = two_tower.matches[0].map((m, id) => (popularity.matches[0][id] === 0 ? m : -1));
  const lonely = biggest(helped);
  const [men] = people.n;
  const got = popularity.likes[0][lonely];
  const ratio = (two_tower.summary.matches / popularity.summary.matches).toFixed(1);
  const late = life.results.popularity.summary.a_quit_pct;
  const better = life.results.two_tower.summary.a_quit_pct;

  return [
    { id: "crowd", ranker: "popularity", life: false, time: 0.42, speed: 0.6, seconds: 8,
      text: `${total.toLocaleString("en-US")} made-up people on a dating app. Men are blue and women are pink. Each small figure is a like, running to the person it's for.` },
    { id: "star", ranker: "popularity", life: false, time: day + 0.62, speed: 0.5, person: { side: 1, id: star }, seconds: 9,
      text: `This app shows the most popular people first. So ${likes[star]} men liked Woman ${star + 1} today, and she's standing on their likes. She'll only read ${read} of them.` },
    { id: "lonely", ranker: "popularity", life: false, time: day + 0.62, speed: 0.5, person: { side: 0, id: lonely }, seconds: 8,
      text: `Man ${lonely + 1} got ${got === 0 ? "no likes" : `${got} ${got === 1 ? "like" : "likes"}`} in ${people.days} days. ${none(popularity.matches[0])} of the ${men} men never get a match.` },
    { id: "same", ranker: "two_tower", life: false, time: people.days - 1, bestMorning: true, speed: 0.35, person: { side: 0, id: lonely }, seconds: 10,
      text: `Same man, with the design Hinge uses. It learns who would like him back, and he gets ${helped[lonely]} matches. It can't help everyone: ${none(two_tower.matches[0])} men still get none.` },
    { id: "results", ranker: "two_tower", life: false, time: people.days + MORNING, speed: 0, results: "matches", seconds: 9,
      text: `Two-tower made ${ratio} times as many matches as popularity, on the same people. ${two_tower.summary.matches > random.summary.matches ? "Click any bar to watch that algorithm." : ""}` },
    { id: "life", ranker: "popularity", life: true, time: people.days - 5 + 0.95, speed: 1, view: "men", seconds: 10,
      text: `With real life on, people join, talk and leave. Popularity makes ${pct(late)} of men give up, turning gray as they go. With two-tower it's ${pct(better)}.` },
    { id: "end", ranker: "two_tower", life: false, time: 0.42, speed: 0.6, seconds: 6,
      text: "Your turn. Pick an algorithm, click anyone to see their story, or fly around with W, A, S and D." },
  ];
}
