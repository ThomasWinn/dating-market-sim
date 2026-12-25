import { defaultPicks, indexReplay, personHistory, statsThrough } from "../replay.js";
import { createScene } from "./scene.js";

const SECONDS_PER_DAY = 4; // at 1x
const SIDES = [
  { key: "a", one: "Man", many: "men" },
  { key: "b", one: "Woman", many: "women" },
];
const OUTCOMES = {
  passed: "Passed",
  waiting: "Liked, not read yet",
  unread: "Liked, never read",
  declined: "Liked, turned down",
  matched: "Matched",
};

const percent = (x) => `${Math.round(100 * x)}%`;
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function el(tag, attributes = {}, ...children) {
  const node = Object.assign(document.createElement(tag), attributes);
  node.append(...children);
  return node;
}

function showMessage(text, { help }) {
  $("#message-text").textContent = text;
  $("#message-help").hidden = !help;
  $("#message").hidden = false;
  $("#app").hidden = true;
}

async function fetchJson(name) {
  const response = await fetch(`../data/${name}.json`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`../data/${name}.json: ${response.status}`);
  return response.json();
}

function start(people, picks, replays) {
  const { days, rankers } = people;
  const end = days + 0.999; // the last moment of the review-only day
  const info = Object.fromEntries(rankers.map((r) => [r.name, r]));
  const loaded = new Map(picks.map((name, i) => [name, replays[i]]));
  const shown = [...replays]; // the replay in each panel
  let selected = null;
  let time = 0; // in days; the fraction is how far through the day we are
  let playing = false;
  let drawnDay = null; // the day the numbers and card currently describe

  $("#message").hidden = true;
  $("#app").hidden = false;
  const scene = createScene($("#scene"), people);
  shown.forEach((replay, i) => scene.setReplay(i, replay));
  // Resizing clears the canvas, so do it in frame(), right before the next draw.
  let resized = true;
  new ResizeObserver(() => (resized = true)).observe($("#scene"));

  function setPlaying(on) {
    if (on && time >= end) time = 0;
    playing = on;
    $("#play").textContent = on ? "Pause" : "Play";
  }

  function renderStats(day) {
    $$(".stats").forEach((box, i) => {
      const { matches, zeroMatchPct, unreadPct } = statsThrough(shown[i], day);
      const stat = (label, value) =>
        el("div", {}, el("dt", { textContent: label }), el("dd", { textContent: value }));
      box.replaceChildren(
        stat("matches so far", matches.toLocaleString("en-US")),
        stat("people with no match", `${zeroMatchPct.toFixed(1)}%`),
        stat("likes never read", `${unreadPct.toFixed(1)}%`),
        el("span", { className: "run", textContent: "one run" }),
      );
    });
  }

  function historySection(replay, day) {
    const { side, id } = selected;
    const h = personHistory(replay, side, id, day);
    const direct = h.days.flatMap((d) => d.shown).filter((s) => s.outcome === "matched").length;
    const likedBack = h.matches - direct;
    const matches = !h.matches
      ? "No matches yet."
      : `${h.matches} ${h.matches === 1 ? "match" : "matches"}` +
        (likedBack ? `, ${likedBack} from liking someone back.` : ".");
    const likes = h.likesReceived
      ? `Received ${h.likesReceived} ${h.likesReceived === 1 ? "like" : "likes"} and read ${h.likesRead}.`
      : "No likes received yet.";

    const other = SIDES[1 - side].one;
    const item = (s) =>
      el(
        "li",
        { className: s.outcome },
        el("span", { textContent: s.position + 1 }),
        el("span", { textContent: `${other} ${s.id + 1}` }),
        el("span", { textContent: OUTCOMES[s.outcome] }),
        el("span", { className: "muted", textContent: s.reason }),
        el("span", {
          className: "muted",
          textContent: `Profile fit ${percent(s.profileFit)}, hidden fit ${percent(s.hiddenFit)}`,
        }),
      );
    return [
      el("h3", { textContent: info[replay.ranker].label }),
      el("p", { textContent: `${matches} ${likes}` }),
      ...h.days.flatMap((d) => [
        el("h4", { textContent: `Shown on day ${d.day + 1}` }),
        el("ol", {}, ...d.shown.map(item)),
      ]),
    ];
  }

  function renderCard(day) {
    const card = $("#card");
    card.hidden = !selected;
    if (!selected) return;
    const { key, one, many } = SIDES[selected.side];
    const { appeal, traits } = people.sides[key];
    const level = (x) => (x < 1 / 3 ? "low" : x < 2 / 3 ? "medium" : "high");
    const [youngest, oldest] = people.age_range;
    const describe = (name, x) =>
      name === "age" ? Math.round(youngest + x * (oldest - youngest)) : level(x);
    const close = el("button", { type: "button", textContent: "Close", onclick: () => select(null) });
    // The same algorithm in both panels has the same history, so list it once.
    const sections = [...new Set(shown)].flatMap((replay) => historySection(replay, day));
    const scroll = card.scrollTop;
    card.replaceChildren(
      el("div", { className: "top" }, el("h2", { textContent: `${one} ${selected.id + 1}` }), close),
      el("p", {
        className: "muted",
        textContent: `More appealing than ${Math.floor(100 * appeal[selected.id])}% of ${many}`,
      }),
      el(
        "dl",
        { className: "traits" },
        ...people.traits.map((name, k) =>
          el(
            "div",
            {},
            el("dt", { textContent: name }),
            el("dd", { textContent: describe(name, traits[selected.id][k]) }),
          ),
        ),
      ),
      el("p", {
        className: "muted note",
        textContent:
          "Fit compares each person shown with everyone else: 100% suits this person's type best. " +
          "Hidden fit is a vibe no profile shows, so an algorithm can only pick it up from likes.",
      }),
      ...sections,
    );
    card.scrollTop = scroll;
  }

  function select(person) {
    selected = person;
    if (person) scene.select(person.side, person.id);
    else scene.clearSelection();
    $("#card").scrollTop = 0;
    drawnDay = null;
  }

  $$(".head").forEach((head, i) => {
    const picker = head.querySelector("select");
    const blurb = head.querySelector(".blurb");
    for (const r of rankers) {
      const label = r.available ? r.label : `${r.label} (not implemented yet)`;
      picker.append(el("option", { value: r.name, textContent: label, disabled: !r.available }));
    }
    picker.value = picks[i];
    blurb.textContent = info[picks[i]].blurb;
    picker.addEventListener("change", async () => {
      const name = picker.value;
      try {
        if (!loaded.has(name)) loaded.set(name, indexReplay(await fetchJson(name), people));
      } catch (error) {
        console.error(error);
        setPlaying(false);
        showMessage(
          `Couldn't load the saved run for ${info[name].label}. Reload the page, or export again.`,
          { help: true },
        );
        return;
      }
      if (picker.value !== name) return; // picked something else while this was loading
      shown[i] = loaded.get(name);
      scene.setReplay(i, shown[i]);
      blurb.textContent = info[name].blurb;
      drawnDay = null;
    });
  });

  $("#timeline").max = end;
  $("#timeline").addEventListener("input", (e) => {
    setPlaying(false);
    time = Number(e.target.value);
  });
  $("#play").addEventListener("click", () => setPlaying(!playing));
  addEventListener("keydown", (e) => {
    if (e.key === "Escape") select(null);
    // Space already presses a focused button and opens a focused picker.
    if (e.key === " " && !["BUTTON", "SELECT"].includes(e.target.tagName)) {
      e.preventDefault();
      setPlaying(!playing);
    }
  });
  scene.onPick(select);

  let last = null;
  function frame(now) {
    const elapsed = last === null ? 0 : Math.min((now - last) / 1000, 0.1); // no jump after a hidden tab
    last = now;
    if (playing) {
      time = Math.min(end, time + (elapsed * Number($("#speed").value)) / SECONDS_PER_DAY);
      if (time >= end) setPlaying(false);
    }
    const day = Math.floor(time);
    if (day !== drawnDay) {
      drawnDay = day;
      $("#day").textContent = day < days ? `Day ${day + 1} of ${days}` : "Last replies";
      renderStats(day);
      renderCard(day);
    }
    $("#timeline").value = time;
    if (resized) {
      resized = false;
      scene.resize();
    }
    scene.draw(day, time - day);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
}

async function main() {
  let people;
  let picks;
  let replays;
  try {
    people = await fetchJson("people");
    picks = defaultPicks(people.rankers);
    if (!picks) throw new Error("no algorithm has a saved run");
    replays = await Promise.all(
      picks.map(async (name) => indexReplay(await fetchJson(name), people)),
    );
  } catch (error) {
    console.error(error);
    showMessage("There are no saved runs to show yet.", { help: true });
    return;
  }
  try {
    start(people, picks, replays);
  } catch (error) {
    console.error(error);
    showMessage("This page needs WebGL for its 3D view, and it couldn't start in this browser.", {
      help: false,
    });
  }
}

main();
