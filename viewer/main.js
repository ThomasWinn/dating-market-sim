// The page: what's selected, what the panels say, and the clock. Drawing is scene.js, and the rules for
// who stands where are stage.js.
import { createFlying } from "./flying.js";
import { chatOf, COUPLE, indexReplay, matchCounts, personHistory, QUIT, statsThrough } from "./replay.js";
import { chartRows, headline, MEASURES, measuresFor, personRows, why } from "./results.js";
import { createScene } from "./scene.js";
import { clamp, crowdSpots, declutter, liftAt, MORNING, parsePerson, placeLikes, presence } from "./stage.js";
import { tourSteps } from "./tour.js";

const SECONDS_PER_DAY = 16;
const OUTCOME = { passed: "Passed", waiting: "Liked, waiting", unread: "Never read", declined: "Turned down", matched: "Matched" };

const $ = (s) => document.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};
const nameOf = (side, id) => `${side ? "Woman" : "Man"} ${id + 1}`;
const nameTag = (side, id) => el("span", { className: side ? "w" : "m", textContent: nameOf(side, id) });
const plural = (n, one, many) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
const matchWord = (n) => plural(n, "match", "matches");

const json = async (path) => {
  const response = await fetch(`data/${path}.json`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`data/${path}.json: ${response.status}`);
  return response.json();
};

async function main() {
  const [basic, real] = await Promise.all([json("people"), json("life/people")]);
  const { n, days } = basic;
  const end = days + MORNING;
  const spots = ["a", "b"].map((s, side) => crowdSpots(basic.sides[s].appeal, side));
  const canvas = $("#scene");
  const scene = createScene(canvas, spots);

  let life = false;
  const people = () => (life ? real : basic);
  let run = null;
  let time = 0.42;
  let playing = true;
  let picked = null; // {side, id} for a person, {mini} for a like
  let hovered = null;
  let showResults = false;
  let measure = "matches";
  let top = [[], []]; // the five most liked per side
  let likesDay = 0; // whose likes are on screen: yesterday's in the morning
  let drawnDay = null; // null = the panels need redrawing
  let tour = null; // {steps, i, left}
  const redraw = () => { drawnDay = null; };

  // ---------- runs ----------
  const loaded = new Map();
  async function load(name, inLife) {
    const path = `${inLife ? "life/" : ""}${name}`;
    if (!loaded.has(path)) {
      const replay = indexReplay(await json(path), inLife ? real : basic);
      const ready = { ...replay, ...placeLikes(replay, spots) };
      if (ready.life) {
        for (const m of ready.minis.flat()) {
          if (m.outcome === "matched") m.talked = chatOf(ready, m.side, m.from, m.to).talked;
        }
      }
      loaded.set(path, ready);
    }
    return loaded.get(path);
  }
  let wanted = 0;
  async function show(name, inLife = life) {
    const mine = ++wanted;
    const next = await load(name, inLife);
    if (mine !== wanted) return; // they've picked another one since
    [run, life] = [next, inLife];
    if (picked?.mini) picked = null;
    $("#ranker").value = name;
    $("#life").checked = life;
    $("#life-key").hidden = !life;
    $("#blurb").textContent = people().rankers.find((r) => r.name === name).blurb;
    redraw();
  }

  // ---------- picking and visiting ----------
  const flying = createFlying(scene.camera, canvas, {
    onSteer: () => {},
    onHover: (x, y) => {
      hovered = run && scene.pick(x, y, run, time);
      canvas.style.cursor = hovered ? "pointer" : "grab";
    },
    onClick: (x, y) => {
      const hit = scene.pick(x, y, run, time);
      if (hit && !hit.mini) return visit(hit.side, hit.id);
      select(hit);
    },
  });
  function select(thing) {
    picked = thing;
    if (!thing) flying.leave();
    showResults = false;
    redraw();
  }
  function visit(side, id) {
    select({ side, id });
    flying.visit(() => [side, spots[side][id], liftAt(run, side, id, time)]);
  }
  function overview() {
    select(null);
    flying.look("overview");
  }

  // ---------- panels ----------
  const row = (side, id, right, note) =>
    el("li", {}, el("button", { type: "button", onclick: () => visit(side, id) },
      nameTag(side, id), el("span", { textContent: right }),
      ...(note ? [el("span", { className: "soft", textContent: note })] : [])));
  const barRow = ({ name, label, share }, right, extra) => {
    const button = el("button", { type: "button", onclick: () => show(name).catch(fail) },
      el("span", { textContent: label }), el("span", { textContent: right }),
      el("span", { className: "meter" }, el("span")),
      ...(extra ? [el("span", { className: "soft", textContent: extra })] : []));
    button.setAttribute("aria-current", String(name === run.ranker));
    button.querySelector(".meter span").style.width = `${100 * share}%`;
    if (!share) button.querySelector(".meter").style.visibility = "hidden";
    return el("li", {}, button);
  };
  const soft = (text, more = "") => el("p", { className: `soft ${more}`, textContent: text });
  const closeButton = (onclick) => el("button", { type: "button", textContent: "Close", onclick });

  function renderStats(day) {
    const s = statsThrough(run, day);
    const stat = (value, label) => el("div", { className: "soft" }, el("b", { textContent: value }), label);
    const pct = (x) => `${x.toFixed(0)}%`;
    const count = (x) => x.toLocaleString("en-US");
    $("#stats").replaceChildren(
      stat(count(s.matches), "matches"),
      stat(pct(s.zeroMatchPct), "no match yet"),
      stat(pct(s.unreadPct), "likes never read"),
      ...(life ? [stat(count(s.chats), "conversations"), stat(count(s.couples), "couples left"), stat(count(s.gaveUp), "gave up")] : []),
    );
  }

  function resultsPanel() {
    const options = measuresFor(people());
    if (!options.includes(measure)) measure = "matches";
    const m = MEASURES[measure];
    const rows = chartRows(people(), m);
    const list = (some) => el("ol", {}, ...some.map((r) => barRow(r, r.text)));
    const menu = el("select", { onchange: (e) => { measure = e.target.value; redraw(); } },
      ...options.map((k) => el("option", { value: k, textContent: MEASURES[k].label, selected: k === measure })));
    menu.setAttribute("aria-label", "What to compare");
    return [
      el("h2", { textContent: `Results after ${days} days` }),
      el("p", { textContent: headline(people(), run.ranker) }),
      soft(why(run.ranker, people().results[run.ranker].summary), "why"),
      menu,
      ...(m.note ? [soft(m.note)] : []),
      list(rows.filter((r) => !r.cheats)),
      el("h3", { textContent: "These cheat: they read people's minds" }),
      list(rows.filter((r) => r.cheats)),
      soft("One run each, on the same made-up people. Click one to watch it.", "why"),
      closeButton(() => { showResults = false; redraw(); }),
    ];
  }

  function likePanel({ mini: m }, day) {
    const known = day > m.day ? m.outcome : "waiting";
    const what = {
      matched: "They liked them back.",
      waiting: "No answer yet.",
      declined: "It didn't lead to a new match.",
      unread: "It was never read.",
    }[known];
    const counts = run.counts;
    return [
      el("h2", { textContent: known === "matched" ? "A match" : "A like" }),
      el("p", {}, nameTag(m.side, m.from), " liked ", nameTag(1 - m.side, m.to), ` on day ${m.day + 1}.`),
      soft(what),
      el("h3", { textContent: "Visit" }),
      el("ol", {}, ...[[m.side, m.from], [1 - m.side, m.to]].map(([s, id]) => row(s, id, matchWord(counts[s][id])))),
      closeButton(() => select(null)),
    ];
  }

  // How someone came or went, in real life.
  function comings(side, id, day) {
    const { joined, left, why: reason, chats } = run.life;
    const out = [];
    if (joined[side][id] > day) return [`Joins on day ${joined[side][id] + 1}.`];
    if (joined[side][id]) out.push(`Joined on day ${joined[side][id] + 1}.`);
    if (left[side][id] >= 0 && left[side][id] < day) {
      const when = `after day ${left[side][id] + 1}`;
      if (reason[side][id] === QUIT) out.push(`Gave up and left ${when}.`);
      if (reason[side][id] === COUPLE) {
        const [me, them] = side ? [chats.b, chats.a] : [chats.a, chats.b];
        const i = me.findIndex((p, k) => p === id && chats.couple[k]);
        out.push(`Swapped numbers with ${nameOf(1 - side, them[i])}, and both left ${when}.`);
      }
    }
    return out;
  }

  function personPanel({ side, id }, day) {
    const { traits, age_range: [young, old] } = basic;
    const { appeal, traits: values } = basic.sides["ab"[side]];
    const level = (x) => (x < 1 / 3 ? "low" : x < 2 / 3 ? "medium" : "high");
    const h = personHistory(run, side, id, day);
    const today = h.days.at(-1);
    const sent = { matched: 0, declined: 0, unread: 0, waiting: 0 };
    for (const p of h.days.flatMap((d) => d.shown)) if (p.outcome !== "passed") sent[p.outcome]++;
    const total = sent.matched + sent.declined + sent.unread + sent.waiting;
    const news = (run.minis[day - 1] ?? [])
      .filter((m) => m.outcome === "matched" && (m.side === side ? m.from : m.to) === id)
      .map((m) => ({ other: m.side === side ? m.to : m.from, talked: m.talked }));
    const about = traits.map((t, i) =>
      `${t} ${t === "age" ? Math.round(young + values[id][i] * (old - young)) : level(values[id][i])}`);
    return [
      el("h2", {}, nameTag(side, id)),
      soft(`More appealing than ${Math.floor(100 * appeal[id])}% of ${side ? "women" : "men"}`),
      ...(run.life ? comings(side, id, day).map((text) => el("p", { textContent: text })) : []),
      el("p", { textContent: `${matchWord(h.matches)}. ${plural(h.likesReceived, "like", "likes")} received, ${h.likesRead} read.` }),
      el("p", {
        textContent: total
          ? `Sent ${plural(total, "like", "likes")}: ${sent.matched} matched, ${sent.declined} turned down, ${sent.unread} never read, ${sent.waiting} waiting.`
          : "Hasn't sent any likes yet.",
      }),
      soft(about.join(" · ")),
      el("h3", { textContent: "Their matches under each algorithm" }),
      el("ol", {}, ...personRows(people(), side, id).map((r) => barRow(r, String(r.matches)))),
      ...(news.length ? [
        el("h3", { textContent: `Matched on day ${day + 1}` }),
        el("ol", {}, ...news.map(({ other, talked }) => row(1 - side, other,
          talked === undefined ? `${matchWord(run.counts[1 - side][other])} so far` : talked ? "talking" : "went quiet"))),
      ] : []),
      ...(today ? [
        el("h3", { textContent: `Shown on day ${today.day + 1}, in order` }),
        el("ol", {}, ...today.shown.map((p) => row(1 - side, p.id, OUTCOME[p.outcome], p.reason))),
      ] : []),
      closeButton(() => select(null)),
    ];
  }

  function mostLikedPanel() {
    return [
      el("h2", { textContent: `Most liked on day ${likesDay + 1}` }),
      soft("They wear crowns. A taller tower is more likes."),
      ...[1, 0].flatMap((side) => [
        el("h3", { textContent: side ? "Women" : "Men" }),
        el("ol", {}, ...top[side].slice(0, 3).map(({ id, likes }) => row(side, id, plural(likes, "like", "likes")))),
      ]),
    ];
  }

  function newDay(day, morning) {
    drawnDay = `${day}/${morning}`;
    run.counts = matchCounts(run, day);
    likesDay = clamp(morning ? day - 1 : day, 0, days - 1);
    top = run.received[likesDay].map((likes) => [...likes.keys()]
      .sort((a, b) => likes[b] - likes[a]).slice(0, 5)
      .filter((id) => likes[id]).map((id) => ({ id, likes: likes[id] })));
    $("#day").textContent = day < days ? `Day ${day + 1} of ${days}` : "Last replies";
    renderStats(day);
    const panel = $("#side");
    const kind = showResults ? "results" : picked?.mini ? "like" : picked ? `${picked.side}/${picked.id}` : "top";
    const was = panel.dataset.kind === kind ? panel.scrollTop : 0; // keep their place in the same card
    panel.replaceChildren(...(showResults ? resultsPanel() : picked?.mini ? likePanel(picked, day) : picked ? personPanel(picked, day) : mostLikedPanel()));
    panel.dataset.kind = kind;
    panel.scrollTop = was;
    panel.hidden = Boolean(tour) && !showResults;
    $("#results").setAttribute("aria-pressed", String(showResults));
  }

  // ---------- name tags ----------
  const tags = [];
  const widths = new Map();
  function placeTags(wantedTags) {
    const boxes = wantedTags.map(({ text, x, y, z }, i) => {
      tags[i] ??= $("#tags").appendChild(el("div", { className: "tag" }));
      if (tags[i].textContent !== text) tags[i].textContent = text;
      const at = scene.project(x, y, z);
      if (!at) return null;
      if (!widths.has(text)) {
        tags[i].hidden = false;
        widths.set(text, tags[i].offsetWidth);
      }
      const w = widths.get(text);
      return { x: clamp(at.x - w / 2, 4, innerWidth - w - 4), y: at.y - 24, w, h: 24 };
    });
    const panels = ["#top", "#side", "#bar"].map((s) => $(s).getBoundingClientRect())
      .map(({ x, y, width, height }) => ({ x, y, w: width, h: height }));
    const keep = declutter(boxes, panels);
    tags.forEach((tag, i) => {
      tag.hidden = !keep[i];
      if (keep[i]) tag.style.transform = `translate(${boxes[i].x}px, ${boxes[i].y}px)`;
    });
  }
  function labels({ heads, matched }) {
    const out = [];
    const person = (p, text, gap) => {
      if (!p || p.mini || !heads[p.side].has(p.id)) return;
      const [x, z] = spots[p.side][p.id];
      const above = matched[p.side].has(p.id) ? 1.5 : 0.6;
      out.push({ text, x, y: heads[p.side].get(p.id) + above + gap, z });
    };
    person(picked, picked && !picked.mini && nameOf(picked.side, picked.id), 0);
    if (picked?.mini) {
      const at = scene.likeAt(picked.mini);
      if (at) out.push({ text: `${nameOf(picked.mini.side, picked.mini.from)}'s like`, x: at.x, y: at.y + 0.95, z: at.z });
    }
    if (hovered && !(hovered.side === picked?.side && hovered.id === picked?.id)) {
      person(hovered, !hovered.mini && nameOf(hovered.side, hovered.id), 0);
    }
    if (!picked || picked.mini) {
      const stars = top.flatMap((list, side) => list.slice(0, 3).map((p) => ({ ...p, side })));
      stars.sort((a, b) => b.likes - a.likes);
      for (const p of stars) person(p, `${nameOf(p.side, p.id)}: ${plural(p.likes, "like", "likes")}`, 0.3);
    }
    return out;
  }

  // ---------- the clock ----------
  function setPlaying(on) {
    if (on && time >= end) {
      time = 0;
      showResults = false;
    }
    playing = on;
    $("#play").textContent = on ? "Pause" : "Play";
  }
  function caption(f, day) {
    if (time >= end - 0.01) return "The end. Pale people never got a match.";
    if (f >= MORNING) return "Daytime: people send out new likes";
    return day ? "Morning: people answer yesterday's likes" : "Morning: nobody has any likes yet";
  }
  let last = null;
  function frame(ms) {
    const dt = last === null ? 0 : Math.min((ms - last) / 1000, 0.1);
    last = ms;
    if (playing) {
      const speed = tour ? tour.steps[tour.i].speed : Number($("#speed").value);
      time = Math.min(end, time + (dt * speed) / SECONDS_PER_DAY);
      if (time >= end && !tour) {
        setPlaying(false);
        if (!picked) showResults = true; // the run is over: say how it went
        redraw();
      }
    }
    if (tour && (tour.left -= dt) <= 0) nextStep();
    const day = Math.floor(time);
    const f = time - day;
    if (`${day}/${f < MORNING}` !== drawnDay) newDay(day, f < MORNING);
    flying.move(dt);
    if (!document.hidden) scene.keepUp(dt); // before drawing, because it clears the picture
    placeTags(labels(scene.draw({ run, time, picked, hovered, top }, ms / 1000, dt)));
    if (!tour) {
      const text = caption(f, day);
      if ($("#caption").textContent !== text) $("#caption").textContent = text;
    }
    $("#timeline").value = time;
    requestAnimationFrame(frame);
  }

  // ---------- the tour ----------
  async function startTour() {
    welcome(false);
    const steps = tourSteps(basic, real, await load("popularity", false));
    await load("two_tower", false); // so the switch halfway through is instant
    tour = { steps, i: -1, left: 0 };
    document.body.classList.add("touring");
    $("#tour-buttons").hidden = false;
    load("popularity", true).catch(fail);
    nextStep();
  }
  async function nextStep() {
    const i = tour.i + 1;
    if (i >= tour.steps.length) return endTour();
    const step = tour.steps[i];
    Object.assign(tour, { i, left: Infinity }); // the wait starts once everything has loaded
    await show(step.ranker, step.life);
    if (tour?.i !== i) return; // they moved on while it loaded
    tour.left = step.seconds;
    time = step.time;
    if (step.bestMorning) {
      const { side, id } = step.person;
      const got = run.matchesByDay.map((d) => d.filter((m) => (m.side === side ? m.from : m.to) === id).length);
      time = got.indexOf(Math.max(...got)) + 0.16;
    }
    setPlaying(step.speed > 0); // the results step stands still on the last day
    if (step.person) visit(step.person.side, step.person.id);
    else {
      select(null);
      flying.look(step.view ?? "overview");
    }
    showResults = Boolean(step.results);
    if (step.results) measure = step.results;
    $("#caption").textContent = step.text;
    $("#tour-step").textContent = `${i + 1} of ${tour.steps.length}`;
    $("#tour-next").textContent = i === tour.steps.length - 1 ? "Done" : "Next";
    redraw();
  }
  function endTour() {
    tour = null;
    document.body.classList.remove("touring");
    $("#tour-buttons").hidden = true;
    redraw();
  }
  function welcome(on) {
    $("#welcome").hidden = !on;
    if (on) return $("#start-tour").focus();
    try { localStorage.setItem("welcomed", "yes"); } catch { /* private window: it just shows again */ }
  }

  // ---------- wiring ----------
  for (const r of basic.rankers.filter((r) => r.available)) $("#ranker").append(el("option", { value: r.name, textContent: r.label }));
  $("#join-day").textContent = real.join_day + 1;
  $("#ranker").addEventListener("change", (e) => show(e.target.value).catch(fail));
  $("#life").addEventListener("change", (e) => show(run.ranker, e.target.checked).catch(fail));
  $("#timeline").max = end;
  $("#timeline").addEventListener("input", (e) => {
    setPlaying(false);
    time = Number(e.target.value);
  });
  $("#play").addEventListener("click", () => {
    setPlaying(!playing);
    redraw();
  });
  $("#home").addEventListener("click", overview);
  $("#results").addEventListener("click", () => { showResults = !showResults; redraw(); });
  $("#tour").addEventListener("click", () => startTour().catch(fail));
  $("#start-tour").addEventListener("click", () => startTour().catch(fail));
  $("#skip-tour").addEventListener("click", () => welcome(false));
  $("#tour-next").addEventListener("click", () => nextStep().catch(fail));
  $("#tour-stop").addEventListener("click", endTour);
  $("#search").addEventListener("submit", (e) => {
    e.preventDefault();
    const found = parsePerson($("#find").value, n);
    const missing = found && !found.error && !presence(run.life, found.side, found.id, time).here;
    const note = found?.error ?? (missing ? `${nameOf(found.side, found.id)} isn't on the app on this day.` : "");
    $("#find-error").textContent = note;
    $("#find-error").hidden = !note;
    if (found && !found.error) {
      visit(found.side, found.id);
      $("#find").value = "";
      $("#find").blur();
    }
  });
  addEventListener("keydown", (e) => {
    if (e.key === "Escape") return tour ? endTour() : select(null);
    if (e.key === " " && !["BUTTON", "SUMMARY", "INPUT", "SELECT"].includes(e.target.tagName)) {
      e.preventDefault();
      setPlaying(!playing);
      redraw();
    }
  });

  await show("popularity");
  $("#message").hidden = true;
  for (const id of ["#top", "#side", "#bar"]) $(id).hidden = false;
  let welcomed = null;
  try { welcomed = localStorage.getItem("welcomed"); } catch { /* private window */ }
  welcome(!welcomed);
  requestAnimationFrame(frame);

  // For checking the page from the console.
  window.viewer = {
    scene, show, visit, overview,
    set: (t) => { setPlaying(false); time = t; },
    get state() { return { time, life, ranker: run.ranker, picked, showResults, tour: tour?.i, top }; },
  };
}

function fail(error) {
  console.error(error);
  $("#message-text").textContent = `Something went wrong: ${error.message}`;
  $("#message").hidden = false;
}

main().catch(fail);
