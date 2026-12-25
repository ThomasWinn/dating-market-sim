// THROWAWAY DEMO. Every like is a mini copy of the sender that runs to the person they like,
// waits, and gets its answer the next morning. Everything is worked out from (run, time), so the
// timeline can jump anywhere.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { indexReplay, matchCounts, personHistory, statsThrough } from "../replay.js";

const SECONDS_PER_DAY = 16;
const MORNING = 0.4; // share of the day spent answering yesterday's likes
const MINI = 0.46;
const FACE = [Math.PI / 2 - 0.6, -Math.PI / 2 + 0.6]; // turned toward the other side and the camera
const COLOR = [new THREE.Color(0x2f86f6), new THREE.Color(0xff4f9e)];
const PALE = [new THREE.Color(0xa9bede), new THREE.Color(0xe3b1c8)];
const SENT = new THREE.Color(0x7a5cf0); // likes sent by the person you clicked
// More than RING likes in a day and the minis stack into a tower with the person on top.
const RING = 11;
const LAYER = [[0, 1], [0.62, 6], [1.2, 12]]; // radius, minis: 19 a layer
const LAYER_SIZE = 19;
const LAYER_HEIGHT = 0.62;
const towerHeight = (n) => (n <= RING ? 0 : Math.ceil(n / LAYER_SIZE) * LAYER_HEIGHT);
const GREY = new THREE.Color(0x8d8a96);
const ONE = ["Man", "Woman"];
const OUTCOME = { passed: "Passed", waiting: "Liked, waiting", unread: "Never read", declined: "Turned down", matched: "Matched" };

const $ = (s) => document.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (x) => x * x * (3 - 2 * x);
const hash = (i, k) => (i * k) % 1;
const matchWord = (n) => `${n} ${n === 1 ? "match" : "matches"}`;
const nameOf = (side, id) => `${ONE[side]} ${id + 1}`;
const nameTag = (side, id) => el("span", { className: side ? "w" : "m", textContent: nameOf(side, id) });

// One merged shape. Vertex colors multiply the person's color, so eyes stay dark on everyone.
function character(detail) {
  const parts = [];
  const add = (geometry, [r, g, b], move) => {
    let g2 = geometry.index ? geometry.toNonIndexed() : geometry;
    g2.deleteAttribute("uv");
    if (move) g2.applyMatrix4(move);
    const n = g2.attributes.position.count;
    g2.setAttribute("color", new THREE.BufferAttribute(new Float32Array(3 * n).map((_, i) => [r, g, b][i % 3]), 3));
    parts.push(g2);
  };
  const at = (x, y, z, sx = 1, sy = sx, sz = sx, rx = 0, rz = 0) =>
    new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, 0, rz)), new THREE.Vector3(sx, sy, sz));
  const ball = () => new THREE.SphereGeometry(1, detail, Math.ceil(detail * 0.7));
  const white = [1, 1, 1];
  const outline = new THREE.SplineCurve(
    [[0.001, 0.14], [0.36, 0.17], [0.58, 0.42], [0.57, 0.8], [0.46, 1.2], [0.36, 1.48], [0.19, 1.68], [0.001, 1.74]].map((p) => new THREE.Vector2(...p)),
  ).getPoints(detail);
  add(new THREE.LatheGeometry(outline, detail * 2), white);
  for (const s of [-1, 1]) {
    add(ball(), white, at(0.6 * s, 0.8, 0.04, 0.13, 0.33, 0.17, 0, 0.42 * s)); // arm
    add(ball(), white, at(0.25 * s, 0.13, 0.08, 0.21, 0.15, 0.27)); // foot
    add(ball(), [0.02, 0.02, 0.04], at(0.19 * s, 1.26, 0.385, 0.085, 0.115, 0.06, -0.25)); // eye
    if (detail > 8) {
      add(ball(), [6, 6, 6], at(0.19 * s + 0.028, 1.305, 0.435, 0.026)); // glint
      add(ball(), [1.25, 0.62, 0.72], at(0.31 * s, 1.08, 0.4, 0.075, 0.045, 0.03, -0.25)); // cheek
    }
  }
  if (detail > 8) {
    add(new THREE.TorusGeometry(0.085, 0.016, 6, 14, Math.PI), [0.02, 0.02, 0.04], at(0, 1.14, 0.492, 1, 0.8, 1, -0.38, Math.PI)); // smile
    add(new THREE.TorusGeometry(0.1, 0.035, 8, 14, Math.PI * 1.25), white, at(0.07, 1.8, 0, 1, 1, 1, 0, 0.9)); // curl on top
  }
  return mergeGeometries(parts);
}

function heart() {
  const s = new THREE.Shape();
  s.moveTo(0, -0.5);
  s.bezierCurveTo(-0.9, 0.1, -0.55, 0.75, 0, 0.32);
  s.bezierCurveTo(0.55, 0.75, 0.9, 0.1, 0, -0.5);
  return new THREE.ExtrudeGeometry(s, { depth: 0.12, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 2, curveSegments: 8 });
}

function crown() {
  const s = new THREE.CylinderGeometry(0.34, 0.27, 0.3, 10, 1, true);
  const p = s.attributes.position;
  for (let i = 0; i < p.count; i++) if (p.getY(i) > 0 && i % 2) p.setY(i, -0.02);
  s.computeVertexNormals();
  return s;
}

// A list of things to draw this frame, all the same shape.
class Batch {
  constructor(scene, geometry, material, capacity) {
    this.mesh = new THREE.InstancedMesh(geometry, material, capacity);
    this.mesh.setColorAt(0, GREY);
    this.mesh.frustumCulled = false;
    this.count = 0;
    scene.add(this.mesh);
  }
  add(x, y, z, yaw, size, stretch, color) {
    const m = this.mesh.instanceMatrix.array;
    const o = 16 * this.count;
    const c = Math.cos(yaw) * size;
    const s = Math.sin(yaw) * size;
    m[o] = c; m[o + 1] = 0; m[o + 2] = -s; m[o + 3] = 0;
    m[o + 4] = 0; m[o + 5] = size * stretch; m[o + 6] = 0; m[o + 7] = 0;
    m[o + 8] = s; m[o + 9] = 0; m[o + 10] = c; m[o + 11] = 0;
    m[o + 12] = x; m[o + 13] = y; m[o + 14] = z; m[o + 15] = 1;
    if (color) color.toArray(this.mesh.instanceColor.array, 3 * this.count);
    this.count++;
  }
  done() {
    this.mesh.count = this.count;
    this.mesh.instanceMatrix.needsUpdate = this.mesh.instanceColor.needsUpdate = true;
    this.count = 0;
  }
}

const json = async (name) => {
  const r = await fetch(`../data/${name}.json`, { cache: "no-cache" });
  if (!r.ok) throw new Error(`Couldn't load ${name}.json`);
  return r.json();
};

async function main() {
  const people = await json("people");
  const end = people.days + MORNING;
  const info = Object.fromEntries(people.rankers.map((r) => [r.name, r]));

  // Where everyone stands: the most appealing in the middle of their own crowd.
  const home = people.n.map((n, side) => {
    const order = [...Array(n).keys()].sort((i, j) => people.sides["ab"[side]].appeal[j] - people.sides["ab"[side]].appeal[i]);
    const spots = [];
    order.forEach((id, k) => {
      const r = 1.85 * Math.sqrt(k + 0.5);
      spots[id] = [(side ? 43 : -49) + r * Math.cos(k * 2.39996), r * Math.sin(k * 2.39996)];
    });
    return spots;
  });

  // Each like's place around, or in the tower under, the person it was sent to.
  function prepare(replay) {
    const { inbox } = replay;
    const minis = Array.from({ length: people.days + 1 }, () => []);
    const received = minis.map(() => people.n.map((n) => new Uint16Array(n)));
    inbox.side.forEach((toSide, i) => {
      const day = inbox.day_sent[i];
      const from = inbox.sender[i];
      const to = inbox.recipient[i];
      const pair = toSide ? from * people.n[1] + to : to * people.n[1] + from;
      const outcome = inbox.liked_back[i] ? "matched" : inbox.day_reviewed[i] >= 0 || replay.matchDay.get(pair) <= day + 1 ? "declined" : "unread";
      received[day][toSide][to]++;
      minis[day].push({ i, day, side: 1 - toSide, from, to, outcome, h: hash(i, 0.618034) });
    });
    // A person's matches line up in front of them, like a group photo.
    const beside = (seen, side, id) => {
      const key = side * 10000 + id;
      let k = seen.get(key) ?? 0;
      seen.set(key, k + 1);
      let row = 0;
      for (; k >= 4 + 2 * row; row++) k -= 4 + 2 * row;
      const radius = 1.25 + 0.62 * row;
      const a = FACE[side] + ((k % 2 ? 1 : -1) * (Math.floor(k / 2) + 0.5) * 0.72) / radius;
      const [x, z] = home[side][id];
      return { x: x + radius * Math.sin(a), z: z + radius * Math.cos(a) };
    };
    minis.forEach((list, day) => {
      const placed = new Map();
      const seen = new Map();
      list.sort((a, b) => a.h - b.h); // first to arrive gets the lowest place
      for (const m of list) {
        const toSide = 1 - m.side;
        const key = toSide * 10000 + m.to;
        const n = received[day][toSide][m.to];
        const [x, z] = home[toSide][m.to];
        let k = placed.get(key) ?? 0;
        placed.set(key, k + 1);
        let radius = 1.2;
        let angle = (k * 2 * Math.PI) / RING + 0.4;
        let y = 0;
        if (n > RING) {
          const layer = Math.floor(k / LAYER_SIZE);
          k %= LAYER_SIZE;
          let room;
          for ([radius, room] of LAYER) { if (k < room) break; k -= room; }
          angle = (k * 2 * Math.PI) / room + layer * 0.4;
          y = layer * LAYER_HEIGHT;
        }
        Object.assign(m, { x: x + radius * Math.cos(angle), y, z: z + radius * Math.sin(angle), angle, tower: n > RING });
        [m.fx, m.fz] = home[m.side][m.from];
        if (m.outcome === "matched") {
          m.byTo = beside(seen, toSide, m.to);
          m.byFrom = beside(seen, m.side, m.from);
        }
      }
    });
    return { ...replay, minis, received };
  }

  // How high this person is standing right now.
  // Likes that became matches this morning, for one person or (null) for everyone.
  const matchesOf = (p, day) =>
    (run.minis[day - 1] ?? []).filter((m) => m.outcome === "matched" && (!p || (m.side === p.side ? m.from : m.to) === p.id));
  const sink = (f) => ease(clamp((f - 0.1) / 0.12));
  function lift(side, id) {
    const day = Math.floor(time);
    const f = time - day;
    if (f < MORNING) return day ? towerHeight(run.received[day - 1][side][id]) * (1 - sink(f)) : 0;
    return day < people.days ? towerHeight(run.received[day][side][id]) * clamp((f - MORNING - 0.33) / 0.24) : 0;
  }

  // ---------- scene ----------
  const renderer = new THREE.WebGLRenderer({ canvas: $("#scene"), antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  const scene = new THREE.Scene();
  const sky = new THREE.Color(0xeceaf6);
  scene.background = sky;
  scene.fog = new THREE.Fog(sky, 110, 330);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.42;
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(-20, 60, 50);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 600);
  const floor = (r, x, y, color) => {
    const mesh = new THREE.Mesh(new THREE.CircleGeometry(r, 96).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color }));
    mesh.position.set(x, y, 0);
    scene.add(mesh);
  };
  floor(400, 0, -0.06, 0xe3e0f1);
  floor(49, -49, -0.03, 0xd3e0f5);
  floor(40, 43, -0.02, 0xf5d9e6);

  const plastic = (extra) => new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.28, ...extra });
  const total = people.n[0] + people.n[1];
  const small = character(7);
  const crowdBatch = new Batch(scene, character(14), plastic(), total);
  const ghosts = new Batch(scene, small, plastic({ transparent: true, opacity: 0.72 }), 9000);
  const solid = new Batch(scene, small, plastic(), 4000);
  const hearts = new Batch(scene, heart(), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3 }), total);
  const crowns = new Batch(scene, crown(), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25, metalness: 0.4, side: THREE.DoubleSide }), 10);
  const RED = new THREE.Color(0xf0264f);
  const GOLD = new THREE.Color(0xffb81c);
  const blob = document.createElement("canvas");
  blob.width = blob.height = 64;
  const g = blob.getContext("2d");
  const fade = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  fade.addColorStop(0, "#2a1f55aa");
  fade.addColorStop(1, "#2a1f5500");
  g.fillStyle = fade;
  g.fillRect(0, 0, 64, 64);
  const shadows = new Batch(scene, new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(blob), transparent: true, depthWrite: false }), 14000);
  shadows.mesh.renderOrder = -1;
  const WHITE = new THREE.Color(0xffffff);
  const marker = new THREE.Mesh(new THREE.RingGeometry(0.8, 0.95, 40).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x6a4fd8 }));
  marker.position.y = 0.02;
  scene.add(marker);

  // ---------- state ----------
  const loaded = new Map();
  let run = null;
  let time = 1.02;
  let playing = true;
  let picked = null; // {side, id} or {mini}
  let hovered = null;
  let drawnDay = null;
  let counts = null;
  let top = [[], []];
  let likesDay = 0; // the day whose likes are on screen: yesterday's in the morning
  let drawn = []; // minis on screen this frame, for clicking

  async function choose(name) {
    if (!loaded.has(name)) loaded.set(name, prepare(indexReplay(await json(name), people)));
    run = loaded.get(name);
    $("#blurb").textContent = info[name].blurb;
    if (picked?.mini) picked = null;
    drawnDay = null;
  }

  // ---------- flying ----------
  const OVERVIEW = { p: new THREE.Vector3(-8, 78, 138), yaw: 0, pitch: -0.44 };
  let yaw = OVERVIEW.yaw;
  let pitch = OVERVIEW.pitch;
  camera.position.copy(OVERVIEW.p);
  let flight = null;
  const keys = new Set();
  const forward = () => new THREE.Vector3(-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch));
  function flyTo(p, toYaw, toPitch) {
    const turn = Math.atan2(Math.sin(toYaw - yaw), Math.cos(toYaw - yaw));
    flight = { from: camera.position.clone(), to: p.clone(), yaw, turn, pitch, toPitch, t: 0 };
  }
  function pose({ side, id }) {
    const up = lift(side, id);
    const [x, z] = home[side][id];
    const a = FACE[side] + (side ? 0.25 : -0.25);
    const far = 8 + up * 1.35;
    const y = 4.4 + up * 0.8;
    return { p: new THREE.Vector3(x + far * Math.sin(a), y, z + far * Math.cos(a)), yaw: a, pitch: -Math.atan((y - 1 - up * 0.5) / far) };
  }
  let follow = false;
  const steer = () => { flight = null; follow = false; };
  function visit(side, id) {
    picked = { side, id };
    const to = pose(picked);
    flyTo(to.p, to.yaw, to.pitch);
    follow = true;
    drawnDay = null;
  }
  addEventListener("keydown", (e) => {
    if (e.key === "Escape") { picked = null; drawnDay = null; }
    if (["SELECT", "INPUT"].includes(e.target.tagName) || e.metaKey || e.ctrlKey) return;
    if (e.key === " " && !["BUTTON", "SUMMARY"].includes(e.target.tagName)) { e.preventDefault(); setPlaying(!playing); }
    keys.add(e.key.toLowerCase());
  });
  addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  addEventListener("blur", () => keys.clear());
  const canvas = $("#scene");
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    steer();
    camera.position.addScaledVector(forward(), clamp(-e.deltaY, -80, 80) * 0.0016 * (4 + camera.position.y));
  }, { passive: false });
  let down = null;
  canvas.addEventListener("pointerdown", (e) => {
    document.activeElement?.blur(); // so W and S fly instead of changing a menu
    canvas.setPointerCapture(e.pointerId);
    down = { x: e.clientX, y: e.clientY, moved: 0 };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!down) { hovered = at(e.clientX, e.clientY); canvas.style.cursor = hovered ? "pointer" : "grab"; return; }
    const dx = e.clientX - down.x;
    const dy = e.clientY - down.y;
    down.moved += Math.abs(dx) + Math.abs(dy);
    if (down.moved > 5) { steer(); yaw += dx * 0.003; pitch = clamp(pitch + dy * 0.003, -1.5, 1.2); }
    down.x = e.clientX;
    down.y = e.clientY;
  });
  canvas.addEventListener("pointerup", (e) => {
    const click = down && down.moved <= 5;
    down = null;
    if (!click) return;
    const hit = at(e.clientX, e.clientY);
    if (hit && !hit.mini) visit(hit.side, hit.id);
    else { picked = hit; drawnDay = null; }
  });

  // The nearest person or mini under the pointer.
  const ray = new THREE.Raycaster();
  const ball = new THREE.Sphere();
  const spot = new THREE.Vector3();
  function at(px, py) {
    ray.setFromCamera(new THREE.Vector2((px / innerWidth) * 2 - 1, 1 - (py / innerHeight) * 2), camera);
    let best = null;
    let near = Infinity;
    const test = (x, y, z, r, thing) => {
      ball.center.set(x, y, z);
      ball.radius = r;
      if (!ray.ray.intersectSphere(ball, spot)) return;
      const d = spot.distanceTo(camera.position);
      if (d < near) [near, best] = [d, thing];
    };
    home.forEach((spots, side) => spots.forEach(([x, z], id) => test(x, 0.95 + lift(side, id), z, 0.85, { side, id })));
    for (const d of drawn) test(d.x, d.y + 0.4, d.z, 0.33, { mini: d.mini });
    return best;
  }

  // ---------- panels ----------
  function setPlaying(on) {
    if (on && time >= end) time = 0;
    playing = on;
    $("#play").textContent = on ? "Pause" : "Play";
  }
  const row = (side, id, right, note) =>
    el("li", {}, el("button", { type: "button", onclick: () => visit(side, id) }, nameTag(side, id), el("span", { textContent: right }), ...(note ? [el("span", { className: "soft", textContent: note })] : [])));

  function renderPanels(day) {
    const s = statsThrough(run, day);
    const stat = (value, label) => el("div", { className: "soft" }, el("b", { textContent: value }), label);
    $("#stats").replaceChildren(stat(s.matches.toLocaleString("en-US"), "matches"), stat(`${s.zeroMatchPct.toFixed(0)}%`, "no match yet"), stat(`${s.unreadPct.toFixed(0)}%`, "likes never read"));
    const side = $("#side");
    const close = el("button", { type: "button", textContent: "Close", onclick: () => { picked = null; drawnDay = null; } });
    if (!picked) {
      side.replaceChildren(
        el("h2", { textContent: `Most liked on day ${likesDay + 1}` }),
        el("p", { className: "soft", textContent: "They wear crowns. The taller the tower, the more likes that day. Click to fly there." }),
        ...[1, 0].flatMap((k) => [
          el("h3", { textContent: k ? "Women" : "Men" }),
          el("ol", {}, ...top[k].slice(0, 3).map(({ id, likes }) => row(k, id, `${likes} likes`))),
        ]),
      );
      return;
    }
    if (picked.mini) {
      const m = picked.mini;
      const known = day > m.day ? m.outcome : "waiting";
      side.replaceChildren(
        el("h2", { textContent: known === "matched" ? "A match" : "A like" }),
        el("p", {}, nameTag(m.side, m.from), " liked ", nameTag(1 - m.side, m.to), ` on day ${m.day + 1}.`),
        el("p", { className: "soft", textContent: { matched: "They liked them back.", waiting: "No answer yet.", declined: "It didn't lead to a new match.", unread: "It was never read." }[known] }),
        el("h3", { textContent: "Visit" }),
        el("ol", {}, row(m.side, m.from, matchWord(counts[m.side][m.from])), row(1 - m.side, m.to, matchWord(counts[1 - m.side][m.to]))),
        close,
      );
      return;
    }
    const { side: k, id } = picked;
    const h = personHistory(run, k, id, day);
    const today = h.days.at(-1);
    const sent = { matched: 0, declined: 0, unread: 0, waiting: 0 };
    h.days.flatMap((d) => d.shown).forEach((p) => { if (p.outcome !== "passed") sent[p.outcome]++; });
    const news = matchesOf(picked, day);
    const total = sent.matched + sent.declined + sent.unread + sent.waiting;
    const [young, old] = people.age_range;
    const { appeal, traits } = people.sides["ab"[k]];
    const level = (x) => (x < 1 / 3 ? "low" : x < 2 / 3 ? "medium" : "high");
    side.replaceChildren(
      el("h2", {}, nameTag(k, id)),
      el("p", { className: "soft", textContent: `More appealing than ${Math.floor(100 * appeal[id])}% of ${k ? "women" : "men"}` }),
      el("p", { textContent: `${matchWord(h.matches)}. ${h.likesReceived} likes received, ${h.likesRead} read.` }),
      el("p", { textContent: total ? `Sent ${total} likes: ${sent.matched} matched, ${sent.declined} turned down, ${sent.unread} never read, ${sent.waiting} waiting.` : "Hasn't sent any likes yet." }),
      el("p", { className: "soft", textContent: people.traits.map((t, i) => `${t} ${t === "age" ? Math.round(young + traits[id][i] * (old - young)) : level(traits[id][i])}`).join(" · ") }),
      ...(news.length ? [
        el("h3", { textContent: `Matched on day ${day + 1}` }),
        el("ol", {}, ...news.map((m) => {
          const other = m.side === k ? m.to : m.from;
          return row(1 - k, other, `${matchWord(counts[1 - k][other])} so far`);
        })),
      ] : []),
      ...(today ? [
        el("h3", { textContent: `Shown on day ${today.day + 1}, in order` }),
        el("ol", {}, ...today.shown.map((p) => row(1 - k, p.id, OUTCOME[p.outcome], p.reason))),
      ] : []),
      close,
    );
  }

  const tags = Array.from({ length: 8 }, () => $("#tags").appendChild(el("div", { className: "tag", hidden: true })));
  const v = new THREE.Vector3();
  function placeTag(tag, text, x, y, z) {
    v.set(x, y, z).project(camera);
    tag.hidden = !text || v.z > 1 || Math.abs(v.x) > 1 || Math.abs(v.y) > 1;
    if (tag.hidden) return;
    tag.textContent = text;
    tag.style.transform = `translate(${((v.x + 1) / 2) * innerWidth}px, ${((1 - v.y) / 2) * innerHeight}px) translate(-50%, -100%)`;
  }

  // ---------- one frame ----------
  function newDay(day, morning) {
    drawnDay = `${day}/${morning}`;
    counts = matchCounts(run, day);
    likesDay = clamp(morning ? day - 1 : day, 0, people.days - 1);
    top = run.received[likesDay].map((l) => [...l.keys()].sort((a, b) => l[b] - l[a]).slice(0, 5).map((id) => ({ id, likes: l[id] })));
    $("#day").textContent = day < people.days ? `Day ${day + 1} of ${people.days}` : "Last replies";
    renderPanels(day);
  }

  // With someone clicked, only their own matches are shown.
  const involves = (m) =>
    !picked || picked.mini || (m.side === picked.side ? m.from : m.to) === picked.id;

  function drawMini(m, f, now) {
    let size = MINI;
    const { h } = m;
    let { x, y, z } = m;
    let stretch = 1;
    let color = picked && !picked.mini && m.side === picked.side && m.from === picked.id ? SENT : COLOR[m.side];
    let turn = Math.atan2(-Math.cos(m.angle), -Math.sin(m.angle)); // face the person they like
    if (m.tower) turn += Math.PI; // or outward, from inside a tower
    if (time >= m.day + 1) y *= 1 - sink(f);
    if (time < m.day + 1) {
      const t = clamp((f - MORNING - 0.24 * h) / 0.33);
      if (t <= 0) return;
      if (t < 1) {
        const go = ease(t);
        x = m.fx + (m.x - m.fx) * go;
        z = m.fz + (m.z - m.fz) * go;
        turn = Math.atan2(m.x - m.fx, m.z - m.fz);
        const step = Math.abs(Math.sin(t * Math.hypot(m.x - m.fx, m.z - m.fz) * 0.55));
        y = 0.45 * step + m.y * ease(clamp((t - 0.82) / 0.18)); // run, then climb
        stretch = 0.88 + 0.22 * step;
        size *= clamp(t * 12);
      } else stretch = 1 + 0.03 * Math.sin(now * 5 + 20 * h);
    } else if (m.outcome === "matched" && involves(m)) {
      const go = ease(clamp((f - 0.1) / 0.1));
      const out = ease(clamp((MORNING - f) / 0.03));
      const partner = (px, pz, py, side, scale) => {
        const at = MINI * 1.1 * scale * out;
        if (at < 0.01) return;
        solid.add(px, py, pz, FACE[side], at, 1 + 0.02 * Math.sin(now * 3 + 20 * h), COLOR[1 - side]);
        if (py < 1) shadows.add(px, 0.01, pz, 0, at * 0.8, 1, WHITE);
        drawn.push({ mini: m, x: px, y: py, z: pz });
      };
      partner(x + (m.byTo.x - x) * go, z + (m.byTo.z - z) * go, y * (1 - go), 1 - m.side, 1);
      partner(m.byFrom.x, m.byFrom.z, 0, m.side, go);
      return;
    } else {
      const t = (f - 0.01 - 0.07 * h) / 0.12;
      if (t >= 1) return;
      if (t > 0) {
        if (m.outcome === "unread") { color = GREY; stretch = 1 - 0.55 * t; }
        size *= clamp((1 - t) * 2.5);
      }
    }
    ghosts.add(x, y, z, turn, size, stretch, color);
    if (y < 1) shadows.add(x, 0.01, z, 0, size * 0.8, 1, WHITE);
    drawn.push({ mini: m, x, y, z });
  }

  const tint = new THREE.Color();
  function draw(now) {
    const day = Math.floor(time);
    const f = time - day;
    if (`${day}/${f < MORNING}` !== drawnDay) newDay(day, f < MORNING);
    drawn = [];
    home.forEach((spots, side) => spots.forEach(([x, z], id) => {
      const c = counts[side][id];
      tint.copy(c ? COLOR[side] : PALE[side]);
      const near = hovered && !hovered.mini && hovered.side === side && hovered.id === id;
      crowdBatch.add(x, lift(side, id), z, FACE[side], near ? 1.08 : 1, 1 + 0.012 * Math.sin(now * 2 + id), tint);
      shadows.add(x, 0.01, z, 0, 0.95, 1, WHITE);
    }));
    if (f < MORNING && day > 0) for (const m of run.minis[day - 1]) drawMini(m, f, now);
    if (f >= MORNING && day < people.days) for (const m of run.minis[day]) drawMini(m, f, now);
    const matched = [new Set(), new Set()]; // who has a heart right now
    if (f < MORNING && day > 0) {
      for (const m of matchesOf(picked?.mini ? null : picked, day)) {
        matched[m.side].add(m.from);
        matched[1 - m.side].add(m.to);
      }
      const size = 0.6 * ease(clamp((f - 0.12) / 0.06)) * ease(clamp((MORNING - f) / 0.03));
      if (size) matched.forEach((ids, side) => ids.forEach((id) => {
        const [x, z] = home[side][id];
        const crowned = top[side].some((p) => p.id === id);
        hearts.add(x, (crowned ? 2.75 : 2.35) + lift(side, id) + 0.08 * Math.sin(now * 4 + id), z, Math.atan2(camera.position.x - x, camera.position.z - z), size, 1, RED);
      }));
    }
    let tag = 0;
    top.forEach((list, side) => list.forEach(({ id, likes }, rank) => {
      const [x, z] = home[side][id];
      crowns.add(x, 1.95 + lift(side, id), z, now * 0.6, 1, 1, GOLD);
      if (rank < 3) placeTag(tags[tag++], picked && !picked.mini ? "" : `${nameOf(side, id)}: ${likes}`, x, 2.4 + lift(side, id), z);
    }));
    const label = (t, p) => {
      if (!p || p.mini) return placeTag(t, "", 0, 0, 0);
      const [x, z] = home[p.side][p.id];
      placeTag(t, nameOf(p.side, p.id), x, (matched[p.side].has(p.id) ? 3.2 : 2.35) + lift(p.side, p.id), z);
    };
    label(tags[6], hovered);
    label(tags[7], picked);
    const like = picked?.mini && drawn.find((d) => d.mini === picked.mini);
    if (like) placeTag(tags[7], `${nameOf(like.mini.side, like.mini.from)}'s like`, like.x, like.y + 0.95, like.z);
    marker.visible = Boolean(picked && !picked.mini);
    if (marker.visible) [marker.position.x, marker.position.z] = home[picked.side][picked.id];
    [crowdBatch, ghosts, solid, hearts, crowns, shadows].forEach((b) => b.done());
    $("#caption").textContent =
      time >= people.days + MORNING - 0.01 ? "The end. Pale people never got a match."
      : f < MORNING ? (day ? "Morning: people answer yesterday's likes" : "Morning: nobody has any likes yet")
      : "Daytime: people send out new likes";
    $("#timeline").value = time;
    camera.rotation.set(pitch, yaw, 0, "YXZ");
    renderer.render(scene, camera);
  }

  let last = null;
  function frame(ms) {
    const dt = last === null ? 0 : Math.min((ms - last) / 1000, 0.1);
    last = ms;
    if (playing) {
      time = Math.min(end, time + (dt * Number($("#speed").value)) / SECONDS_PER_DAY);
      if (time >= end) setPlaying(false);
    }
    const on = (...names) => names.some((k) => keys.has(k));
    const move = new THREE.Vector3(on("d", "arrowright") - on("a", "arrowleft"), on("e") - on("q"), on("s", "arrowdown") - on("w", "arrowup"));
    if (move.lengthSq()) {
      steer();
      const speed = (6 + 0.7 * camera.position.y) * (on("shift") ? 3 : 1) * dt;
      camera.position.addScaledVector(forward(), -move.z * speed);
      camera.position.x += Math.cos(yaw) * move.x * speed;
      camera.position.z -= Math.sin(yaw) * move.x * speed;
      camera.position.y += move.y * speed;
    }
    if (flight) {
      flight.t = Math.min(1, flight.t + dt / 1.6);
      const t = ease(flight.t);
      camera.position.lerpVectors(flight.from, flight.to, t);
      yaw = flight.yaw + flight.turn * t;
      pitch = flight.pitch + (flight.toPitch - flight.pitch) * t;
      if (flight.t === 1) flight = null;
    } else if (follow && picked && !picked.mini) {
      const to = pose(picked);
      const near = 1 - Math.exp(-3 * dt);
      camera.position.lerp(to.p, near);
      pitch += (to.pitch - pitch) * near;
    }
    camera.position.y = clamp(camera.position.y, 0.7, 160);
    camera.position.x = clamp(camera.position.x, -190, 190);
    camera.position.z = clamp(camera.position.z, -190, 190);
    draw(ms / 1000);
    requestAnimationFrame(frame);
  }

  function resize() {
    renderer.setSize(innerWidth, innerHeight, false);
    camera.aspect = innerWidth / innerHeight;
    camera.fov = innerWidth < innerHeight ? 70 : 45;
    camera.updateProjectionMatrix();
  }
  addEventListener("resize", resize);
  resize();

  for (const r of people.rankers.filter((r) => r.available)) $("#ranker").append(el("option", { value: r.name, textContent: r.label }));
  $("#ranker").value = "popularity";
  $("#ranker").addEventListener("change", (e) => choose(e.target.value).catch(fail));
  $("#timeline").max = end;
  $("#timeline").addEventListener("input", (e) => { setPlaying(false); time = Number(e.target.value); });
  $("#play").addEventListener("click", () => setPlaying(!playing));
  $("#home").addEventListener("click", () => { picked = null; follow = false; drawnDay = null; flyTo(OVERVIEW.p, OVERVIEW.yaw, OVERVIEW.pitch); });
  await choose("popularity");
  requestAnimationFrame(frame);

  // For poking at it from the console.
  window.demo = { visit, choose, at, lift, top: () => top, info: renderer.info, set: (t) => { setPlaying(false); time = t; }, camera, look: (y, p) => { yaw = y; pitch = p; }, drawn: () => drawn };
}

function fail(error) {
  console.error(error);
  $("#error").textContent = `The demo couldn't start: ${error.message}`;
  $("#error").hidden = false;
}
main().catch(fail);
