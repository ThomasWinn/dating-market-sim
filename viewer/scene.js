// Draws one moment of a run in 3D. What to draw comes from (run, time) and stage.js. The only things
// remembered between frames are short fades: ducking out of the way, and hiding other people's likes.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

import { Batch, bubble, character, crown, heart, sprout } from "./figures.js";
import { COUPLE, QUIT } from "./replay.js";
import { FACE, MORNING, clamp, ease, farScale, inTheWay, liftAt, presence, sink } from "./stage.js";

const MINI = 0.46; // size of a like next to a person
const SIMPLE = 45; // people farther away than this are drawn with fewer details
const color = (hex) => new THREE.Color(hex);
const COLOR = [color(0x2f86f6), color(0xff4f9e)];
const PALE = [color(0xa9bede), color(0xe3b1c8)];
const SENT = color(0x7a5cf0); // likes sent by the person you clicked
const GREY = color(0x8d8a96);
const RED = color(0xf0264f);
const GOLD = color(0xffb81c);
const GREEN = color(0x35b34a);
const WHITE = color(0xffffff);

export function createScene(canvas, spots) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  let sharpness = Math.min(devicePixelRatio, 1.5);
  const scene = new THREE.Scene();
  const sky = color(0xeceaf6);
  scene.background = sky;
  scene.fog = new THREE.Fog(sky, 110, 330);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.42;
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(-20, 60, 50);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 600);

  const floor = (r, x, y, hex) => {
    const disc = new THREE.CircleGeometry(r, 96).rotateX(-Math.PI / 2).translate(x, y, 0);
    scene.add(new THREE.Mesh(disc, new THREE.MeshBasicMaterial({ color: hex })));
  };
  floor(400, 0, -0.06, 0xe3e0f1);
  floor(49, -49, -0.03, 0xd3e0f5);
  floor(40, 43, -0.02, 0xf5d9e6);

  const plastic = (extra) => new THREE.MeshStandardMaterial({ roughness: 0.28, ...extra });
  const painted = (extra) => plastic({ vertexColors: true, ...extra });
  const total = spots[0].length + spots[1].length;
  const small = character(7);
  const crowd = new Batch(scene, character(14), painted(), total);
  const farCrowd = new Batch(scene, small, painted(), total); // a simpler shape, too far away to tell
  const likes = new Batch(scene, small, painted({ transparent: true, opacity: 0.72 }), 9000);
  const partners = new Batch(scene, small, painted(), 4000);
  const hearts = new Batch(scene, heart(), plastic(), 2 * total);
  const crowns = new Batch(scene, crown(), plastic({ metalness: 0.4, side: THREE.DoubleSide }), 10);
  const sprouts = new Batch(scene, sprout(), plastic(), total);
  const bubbles = new Batch(scene, bubble(), painted(), 1500);
  const shadows = new Batch(scene, new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2), softShadow(), 14000);
  shadows.mesh.renderOrder = -1;
  const batches = [crowd, farCrowd, likes, partners, hearts, crowns, sprouts, bubbles, shadows];
  const marker = new THREE.Mesh(
    new THREE.RingGeometry(0.8, 0.95, 40).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0x6a4fd8 }),
  );
  marker.position.y = 0.02;
  scene.add(marker);

  const ducked = spots.map((s) => new Float32Array(s.length)); // 0 standing, 1 out of the way
  let calm = 0; // 1 = only the picked person's likes are shown
  let onScreen = []; // small figures in this frame, for clicking

  const faceCamera = (x, z) => Math.atan2(camera.position.x - x, camera.position.z - z);
  const personAt = (side, id) => {
    const [x, z] = spots[side][id];
    return { x, z, away: Math.hypot(x - camera.position.x, camera.position.y, z - camera.position.z) };
  };

  function draw({ run, time, picked, hovered, top }, now, dt) {
    const day = Math.floor(time);
    const f = time - day;
    const morning = f < MORNING;
    const fade = 1 - Math.exp(-8 * dt);
    const person = picked && !picked.mini ? picked : null;
    calm += ((person ? 1 : 0) - calm) * fade;
    if (calm < 0.01) calm = 0;
    onScreen = [];

    const isPicked = (side, id) => person?.side === side && person.id === id;
    const lift = (side, id) =>
      liftAt(run, side, id, time) * (isPicked(side, id) || !person ? 1 : 1 - calm);
    const theirs = (m) => !person || (m.side === person.side ? m.from : m.to) === person.id;
    const target = person && spots[person.side][person.id];

    // ---------- people ----------
    const heads = spots.map(() => new Map()); // how high each person's head is, if they're here
    spots.forEach((list, side) => list.forEach(([x, z], id) => {
      const is = presence(run.life, side, id, time);
      const block = target && !isPicked(side, id) && inTheWay(camera.position, target, [x, z]);
      ducked[side][id] += ((block ? 1 : 0) - ducked[side][id]) * fade;
      if (!is.here) return;
      const { away } = personAt(side, id);
      const near = hovered && !hovered.mini && hovered.side === side && hovered.id === id;
      let size = farScale(away) * is.size * (near ? 1.08 : 1) * (1 - 0.8 * ducked[side][id]);
      let y = lift(side, id);
      let stretch = 1 + 0.012 * Math.sin(now * 2 + id);
      const tint = scratch.copy(run.counts[side][id] ? COLOR[side] : PALE[side]);
      if (is.why === QUIT) {
        tint.lerp(GREY, clamp(is.move * 3));
        stretch *= 1 - 0.45 * is.move; // slump, then shrink away
        size *= 1 - ease(clamp(is.move * 2 - 1));
      } else if (is.why === COUPLE) {
        y += 9 * is.move * is.move;
        size *= 1 - 0.7 * is.move;
        hearts.add(x, y + 2.4 * size, z, faceCamera(x, z), 0.7 * size, 1, RED);
      }
      (away > SIMPLE ? farCrowd : crowd).add(x, y, z, FACE[side], size, stretch, tint);
      if (run.life?.joined[side][id] > 0) sprouts.add(x, y + 1.72 * size * stretch, z, FACE[side], 1.25 * size, 1, GREEN);
      if (is.why !== COUPLE) shadows.add(x, 0.01, z, 0, 0.95 * size, 1, WHITE);
      heads[side].set(id, y + 1.75 * size * stretch);
    }));

    // ---------- likes and matches ----------
    const shown = morning ? run.minis[day - 1] : run.minis[day];
    const matched = [new Set(), new Set()]; // who has a heart
    for (const m of shown ?? []) {
      const mine = theirs(m);
      if (morning && m.outcome === "matched" && mine) {
        matched[m.side].add(m.from);
        matched[1 - m.side].add(m.to);
      }
      if (mine || calm < 0.99) drawLike(m, { f, morning, now, mine, person });
    }
    const beat = ease(clamp((f - 0.12) / 0.06)) * ease(clamp((MORNING - f) / 0.03));
    if (morning && beat) matched.forEach((ids, side) => ids.forEach((id) => {
      if (!heads[side].has(id)) return;
      const { x, z, away } = personAt(side, id);
      const crowned = top[side].some((p) => p.id === id);
      const y = heads[side].get(id) + (crowned ? 1 : 0.6) + 0.08 * Math.sin(now * 4 + id);
      hearts.add(x, y, z, faceCamera(x, z), 0.6 * beat * farScale(away) * (1 - ducked[side][id]), 1, RED);
    }));
    top.forEach((list, side) => list.forEach(({ id }) => {
      if (!heads[side].has(id) || ducked[side][id] > 0.3) return;
      const { x, z, away } = personAt(side, id);
      crowns.add(x, heads[side].get(id) + 0.2, z, now * 0.6, farScale(away), 1, GOLD);
    }));

    marker.visible = Boolean(person);
    if (person) [marker.position.x, marker.position.z] = target;
    batches.forEach((b) => b.done());
    renderer.render(scene, camera);
    return { heads, matched };
  }
  const scratch = new THREE.Color();

  function drawLike(m, { f, morning, now, mine, person }) {
    let size = MINI * (mine ? 1 : 1 - calm);
    let tint = person && m.side === person.side && m.from === person.id ? SENT : COLOR[m.side];
    let { x, y, z } = m;
    let stretch = 1;
    let turn = Math.atan2(-Math.cos(m.angle), -Math.sin(m.angle)); // face the person they like
    if (m.tower) turn += Math.PI; // or outward, from inside a tower

    if (!morning) {
      const t = clamp((f - MORNING - 0.24 * m.h) / 0.33);
      if (t <= 0) return;
      if (t < 1) {
        const go = ease(t);
        const far = Math.hypot(m.x - m.fx, m.z - m.fz);
        x = m.fx + (m.x - m.fx) * go;
        z = m.fz + (m.z - m.fz) * go;
        turn = Math.atan2(m.x - m.fx, m.z - m.fz);
        const step = Math.abs(Math.sin(t * far * 0.55));
        y = 0.45 * step + m.y * ease(clamp((t - 0.82) / 0.18)); // run, then climb
        stretch = 0.88 + 0.22 * step;
        size *= clamp(t * 12);
      } else stretch = 1 + 0.03 * Math.sin(now * 5 + 20 * m.h);
    } else {
      y *= 1 - sink(f);
      const t = clamp((f - 0.01 - 0.07 * m.h) / 0.12);
      const leaving = clamp((1 - t) * 2.5);
      if (m.outcome === "matched") return drawPartners(m, { f, now, x, y, z, size, leaving, person });
      if (t >= 1) return;
      if (m.outcome === "unread") {
        if (t > 0) tint = GREY;
        stretch = 1 - 0.55 * t;
      }
      size *= leaving;
    }
    put(likes, m, x, y, z, turn, size, stretch, tint);
  }

  // A match: the sender's small figure stays beside the person they liked, and the other way round.
  // From far away they would only be clutter, so they shrink and the heart says it.
  function drawPartners(m, { f, now, x, y, z, size, leaving, person }) {
    const go = ease(clamp((f - 0.1) / 0.1));
    const out = ease(clamp((MORNING - f) / 0.03));
    const beside = (side, id, scale) => {
      if (person && !(person.side === side && person.id === id)) return 0;
      return (person ? 1 : closeUp(personAt(side, id).away)) * scale * out * (1 - ducked[side][id]);
    };
    const quiet = m.talked === false && f > 0.24;
    const stand = (side, px, py, pz, scale) => {
      const s = size * 1.1 * scale;
      if (s < 0.02) return;
      const bob = 1 + 0.02 * Math.sin(now * 3 + 20 * m.h);
      put(partners, m, px, py, pz, FACE[side], s, bob, quiet ? PALE[1 - side] : COLOR[1 - side]);
      if (m.talked) {
        const pop = ease(clamp((f - 0.22) / 0.04));
        if (pop) bubbles.add(px + 0.15, py + 1.25 * scale, pz, faceCamera(px, pz), 0.95 * pop * scale, 1, WHITE);
      }
    };
    const toSide = 1 - m.side;
    const atTo = beside(toSide, m.to, 1);
    const [px, pz] = [x + (m.byTo.x - x) * go * atTo, z + (m.byTo.z - z) * go * atTo];
    stand(toSide, px, y * (1 - go), pz, Math.max(atTo, person ? 0 : leaving));
    stand(m.side, m.byFrom.x, 0, m.byFrom.z, beside(m.side, m.from, go));
  }
  const closeUp = (away) => 1 - ease(clamp((away - 34) / 14));

  function put(batch, m, x, y, z, turn, size, stretch, tint) {
    if (size < 0.01) return;
    batch.add(x, y, z, turn, size, stretch, tint);
    if (y < 1) shadows.add(x, 0.01, z, 0, size * 0.8, 1, WHITE);
    onScreen.push({ mini: m, x, y, z, size });
  }

  // The nearest person or like under a point on the page.
  const ray = new THREE.Raycaster();
  const ball = new THREE.Sphere();
  const spot = new THREE.Vector3();
  function pick(px, py, run, time) {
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
    spots.forEach((list, side) => list.forEach(([x, z], id) => {
      if (!presence(run.life, side, id, time).here || ducked[side][id] > 0.5) return;
      const size = farScale(personAt(side, id).away);
      test(x, 0.95 * size + liftAt(run, side, id, time) * (1 - calm), z, 0.85 * size, { side, id });
    }));
    for (const m of onScreen) test(m.x, m.y + 0.87 * m.size, m.z, 0.72 * m.size, { mini: m.mini });
    return best;
  }

  // Where a point in the world lands on the page, or null if it's out of view.
  function project(x, y, z) {
    spot.set(x, y, z).project(camera);
    if (spot.z > 1 || Math.abs(spot.x) > 1 || Math.abs(spot.y) > 1) return null;
    return { x: ((spot.x + 1) / 2) * innerWidth, y: ((1 - spot.y) / 2) * innerHeight };
  }

  function resize() {
    renderer.setPixelRatio(sharpness);
    renderer.setSize(innerWidth, innerHeight, false);
    camera.aspect = innerWidth / innerHeight;
    camera.fov = innerWidth < innerHeight ? 70 : 45;
    camera.updateProjectionMatrix();
  }
  addEventListener("resize", resize);
  resize();

  // On a slow computer, draw fewer pixels instead of fewer frames.
  let slow = 0;
  function keepUp(dt) {
    slow = clamp(slow + (dt > 1 / 35 ? 1 : -1), 0, 45);
    if (slow < 45 || sharpness <= 0.6) return;
    sharpness = Math.max(0.6, sharpness * 0.8);
    slow = 0;
    resize();
  }

  const likeAt = (mini) => onScreen.find((d) => d.mini === mini);
  return { camera, draw, keepUp, likeAt, pick, project, info: renderer.info, sharpness: () => sharpness };
}

function softShadow() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const g = canvas.getContext("2d");
  const fade = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  fade.addColorStop(0, "#2a1f55aa");
  fade.addColorStop(1, "#2a1f5500");
  g.fillStyle = fade;
  g.fillRect(0, 0, 64, 64);
  const map = new THREE.CanvasTexture(canvas);
  return new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false });
}
