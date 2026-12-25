// Draws the two markets. One renderer and one camera; each panel is its own scene drawn into half
// of the canvas, so the two views can't drift apart. Arcs and falling likes are animated in
// shaders from a single `progress` number, so any moment can be drawn directly.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

import { crowdLayout, matchCounts, sampleLikes } from "../replay.js";

const COLORS = [new THREE.Color(0x4da3ff), new THREE.Color(0xff6fb1)]; // men, women
const BACKGROUND = 0x0d0f16;
const MAX_LIKES = 250; // arcs drawn per panel per day
const REVIEW_END = 0.4; // share of the day spent on yesterday's likes; the rest is browsing
const HEAD = 1.05; // height arcs start and end at
const DIM = 0.1; // brightness of everyone else while someone is selected
const CLICK_RADIUS = 16; // pixels
const NEAREST_FIT = 45; // starting camera distance on a wide panel

const ARC_VERTEX = `
  attribute vec3 from, to, tint;
  attribute float delay;
  uniform float progress, width, life;
  uniform vec2 resolution;
  varying float vT, vLocal;
  varying vec3 vTint;
  vec3 at(float t) {
    return mix(from, to, t) + vec3(0., (1. + .13 * distance(from, to)) * 4. * t * (1. - t), 0.);
  }
  void main() {
    vT = position.x;
    vTint = tint;
    vLocal = (progress - delay) / life;
    vec4 here = projectionMatrix * modelViewMatrix * vec4(at(vT), 1.);
    vec4 next = projectionMatrix * modelViewMatrix * vec4(at(vT + .01), 1.);
    vec2 along = (next.xy / next.w - here.xy / here.w) * resolution;
    vec2 across = normalize(vec2(-along.y, along.x) + 1e-6);
    here.xy += across * position.y * width / resolution * 2. * here.w;
    gl_Position = here;
  }`;

// travel = 1: a comet from sender to receiver. travel = 0: the whole arc flashes.
// steady = 1: the whole arc stays on (used while someone is selected).
const ARC_FRAGMENT = `
  uniform float travel, steady, opacity;
  varying float vT, vLocal;
  varying vec3 vTint;
  void main() {
    float tip = vLocal * 1.6;
    float comet = step(vT, tip) * smoothstep(tip - .9, tip, vT) * (1. - smoothstep(.7, 1., vLocal));
    float flash = sin(3.14159 * clamp(vLocal, 0., 1.));
    float alpha = mix(mix(flash, comet, travel), .8, steady) * opacity;
    if (alpha < .01 || (steady < .5 && (vLocal <= 0. || vLocal >= 1.))) discard;
    gl_FragColor = vec4(vTint, alpha);
    #include <colorspace_fragment>
  }`;

const FALL_VERTEX = `
  attribute float delay;
  uniform float progress, life, size;
  varying float vLocal;
  void main() {
    vLocal = (progress - delay) / life;
    vec4 p = modelViewMatrix * vec4(position + vec3(0., 3.5 - 5. * vLocal * vLocal, 0.), 1.);
    gl_PointSize = size / -p.z;
    gl_Position = projectionMatrix * p;
  }`;

const FALL_FRAGMENT = `
  varying float vLocal;
  void main() {
    if (vLocal <= 0. || vLocal >= 1. || length(gl_PointCoord - .5) > .5) discard;
    gl_FragColor = vec4(vec3(.72), .85 * (1. - vLocal * vLocal));
  }`;

// A fixed pseudo-random delay per slot, so events don't all start at once.
const delays = (n, spread) => Float32Array.from({ length: n }, (_, i) => spread * ((i * 0.618034) % 1));

// `capacity` reusable arcs. progress runs 0..1; each arc lives for `life` of that.
function createArcs(capacity, { width, travel, opacity, life }) {
  const strip = new THREE.PlaneGeometry(1, 1, 24, 1).translate(0.5, 0, 0);
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.index = strip.index;
  geometry.setAttribute("position", strip.attributes.position);
  const attribute = (name, size, array = new Float32Array(capacity * size)) => {
    const a = new THREE.InstancedBufferAttribute(array, size);
    geometry.setAttribute(name, a);
    return a;
  };
  const from = attribute("from", 3);
  const to = attribute("to", 3);
  const tint = attribute("tint", 3);
  attribute("delay", 1, delays(capacity, 1 - life));

  const uniforms = {
    progress: { value: 0 },
    resolution: { value: new THREE.Vector2(1, 1) },
    steady: { value: 0 },
    width: { value: width },
    travel: { value: travel },
    opacity: { value: opacity },
    life: { value: life },
  };
  const mesh = new THREE.Mesh(
    geometry,
    new THREE.ShaderMaterial({
      vertexShader: ARC_VERTEX,
      fragmentShader: ARC_FRAGMENT,
      uniforms,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
  );
  mesh.frustumCulled = false;

  return {
    mesh,
    uniforms,
    fill(events, positions, color) {
      events.forEach(({ side, from: a, to: b }, i) => {
        from.array.set(positions[side].subarray(3 * a, 3 * a + 3), 3 * i);
        to.array.set(positions[1 - side].subarray(3 * b, 3 * b + 3), 3 * i);
        from.array[3 * i + 1] = to.array[3 * i + 1] = HEAD;
        (color ?? COLORS[side]).toArray(tint.array, 3 * i);
      });
      from.needsUpdate = to.needsUpdate = tint.needsUpdate = true;
      geometry.instanceCount = events.length;
    },
  };
}

// Likes nobody read: grey dots falling over the person who never opened them.
function createFalling(capacity) {
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(new Float32Array(3 * capacity), 3);
  geometry.setAttribute("position", position);
  geometry.setAttribute("delay", new THREE.BufferAttribute(delays(capacity, 0.5), 1));
  const uniforms = { progress: { value: 0 }, life: { value: 0.5 }, size: { value: 1 } };
  const points = new THREE.Points(
    geometry,
    new THREE.ShaderMaterial({
      vertexShader: FALL_VERTEX,
      fragmentShader: FALL_FRAGMENT,
      uniforms,
      transparent: true,
      depthWrite: false,
    }),
  );
  points.frustumCulled = false;
  return {
    mesh: points,
    uniforms,
    fill(events, positions) {
      events.forEach(({ side, to }, i) => {
        // Spread them out a little, or a popular person's unread likes look like one dot.
        const angle = i * 2.4;
        const r = 0.35 * Math.sqrt((i * 0.7548) % 1);
        position.array[3 * i] = positions[1 - side][3 * to] + r * Math.cos(angle);
        position.array[3 * i + 1] = 0;
        position.array[3 * i + 2] = positions[1 - side][3 * to + 2] + r * Math.sin(angle);
      });
      position.needsUpdate = true;
      geometry.setDrawRange(0, events.length);
    },
  };
}

function createCrowd(xyz) {
  const n = xyz.length / 3;
  const material = new THREE.MeshLambertMaterial();
  const parts = [
    [new THREE.CapsuleGeometry(0.17, 0.42, 4, 10), 0.4],
    [new THREE.SphereGeometry(0.16, 12, 10), 0.95],
  ];
  const place = new THREE.Matrix4();
  return parts.map(([geometry, y]) => {
    const mesh = new THREE.InstancedMesh(geometry, material, n);
    for (let i = 0; i < n; i++) {
      mesh.setMatrixAt(i, place.makeTranslation(xyz[3 * i], y, xyz[3 * i + 2]));
      mesh.setColorAt(i, COLORS[0]);
    }
    return mesh;
  });
}

function createPanel(positions, n) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(BACKGROUND);
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(10, 30, 20);
  scene.add(sun, new THREE.AmbientLight(0xffffff, 1.6));

  const crowds = positions.map(createCrowd);
  crowds.flat().forEach((mesh) => scene.add(mesh));

  // Capacity: a selected person receives at most one like a day from each person on the other side,
  // and sends far fewer. The whole market sends at most 10 (a full list) each, and each like ends
  // as at most one match or fall.
  const likes = createArcs(Math.max(MAX_LIKES, n[0] + n[1]), { width: 1.6, travel: 1, opacity: 0.75, life: 0.45 });
  const matches = createArcs(10 * (n[0] + n[1]), { width: 1.8, travel: 0, opacity: 0.6, life: 0.18 });
  const falling = createFalling(10 * (n[0] + n[1]));
  scene.add(likes.mesh, matches.mesh, falling.mesh);
  return { scene, crowds, likes, matches, falling, replay: null, drawn: null };
}

export function createScene(canvas, people) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setScissorTest(true);
  const camera = new THREE.PerspectiveCamera(40, 1, 1, 400);
  const controls = new OrbitControls(camera, canvas);
  controls.maxPolarAngle = 0.49 * Math.PI; // stay above the ground
  camera.position.set(0, 0.84, 0.54).multiplyScalar(NEAREST_FIT);
  controls.minDistance = 8;
  controls.maxDistance = 160;

  const positions = ["a", "b"].map((s, side) => 
    crowdLayout(people.sides[s].appeal, side, Math.max(...people.n)),
  );
  const panels = [createPanel(positions, people.n), createPanel(positions, people.n)];
  const white = new THREE.Color(0xffffff);
  let selected = null;
  let fullBrightness = 1; // matches needed to glow at 100%
  let half = 1; // panel width and height in CSS pixels
  let height = 1;
  let fitted = NEAREST_FIT; // camera distance that fits the panel; resize() keeps it up to date

  function redrawAll() {
    panels.forEach((p) => (p.drawn = null));
  }

  function paintCrowds(panel, day) {
    const counts = matchCounts(panel.replay, day);
    const color = new THREE.Color();
    panel.crowds.forEach((parts, side) => {
      for (let i = 0; i < people.n[side]; i++) {
        // A clear step between nobody and somebody: "who got left out" is the point.
        const share = Math.min(1, counts[side][i] / fullBrightness);
        let brightness = share ? 0.3 + 0.7 * share : 0.06;
        if (selected) brightness = selected.side === side && selected.id === i ? 1 : DIM;
        color.copy(COLORS[side]).multiplyScalar(brightness);
        parts.forEach((mesh) => mesh.setColorAt(i, color));
      }
      parts.forEach((mesh) => (mesh.instanceColor.needsUpdate = true));
    });
  }

  function showDay(panel, day) {
    const { replay } = panel;
    const involved = ({ side, from, to }) =>
      selected.side === side ? selected.id === from : selected.id === to;
    const pick = (events) => (selected ? events.filter(involved) : events);
    const likes = pick(replay.likesByDay[day]);
    panel.likes.fill(selected ? likes : sampleLikes(likes, MAX_LIKES), positions);
    panel.matches.fill(pick(replay.matchesByDay[day]), positions, white);
    panel.falling.fill(pick(replay.expiredByDay[day]), positions);
    panel.likes.uniforms.steady.value = panel.matches.uniforms.steady.value = selected ? 1 : 0;
    paintCrowds(panel, day);
    panel.drawn = day;
  }

  // The person nearest the pointer, within CLICK_RADIUS pixels.
  function personAt(x, y) {
    const inPanel = x % half;
    const p = new THREE.Vector3();
    let best = null;
    let bestDistance = CLICK_RADIUS;
    positions.forEach((xyz, side) => {
      for (let id = 0; id < people.n[side]; id++) {
        p.set(xyz[3 * id], 0.6, xyz[3 * id + 2]).project(camera);
        const d = Math.hypot(((p.x + 1) / 2) * half - inPanel, ((1 - p.y) / 2) * height - y);
        if (p.z < 1 && d < bestDistance) [best, bestDistance] = [{ side, id }, d];
      }
    });
    return best;
  }

  return {
    setReplay(index, replay) {
      panels[index].replay = replay;
      const finals = panels
        .filter((p) => p.replay)
        .flatMap((p) => matchCounts(p.replay, people.days).flatMap((c) => [...c]))
        .sort((a, b) => a - b);
      fullBrightness = Math.max(1, finals[Math.floor(0.9 * finals.length)]);
      redrawAll();
    },

    draw(day, progress) {
      controls.update();
      panels.forEach((panel, i) => {
        if (!panel.replay) return;
        if (panel.drawn !== day) showDay(panel, day);
        const review = progress / REVIEW_END;
        panel.matches.uniforms.progress.value = review;
        panel.falling.uniforms.progress.value = review;
        panel.likes.uniforms.progress.value = (progress - REVIEW_END) / (1 - REVIEW_END);
        renderer.setViewport(i * half, 0, half, height);
        renderer.setScissor(i * half, 0, half, height);
        renderer.render(panel.scene, camera);
      });
    },

    select(side, id) {
      selected = { side, id };
      redrawAll();
    },

    clearSelection() {
      selected = null;
      redrawAll();
    },

    onPick(callback) {
      let down = null;
      canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
      canvas.addEventListener("pointerup", (e) => {
        if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; // a drag
        const box = canvas.getBoundingClientRect();
        callback(personAt(e.clientX - box.left, e.clientY - box.top));
      });
    },

    resize() {
      half = canvas.clientWidth / 2;
      height = canvas.clientHeight;
      if (!half || !height) return;
      const ratio = Math.min(window.devicePixelRatio, 2);
      renderer.setPixelRatio(ratio);
      renderer.setSize(2 * half, height, false);
      camera.aspect = half / height;
      camera.updateProjectionMatrix();
      // Far enough back to fit both crowds across the panel. When the panel changes shape (the
      // side card opens), scale the distance instead, which keeps the user's angle and zoom.
      const fit = Math.max(NEAREST_FIT, 30 / (Math.tan((camera.fov * Math.PI) / 360) * camera.aspect));
      camera.position.sub(controls.target).multiplyScalar(fit / fitted).add(controls.target);
      fitted = fit;
      for (const { likes, matches, falling } of panels) {
        likes.uniforms.resolution.value.set(half, height);
        matches.uniforms.resolution.value.set(half, height);
        falling.uniforms.size.value = 0.3 * height * ratio;
      }
    },
  };
}
