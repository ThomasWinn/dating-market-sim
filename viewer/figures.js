// The shapes everything is drawn from, and the batches that draw thousands of them at once.
import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

export function character(detail) {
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

export function heart() {
  const s = new THREE.Shape();
  s.moveTo(0, -0.5);
  s.bezierCurveTo(-0.9, 0.1, -0.55, 0.75, 0, 0.32);
  s.bezierCurveTo(0.55, 0.75, 0.9, 0.1, 0, -0.5);
  return new THREE.ExtrudeGeometry(s, { depth: 0.12, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 2, curveSegments: 8 });
}

export function crown() {
  const s = new THREE.CylinderGeometry(0.34, 0.27, 0.3, 10, 1, true);
  const p = s.attributes.position;
  for (let i = 0; i < p.count; i++) if (p.getY(i) > 0 && i % 2) p.setY(i, -0.02);
  s.computeVertexNormals();
  return s;
}

// A list of things to draw this frame, all the same shape.
export class Batch {
  constructor(scene, geometry, material, capacity) {
    this.mesh = new THREE.InstancedMesh(geometry, material, capacity);
    this.mesh.setColorAt(0, new THREE.Color());
    this.mesh.frustumCulled = false;
    this.count = 0;
    scene.add(this.mesh);
  }
  add(x, y, z, yaw, size, stretch, color) {
    if (this.count === this.mesh.instanceMatrix.count) return; // full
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

// Someone who joined partway through has two leaves on their head.
export function sprout() {
  const leaf = (side) =>
    new THREE.SphereGeometry(1, 10, 7).applyMatrix4(
      new THREE.Matrix4().compose(
        new THREE.Vector3(0.24 * side, 0.32, 0),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, -0.95 * side)),
        new THREE.Vector3(0.11, 0.27, 0.05),
      ),
    );
  const stem = new THREE.CylinderGeometry(0.035, 0.045, 0.26, 6).translate(0, 0.1, 0);
  return mergeGeometries([leaf(-1), leaf(1), stem]);
}

// A speech bubble: this match is talking.
export function bubble() {
  const round = new THREE.SphereGeometry(1, 14, 10).scale(0.42, 0.3, 0.12);
  const tail = new THREE.ConeGeometry(0.1, 0.26, 6).rotateZ(Math.PI * 0.85).translate(-0.2, -0.3, 0);
  const dots = [-0.17, 0, 0.17].map((x) => new THREE.SphereGeometry(0.05, 6, 5).translate(x, 0, 0.12));
  const paint = (g, value) => {
    const n = g.attributes.position.count;
    return g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(3 * n).fill(value), 3));
  };
  return mergeGeometries([paint(round, 1), paint(tail, 1), ...dots.map((d) => paint(d, 0.12))]);
}
