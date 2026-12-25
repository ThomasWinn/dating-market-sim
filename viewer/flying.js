// Moving the camera: W A S D, arrows, dragging, scrolling, and flights to a person.
import * as THREE from "three";

import { FACE, clamp, ease } from "./stage.js";

const VIEWS = {
  overview: { p: new THREE.Vector3(-6, 62, 112), yaw: 0, pitch: -0.49 },
  men: { p: new THREE.Vector3(-22, 15, 40), yaw: 0.6, pitch: -0.32 },
};

export function createFlying(camera, canvas, { onClick, onHover, onSteer }) {
  let { yaw, pitch } = VIEWS.overview;
  camera.position.copy(VIEWS.overview.p);
  let flight = null;
  let follow = null; // a function that says where to be, while keeping up with someone
  const keys = new Set();
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  const steer = () => {
    flight = follow = null;
    onSteer();
  };
  const forward = () =>
    new THREE.Vector3(-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch));
  function flyTo(to) {
    const turn = Math.atan2(Math.sin(to.yaw - yaw), Math.cos(to.yaw - yaw));
    flight = { from: camera.position.clone(), to: to.p.clone(), yaw, turn, pitch, toPitch: to.pitch, t: 0 };
  }

  // In front of someone, far enough back to see the tower they're standing on.
  function facing(side, [x, z], up) {
    const a = FACE[side] + (side ? 0.25 : -0.25);
    const far = 8 + up * 1.35;
    const y = 4.4 + up * 0.8;
    const p = new THREE.Vector3(x + far * Math.sin(a), y, z + far * Math.cos(a));
    return { p, yaw: a, pitch: -Math.atan((y - 1 - up * 0.5) / far) };
  }

  addEventListener("keydown", (e) => {
    if (["SELECT", "INPUT"].includes(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
    keys.add(e.key.toLowerCase());
  });
  addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  addEventListener("blur", () => keys.clear());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    steer();
    const step = clamp(-e.deltaY, -80, 80) * 0.0016 * (4 + camera.position.y);
    camera.position.addScaledVector(forward(), step);
  }, { passive: false });
  let down = null;
  canvas.addEventListener("pointerdown", (e) => {
    document.activeElement?.blur(); // so W and S fly instead of changing a menu
    canvas.setPointerCapture(e.pointerId);
    down = { x: e.clientX, y: e.clientY, moved: 0 };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!down) return onHover(e.clientX, e.clientY);
    const [dx, dy] = [e.clientX - down.x, e.clientY - down.y];
    down.moved += Math.abs(dx) + Math.abs(dy);
    if (down.moved > 5) {
      steer();
      yaw += dx * 0.003;
      pitch = clamp(pitch + dy * 0.003, -1.5, 1.2);
    }
    [down.x, down.y] = [e.clientX, e.clientY];
  });
  canvas.addEventListener("pointerup", (e) => {
    const click = down && down.moved <= 5;
    down = null;
    if (click) onClick(e.clientX, e.clientY);
  });
  canvas.addEventListener("pointercancel", () => { down = null; });

  function move(dt) {
    const on = (...names) => names.some((k) => keys.has(k));
    const [right, up, ahead] = [
      on("d", "arrowright") - on("a", "arrowleft"),
      on("e") - on("q"),
      on("w", "arrowup") - on("s", "arrowdown"),
    ];
    const at = camera.position;
    if (right || up || ahead) {
      steer();
      const speed = (6 + 0.7 * at.y) * (on("shift") ? 3 : 1) * dt;
      at.addScaledVector(forward(), ahead * speed);
      at.x += Math.cos(yaw) * right * speed;
      at.z -= Math.sin(yaw) * right * speed;
      at.y += up * speed;
    }
    if (flight) {
      flight.t = still.matches ? 1 : Math.min(1, flight.t + dt / 1.6);
      const t = ease(flight.t);
      at.lerpVectors(flight.from, flight.to, t);
      yaw = flight.yaw + flight.turn * t;
      pitch = flight.pitch + (flight.toPitch - flight.pitch) * t;
      if (flight.t === 1) flight = null;
    } else if (follow) {
      const to = follow();
      const near = 1 - Math.exp(-3 * dt);
      at.lerp(to.p, near);
      pitch += (to.pitch - pitch) * near;
    }
    at.set(clamp(at.x, -190, 190), clamp(at.y, 0.7, 160), clamp(at.z, -190, 190));
    camera.rotation.set(pitch, yaw, 0, "YXZ");
  }

  return {
    move,
    look: (view) => {
      follow = null;
      flyTo(VIEWS[view]);
    },
    // `where` gives their side, spot and height, and is asked again as they rise and sink.
    visit: (where) => {
      follow = () => facing(...where());
      flyTo(follow());
    },
    leave: () => { follow = null; },
  };
}
