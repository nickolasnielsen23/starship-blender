// A person on foot: stands on the models, climbs stairs, falls off edges and is stopped by walls. fly.js handles the mouse and keys.
// run.js moves faster and by other rules, but with the same body and the same solid.js to stand on.
import * as THREE from "three";
import { EYES, HEIGHT, STEP, STRIDE, makeSolid } from "./solid.js";

const WALK = 2.4, RUN = 9;   // m/s: brisk, because the site is kilometres long
const GRAVITY = 9.81, FASTEST_FALL = 50;
const JUMP = 1.2;             // metres: twice what most people manage, to get over kerbs, pipes and low walls
const EARLY = 0.15;           // seconds: a jump asked for just before landing still counts
// How the head moves, walking and running: metres up and down, metres to each side, and radians of roll and nod
const GAIT = { walk: [0.020, 0.015, 0.0028, 0.0021], run: [0.032, 0.025, 0.0070, 0.0049] };
export const CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;   // some people get sick from this: then keep the head still

// meshes(): every mesh that can be stood on or walked into, visible ones only
export function makeWalker(meshes) {
  const solid = makeSolid(meshes), { ground, contact, blocked } = solid;
  const feet = new THREE.Vector3();
  let landed = false, fall = 0, wanted = 0, eyes = 0;   // fall: m/s, negative on the way up. wanted: seconds a jump is still asked for. eyes: the camera's height, which follows the feet smoothly up a stair

  // The gait follows the distance really covered, so walking into a wall does not bob
  let phase = 0, effort = 0, pace = 0, covered = 0;   // phase: 2 pi for a left and a right step. effort: 0 standing, 1 moving. pace: m/s
  let dip = 0, dipSpeed = 0;   // the knees giving way after a fall: m, m/s
  function stand() {
    phase = effort = pace = covered = dip = dipSpeed = 0;
  }

  // Stand at the free spot nearest to x, z. From above, that is open ground with some room around it, or else the next best thing.
  function standNear(x, z, top) {
    const TURN = 2.4, ROOM = 3;   // TURN, in radians: the golden angle spreads the tries evenly
    let tight = null, roof = null;
    for (let i = 0; i < 400; i++) {
      const r = 3 * Math.sqrt(i), px = x + r * Math.cos(i * TURN), pz = z + r * Math.sin(i * TURN);
      const y = ground(px, pz, top);
      if (y === -Infinity || blocked(px, y, pz)) continue;
      const spot = new THREE.Vector3(px, y, pz);
      if (top < Infinity) return spot;
      if (ground(px, pz, y - 3) > -Infinity) roof ??= spot;
      else if (contact(px, y, pz, HEIGHT, ROOM).depth) tight ??= spot;
      else return spot;
    }
    return tight ?? roof;
  }

  return {
    feet, solid,   // for run.js
    // Step out of the air. camera: where it is now. target: the point it looks at, or null for the sky.
    // Close to the ground you drop straight down. From higher up you land a short way in front of the target.
    // Returns false when there is no ground yet.
    land(camera, target) {
      const NEAR = 10, AWAY = 40;
      solid.refresh(true);
      const below = ground(camera.x, camera.z, camera.y);
      let spot = null;
      if (camera.y - below < NEAR) spot = standNear(camera.x, camera.z, camera.y);
      else {
        const from = camera.clone();
        if (target) {
          const back = new THREE.Vector3(camera.x - target.x, 0, camera.z - target.z);
          from.copy(target).add(back.clampLength(0, AWAY));
        }
        spot = standNear(from.x, from.z, Infinity);
      }
      landed = !!spot;
      if (!spot) return false;
      feet.copy(spot);
      fall = wanted = 0;
      stand();
      eyes = feet.y + EYES;
      camera.set(feet.x, eyes, feet.z);
      return true;
    },
    get landed() { return landed; },
    speed: running => running ? RUN : WALK,
    jump() { wanted = EARLY; },
    // Moves the camera for one frame. velocity: metres per second, level.
    move(camera, velocity, dt) {
      solid.refresh();
      const { x, z } = feet;
      const steps = Math.max(1, Math.ceil(Math.hypot(velocity.x, velocity.z) * dt / STRIDE));
      for (let i = 0; i < steps; i++) {
        if (velocity.x || velocity.z) solid.stride(feet, velocity.x * dt / steps, velocity.z * dt / steps);
        const floor = ground(feet.x, feet.z, feet.y + STEP);
        if (floor === -Infinity) { fall = 0; continue; }   // the ground is switched off: stay level
        if (wanted > 0 && !fall && feet.y - floor <= STEP) {
          fall = -Math.sqrt(2 * GRAVITY * JUMP);
          wanted = 0;
        }
        if (feet.y - floor <= STEP && !fall) feet.y = floor;   // a step down, not a fall
        else {
          fall = Math.min(fall + GRAVITY * dt / steps, FASTEST_FALL);
          const up = -fall * dt / steps;
          if (up > 0 && blocked(feet.x, feet.y + up, feet.z) && !blocked(feet.x, feet.y, feet.z)) fall = 0.01;   // hit the head: come down
          else feet.y += up;
          if (feet.y <= floor) {
            feet.y = floor;
            dipSpeed -= Math.min(0.65 * fall, 9);
            fall = 0;
          }
        }
      }
      wanted -= dt;
      const gap = feet.y + EYES - eyes;
      eyes = fall || Math.abs(gap) < 0.001 || Math.abs(gap) > 1 ? feet.y + EYES : eyes + gap * (1 - Math.exp(-14 * dt));
      camera.set(feet.x, eyes, feet.z);
      covered = Math.hypot(feet.x - x, feet.z - z);
    },
    // Adds the bob of the head to a camera that move() has just placed and that looks straight ahead, without roll
    bob(camera, dt) {
      if (CALM || !dt) return;
      const speed = covered / dt, ease = 1 - Math.exp(-9 * dt);
      effort += ((speed > 0.3 && !fall ? 1 : 0) - effort) * ease;
      if (speed > 0.3) pace += (speed - pace) * ease;   // when you stop, the last steps fade out instead of changing shape
      if (effort < 0.001) effort = phase = 0;           // exactly still, so the page can sleep
      const step = 0.55 + 0.2 * pace;                   // metres: longer steps when faster, 2.3 a second walking and 3.8 running
      if (!fall) phase = (phase + Math.PI * covered / step) % (2 * Math.PI);

      const SPRING = 12, slow = Math.exp(-SPRING * dt), push = dipSpeed + SPRING * dip;   // back up without bouncing, at any frame rate
      dip = (dip + push * dt) * slow;
      dipSpeed = (dipSpeed - SPRING * push * dt) * slow;
      if (Math.abs(dip) < 1e-4 && Math.abs(dipSpeed) < 1e-3) dip = dipSpeed = 0;

      const running = THREE.MathUtils.smoothstep(pace, WALK, RUN);
      const [rise, side, roll, nod] = GAIT.walk.map((w, i) => effort * THREE.MathUtils.lerp(w, GAIT.run[i], running));
      const sway = Math.sin(phase), bounce = -Math.cos(2 * phase);   // lowest as each foot lands, highest between
      camera.translateX(side * sway);
      camera.position.y += rise * bounce + dip;
      camera.rotateX(nod * bounce);
      camera.rotateZ(-roll * sway);
    },
  };
}
