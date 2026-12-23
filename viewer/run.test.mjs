// Drives the runner of run.js over simple shapes, without a browser: node --test viewer/run.test.mjs
// Walking, solid.js and the ladders are checked with it.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";

globalThis.matchMedia = () => ({ matches: false });   // walk.js asks for the reduced-motion setting
const { makeWalker } = await import("./walk.js");
const { makeRunner } = await import("./run.js");
const { makeSolid } = await import("./solid.js");

const TOP = 22, SPEED = 9;   // as in run.js

// A box from its middle, size and turns (radians). y is up; the walker starts by looking along -z.
function box(x, y, z, wide, high, deep, { tilt = 0, turn = 0 } = {}) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(wide, high, deep), new THREE.MeshBasicMaterial());
  mesh.position.set(x, y, z);
  mesh.rotation.set(tilt, turn, 0, "YXZ");
  mesh.updateMatrixWorld(true);
  return mesh;
}
const floor = () => box(0, -0.5, 0, 2000, 1, 2000);
// 29 degrees steep and 30 m high, with its foot near z = 0. Sliding down it is the surest way to top speed.
const ramp = () => box(0, 15, 27.5, 20, 0.01, 62, { tilt: -0.5 });
const RAMP_TOP = [0, 28.5, 52], downhill = t => ({ ahead: 1, duck: t > 0.4 });

// Plays seconds of a script at a frame rate. keys(t): the keys held during the frame that starts at t. yaw(t): the way you look.
// Keys should change at multiples of 1/6 s, where frames of 30, 60 and 144 a second all begin. each(state): called after every frame.
function play(meshes, { start = [0, 0, 0], seconds, keys, yaw = () => 0, fps = 60, each = () => {} }) {
  const walker = makeWalker(() => meshes), runner = makeRunner(walker), { feet } = walker;
  const camera = new THREE.PerspectiveCamera();
  feet.set(...start);
  runner.begin();
  for (let frame = 0; frame < Math.round(seconds * fps); frame++) {
    const after = (frame + 1) / fps;
    camera.rotation.set(0, yaw(after), 0);
    runner.move(camera, { ahead: 0, right: 0, jump: false, duck: false, ...keys(frame / fps + 1e-6) }, yaw(after), 1 / fps);
    each({ t: after, feet, runner, camera });
  }
  return { feet, runner, camera };
}

const HALF = 1 / 3;   // seconds of strafing to one side
// Hopping while strafing: right and left in turn, turning the mouse the same way at rate radians per second
const strafe = t => ({ jump: true, right: Math.floor(t / HALF) % 2 ? -1 : 1 });
const weave = rate => t => {
  const part = t / HALF % 2;
  return -rate * HALF * (part < 1 ? part - 0.5 : 1.5 - part);
};

test("runs at one speed and stops still", () => {
  const { feet, runner, camera } = play([floor()], {
    seconds: 4,
    keys: t => ({ ahead: t < 2 ? 1 : 0 }),
    each: ({ t, runner }) => { if (t > 0.5 && t <= 2) assert.ok(Math.abs(runner.speed - SPEED) < 0.01, `${runner.speed} m/s at ${t} s`); },
  });
  assert.equal(runner.speed, 0);
  assert.ok(feet.z < -17 && feet.z > -20, `${feet.z}`);
  assert.equal(camera.position.y, 1.65);
});

test("a jump is 1.2 m high, and one asked for just before landing or just after an edge counts", () => {
  let highest = 0, hops = 0, was = true;
  play([floor()], {
    seconds: 1.2,
    keys: t => ({ jump: t < 0.1 }),
    each: ({ feet }) => { highest = Math.max(highest, feet.y); },
  });
  assert.ok(Math.abs(highest - 1.2) < 0.01, `${highest} m`);

  play([floor()], {   // in the air from 0 to 0.7 s: asked again at 0.65 s
    seconds: 1,
    keys: t => ({ jump: t < 0.1 || t > 0.63 && t < 0.66 }),
    each: ({ runner }) => { hops += was && !runner.grounded; was = runner.grounded; },
  });
  assert.equal(hops, 2);

  let late = 0;
  play([floor(), box(0, 1, 0, 4, 2, 4)], {   // off a 2 m block after 2 m
    start: [0, 2, 0],
    seconds: 1.5,
    keys: () => ({ ahead: 1, jump: late > 0 && late < 4 }),
    each: ({ runner, feet }) => { late += !runner.grounded; highest = Math.max(highest, feet.y); },
  });
  assert.ok(highest > 3, `${highest} m`);
});

test("hopping keeps the speed, and strafing in the air adds to it", () => {
  const plain = play([floor()], { seconds: 6, keys: t => ({ ahead: 1, jump: t > 0.5 }) });
  assert.ok(Math.abs(plain.runner.speed - SPEED) < 0.3, `${plain.runner.speed} m/s without strafing`);

  const speeds = [];
  play([floor()], {
    seconds: 9,
    keys: t => t < 1 ? { ahead: 1 } : strafe(t - 1),
    yaw: t => t < 1 ? 0 : weave(2.5)(t - 1) - weave(2.5)(0),
    each: ({ t, runner }) => { if (Math.abs(t - Math.round(t)) < 1e-6) speeds.push(runner.speed); },
  });
  assert.ok(speeds[4] > SPEED + 2 && speeds.at(-1) > speeds[4] + 1, `m/s after each second: ${speeds.map(s => s.toFixed(1))}`);
  assert.ok(Math.max(...speeds) <= TOP + 1e-9);
});

test("hopping with only the forward key follows the mouse, and holding it as well as a sideways key costs nothing", () => {
  const turned = play([floor()], { seconds: 3, keys: t => ({ ahead: 1, jump: t > 0.5 }), yaw: t => Math.min(Math.max(t - 1, 0) * 1.5, Math.PI / 2) });
  assert.ok(Math.abs(turned.runner.speed - SPEED) < 0.3 && turned.feet.x < -5, `${turned.runner.speed} m/s at ${turned.feet.toArray()}`);
  const yaw = t => t < 1 ? 0 : weave(2.5)(t - 1) - weave(2.5)(0);
  const [without, withIt] = [0, 1].map(ahead => play([floor()], { seconds: 6, keys: t => t < 1 ? { ahead: 1 } : { ...strafe(t - 1), ahead }, yaw }).runner.speed);
  assert.ok(Math.abs(without - withIt) < 0.2 && withIt > SPEED + 3, `${without} and ${withIt} m/s`);
});

test("slides: a boost, then slower, once per 1.5 s, and faster downhill", () => {
  let most = 0, slid = 0;
  const { runner } = play([floor()], {
    seconds: 4,
    keys: t => ({ ahead: 1, duck: t > 1 }),
    each: ({ runner }) => { most = Math.max(most, runner.speed); slid += runner.sliding / 60; },
  });
  assert.ok(most > 11 && most <= 11.51, `${most} m/s`);
  assert.ok(slid > 1.5 && slid < 2.5, `${slid} s`);
  assert.ok(runner.speed < 4.1, `then ducking at ${runner.speed} m/s`);

  let again = 0;
  play([floor()], {   // up and down again after 0.5 s: no second boost
    seconds: 2.5,
    keys: t => ({ ahead: 1, duck: t > 1 && t < 1.5 || t > 1.83 }),
    each: ({ t, runner }) => { if (t > 1.7) again = Math.max(again, runner.speed); },
  });
  assert.ok(again < SPEED + 0.5, `${again} m/s`);

  // Hop, press the key just before landing, and hop on: faster each time. Holding the key all along is not.
  const chain = hold => {
    let air = 0, best = 0;
    play([floor()], {
      seconds: 5,
      keys: t => ({ ahead: 1, duck: t > 1 && (hold || air > 0.5 || air === 0 && t > 1.2), jump: t > 1 }),
      each: ({ runner }) => { air = runner.grounded ? 0 : air + 1 / 60; best = Math.max(best, runner.speed); },
    });
    return best;
  };
  assert.ok(chain(true) < 12, `${chain(true)} m/s with the key held`);

  let fastest = 0;
  play([floor(), ramp()], {
    start: RAMP_TOP,
    seconds: 5,
    keys: downhill,
    each: ({ runner }) => { fastest = Math.max(fastest, runner.speed); },
  });
  assert.equal(fastest.toFixed(6), TOP.toFixed(6));
});

test("slides under a beam, and stands up only after it", () => {
  const beam = box(0, 1.8, -20, 10, 1.2, 6);   // 1.2 m of room under it, 6 m long
  const { feet } = play([floor(), beam], {
    seconds: 5,
    keys: t => ({ ahead: 1, duck: t > 1.6 && t < 2 }),
    each: ({ feet, camera }) => {
      if (Math.abs(feet.z + 20) < 3) assert.ok(camera.position.y < 1.2, `eyes at ${camera.position.y} m under the beam`);
    },
  });
  assert.ok(feet.z < -25, `stopped at ${feet.z}`);
  const upright = play([floor(), beam], {   // no key: you duck by yourself, and go on standing after it
    seconds: 5,
    keys: () => ({ ahead: 1 }),
    each: ({ feet, camera }) => {
      if (Math.abs(feet.z + 20) < 3) assert.ok(camera.position.y < 1.2, `eyes at ${camera.position.y} m under the beam`);
    },
  });
  assert.ok(upright.feet.z < -35 && upright.camera.position.y > 1.6, `at ${upright.feet.z}, eyes at ${upright.camera.position.y}`);
});

test("runs up and down stairs, and gets onto a 1.5 m block", () => {
  const RISE = 0.18, GOING = 0.28, STEPS = 20;
  const stairs = Array.from({ length: STEPS }, (_, i) => box(0, RISE * (i + 1) / 2, -4 - GOING * i, 3, RISE * (i + 1), GOING));
  stairs.push(box(0, RISE * STEPS / 2, -4 - GOING * STEPS - 5, 3, RISE * STEPS, 10));
  const up = play([floor(), ...stairs], { seconds: 1.6, keys: () => ({ ahead: 1 }) });
  assert.ok(Math.abs(up.feet.y - RISE * STEPS) < 1e-6, `${up.feet.y} m up`);
  assert.ok(up.runner.speed > SPEED - 0.01, `${up.runner.speed} m/s at the top`);
  let air = 0;
  const down = play([floor(), ...stairs], {
    start: [0, RISE * STEPS, -11],
    seconds: 1.6,
    keys: () => ({ ahead: -1 }),
    each: ({ runner }) => { air += !runner.grounded; },
  });
  assert.ok(down.feet.y < 1e-6 && !air, `${down.feet.y} m up, ${air} frames in the air`);

  const block = play([floor(), box(0, 0.75, -3, 2, 1.5, 4)], { seconds: 1.5, keys: t => ({ ahead: t < 0.9 ? 1 : 0, jump: t > 0.4 && t < 0.5 }) });
  assert.equal(block.feet.y, 1.5);
});

test("a wall 0.25 m thick is never crossed at top speed", () => {
  const FAR = 12;   // metres from the foot of the ramp to the wall
  for (const fps of [30, 60, 144]) {
    for (const turn of [0, 0.02, 0.3, 0.8, 1.2]) {
      for (const jump of [false, true]) {
        const wall = box(0, 5, -FAR, 400, 10, 0.25, { turn });
        const nx = Math.sin(turn), nz = Math.cos(turn);   // out of the wall, towards the ramp
        let before = 0;
        play([floor(), ramp(), wall], {
          start: RAMP_TOP,
          seconds: 9,
          fps,
          keys: t => ({ ...downhill(t), jump: jump && t > 3 }),
          each: ({ t, feet, runner }) => {
            const gap = feet.x * nx + (feet.z + FAR) * nz;
            assert.ok(gap > 0.125 + 0.2, `${gap.toFixed(2)} m from the middle of the wall at ${t.toFixed(2)} s, ${fps} frames/s, turned ${turn}`);
            if (gap < 2) before ||= runner.speed;
          },
        });
        assert.ok(before > 18, `reached the wall at only ${before} m/s`);
      }
    }
  }
});

test("a closed room with walls as thin as paper holds you, however you move", () => {
  const room = [floor(), box(0, 4, -8, 16, 8, 0.001), box(0, 4, 8, 16, 8, 0.001), box(-8, 4, 0, 0.001, 8, 16), box(8, 4, 0, 0.001, 8, 16),
    box(2, 1.4, 1, 0.3, 0.2, 7), box(-3, 0.4, -2, 2, 0.8, 1, { turn: 0.6 }), box(0, 8, 0, 16, 0.001, 16)];
  let seed = 1;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let round = 0; round < 30; round++) {
    const plan = Array.from({ length: 60 }, () => ({ ahead: Math.floor(random() * 3) - 1, right: Math.floor(random() * 3) - 1, jump: random() < 0.6, duck: random() < 0.3 }));
    const spin = random() * 6 - 3;
    play(room, {
      seconds: 10,
      keys: t => plan[Math.floor(t * 6)],
      yaw: t => spin * t,
      each: ({ t, feet }) => assert.ok(Math.abs(feet.x) < 8 && Math.abs(feet.z) < 8 && feet.y >= 0 && feet.y < 8, `out at ${feet.toArray()} after ${t} s, round ${round}`),
    });
  }
});

test("30, 60 and 144 frames a second end in the same place", () => {
  const course = [floor(), ramp(), box(0, 0.2, -30, 8, 0.4, 3), box(6, 2, -45, 1, 4, 30), box(0, 1.8, -70, 30, 1.2, 4), box(-6, 0.5, -90, 6, 1, 6, { turn: 0.4 })];
  const paths = [30, 60, 144].map(fps => {
    const path = [];
    play(course, {
      start: RAMP_TOP,
      seconds: 10,
      fps,
      keys: t => t < 3 ? downhill(t) : t < 7 ? strafe(t - 3) : { ahead: 1, duck: Math.floor(t) % 2 },
      yaw: t => t < 3 ? 0 : weave(2)(Math.min(t, 7) - 3) - weave(2)(0),
      each: ({ t, camera }) => { if (Math.abs(t * 6 - Math.round(t * 6)) < 1e-6) path.push(...camera.position.toArray()); },
    });
    return path;
  });
  assert.equal(paths[0].length, 180);
  for (const path of paths) path.forEach((value, i) => assert.ok(Math.abs(value - paths[0][i]) < 1e-6, `${value} and ${paths[0][i]} after ${(Math.floor(i / 3) + 1) / 6} s`));
});

test("running off the edge of the world puts you back at the last safe spot", () => {
  let lowest = 0;
  const { feet } = play([box(0, -0.5, 0, 40, 1, 40)], {
    seconds: 6,
    keys: t => ({ ahead: t < 3.5 ? 1 : 0 }),
    each: ({ feet }) => { lowest = Math.min(lowest, feet.y); },
  });
  assert.ok(lowest < -5, `fell to ${lowest}`);
  assert.ok(feet.y === 0 && Math.abs(feet.z) < 20, `back at ${feet.toArray()}`);

  const nothing = play([], { start: [0, 3, 0], seconds: 2, keys: () => ({ ahead: 1, jump: true }) });
  assert.equal(nothing.feet.y, 3);   // every layer is switched off: stay level
});

// Two rails and level rungs, as kit.py's ladder draws them, on the front of a block with a floor on top
const LADDER = 0.4;   // metres between rungs
function ladderTo(high) {
  const parts = [box(0, high / 2, -6, 8, high, 4), box(-0.25, high / 2 + 0.5, -3.8, 0.07, high + 1, 0.07), box(0.25, high / 2 + 0.5, -3.8, 0.07, high + 1, 0.07)];
  for (let y = LADDER / 2; y < high; y += LADDER) parts.push(box(0, y, -3.8, 0.5, 0.04, 0.04));
  return parts;
}

test("climbs a ladder, steps off at the top, and goes back down it", () => {
  const HIGH = 12, all = [floor(), ...ladderTo(HIGH)];
  let climbing = 0;
  const up = play(all, { seconds: 3.6, keys: t => ({ ahead: t < 3 ? 1 : 0 }), each: ({ runner }) => { climbing += runner.climbing / 60; } });
  assert.ok(up.feet.y === HIGH && up.feet.z < -4, `at ${up.feet.toArray()}`);
  assert.ok(climbing > 2 && climbing < 3, `${climbing} s for 12 m`);

  let fastest = 0, was = HIGH;
  const down = play(all, {   // backwards over the edge, with the ladder in front of you
    start: [0, HIGH, -4.6],
    seconds: 6,
    keys: () => ({ ahead: -1 }),
    yaw: () => 0,
    each: ({ feet }) => { fastest = Math.max(fastest, (was - feet.y) * 60); was = feet.y; },   // m/s: falling would end at 21
  });
  assert.ok(down.feet.y === 0 && fastest < 12, `at ${down.feet.toArray()}, ${fastest} m/s`);

  const off = play(all, { seconds: 2.5, keys: t => ({ ahead: t < 1.6 ? 1 : 0, jump: t > 1.6 && t < 1.7 }) });
  assert.ok(!off.runner.climbing && off.feet.z > -2.5, `jumped off to ${off.feet.toArray()}`);
  const wall = play([floor(), box(0, 6, -6, 8, 12, 4)], { seconds: 2, keys: () => ({ ahead: 1 }) });
  assert.ok(!wall.runner.climbing && wall.feet.y === 0, "a bare wall is no ladder");
});

test("runs over a pipe at knee height, and jumps over railings without losing speed", () => {
  const rail = high => [box(0, high - 0.035, -12, 20, 0.07, 0.07), box(0, high / 2, -12, 20, 0.07, 0.07)];
  const after = (things, keys, seconds = 2) => play([floor(), ...things], { seconds, keys });
  const free = after([], () => ({ ahead: 1 })), pipe = after([box(0, 0.3, -12, 20, 0.6, 0.6)], () => ({ ahead: 1 }));
  assert.ok(pipe.feet.z - free.feet.z < 0.5, `the pipe cost ${pipe.feet.z - free.feet.z} m`);
  assert.ok(after(rail(1.1), () => ({ ahead: 1 })).feet.z > -12, "a railing holds you when you do not jump");
  for (const start of [0.8, 1, 1.17, 1.33]) {   // from 5 m before it to touching it
    const { feet } = after(rail(1.1), t => ({ ahead: 1, jump: t > start && t < start + 0.17 }), 2.5);
    assert.ok(feet.z < -18.5 && feet.y === 0, `jumping at ${start} s got you to ${feet.toArray()}`);
  }
  const wall = after([box(0, 0.65, -14, 20, 1.3, 4)], t => ({ ahead: t < 1.6 ? 1 : 0, jump: t > 1.3 && t < 1.5 }), 2.2);
  assert.ok(Math.abs(wall.feet.y - 1.3) < 1e-6, `${wall.feet.y} m up`);
  assert.equal(after([box(0, 2, -14, 20, 4, 4)], t => ({ ahead: 1, jump: t > 1 }), 3).feet.y < 1.3, true);
});

test("squeezes through a gap of 0.4 m, and turns straight again after it", () => {
  const wall = [box(-5.2, 1.5, -6, 10, 3, 0.4), box(5.2, 1.5, -6, 10, 3, 0.4)];
  const through = play([floor(), ...wall], { seconds: 4, keys: () => ({ ahead: 1 }) });
  assert.ok(through.feet.z < -12, `stopped at ${through.feet.z}`);
  assert.ok(Math.abs(through.runner.speed - SPEED) < 0.01, `${through.runner.speed} m/s after it`);
  const narrow = [box(-5.12, 1.5, -6, 10, 3, 0.4), box(5.12, 1.5, -6, 10, 3, 0.4)];
  assert.ok(play([floor(), ...narrow], { seconds: 4, keys: () => ({ ahead: 1 }) }).feet.z > -6, "0.24 m is too narrow");
});

test("puts you back when you are in a hole with no way out, and only then", () => {
  const hole = [box(0, 2, 1.2, 3, 4, 0.2), box(0, 2, -1.2, 3, 4, 0.2), box(1.2, 2, 0, 0.2, 4, 3), box(-1.2, 2, 0, 0.2, 4, 3)];
  const keys = t => ({ ahead: 1, jump: Math.floor(t) % 2 === 1 }), yaw = t => Math.floor(t / 0.5) * 2.4;
  const out = play([floor(), ...hole], { seconds: 6, keys, yaw });
  assert.ok(Math.hypot(out.feet.x, out.feet.z) > 1.4, `still at ${out.feet.toArray()}`);
  const step = play([floor(), ...hole.map(m => box(...m.position.toArray().map(v => v * 1.4), m.geometry.parameters.width * 1.4, 5.6, m.geometry.parameters.depth * 1.4)), box(-1, 0.65, 0, 0.8, 1.3, 2.6)], {
    seconds: 25, keys: t => ({ ahead: 1, jump: t % 0.5 < 0.25 }), yaw: t => Math.floor(t / 0.5) * 2.4,
  });
  assert.ok(Math.hypot(step.feet.x, step.feet.z) > 1.9, `still at ${step.feet.toArray()}, going up and down a step in the hole`);
  const wall = play([floor(), box(0, 2, -3, 30, 4, 0.2)], { seconds: 12, keys: () => ({ ahead: 1 }) });
  assert.ok(Math.abs(wall.feet.z + 2.65) < 0.02 && Math.abs(wall.feet.x) < 0.01, `leaning on a wall ended at ${wall.feet.toArray()}`);
});

test("feels a thin bar anywhere under the foot, but no wall beside it", () => {
  const solid = makeSolid(() => [box(0.1, 1, 0, 0.04, 0.04, 4), box(1, 2, 0, 0.1, 4, 4), box(-1, 2, 0, 0.1, 4, 4, { tilt: 0.02 })]);
  solid.refresh(true);
  for (const x of [0, 0.03, 0.07, 0.13, 0.2]) assert.ok(Math.abs(solid.ground(x, 0, 3) - 1.02) < 1e-9, `at ${x}: ${solid.ground(x, 0, 3)}`);
  assert.equal(solid.ground(0.4, 0, 3), -Infinity);
  assert.ok(solid.ground(0.9, 0, 3) < 0.1 && solid.ground(-0.9, 0, 3) < 2.5, "a wall is no ground");
  assert.equal(solid.ground(0, 0, 3, 1), -Infinity);   // deeper than asked for
});

test("copies of a part share one set of boxes, and small soft parts stop nobody", () => {
  const one = box(0, 1, -3, 1, 2, 1), copy = new THREE.Mesh(one.geometry, one.material), dial = box(0, 1, 3, 0.3, 2, 0.3), pane = box(3, 1, 0, 0.1, 2, 3);
  copy.position.set(-3, 1, 0);
  copy.rotation.y = 0.7;
  copy.updateMatrixWorld(true);
  dial.material.name = "dial";
  pane.material.name = "glass";
  const solid = makeSolid(() => [one, copy, dial, pane]);
  solid.refresh(true);
  assert.deepEqual([[0.45, -3], [-2.55, 0], [0.1, 3], [3.1, 0]].map(([x, z]) => solid.blocked(x, 0, z)), [true, true, false, true]);
});
