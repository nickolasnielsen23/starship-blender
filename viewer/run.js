// Game-style movement on foot: run, slide, hop, vault, climb. The rules on the ground and in the air are Quake's, which browser
// shooters still follow. The body and what it bumps into are walk.js's and solid.js's; run.test.mjs checks them all.
import * as THREE from "three";
import { EYES, HEIGHT, RADIUS, STEP, STRIDE } from "./solid.js";
import { CALM } from "./walk.js";

// Quake III and Source (Half-Life 2, Counter-Strike) give their numbers in units: 32 to the metre in Quake, 52 in Source.
//                         here            Quake III                Source
// run                     9 m/s           320 = 10 m/s             250 = 4.8 m/s
// ground acceleration     9 x run speed   10 x                     5.5 to 10 x
// friction, stop speed    6 /s, 3 m/s     6 /s, 100 = 3.1 m/s      4 to 5.2 /s, 80 to 100 = 1.5 to 1.9 m/s
// gravity, jump           20 m/s2, 1.2 m  800 = 25 m/s2, 1.4 m     800 = 15 m/s2, 1.1 m
// air: cap, acceleration  0.8, 60 m/s2    none, 1 x run speed      30 = 0.6 m/s, 10 to 12 x run speed
// step                    0.45 m          18 = 0.56 m              18 = 0.34 m
const TICK = 1 / 120;        // seconds: the physics always takes steps of this length, so every frame rate plays the same
const SPEED = 9, CREEP = 4;  // m/s: running, and ducking when too slow to slide
const TOP = 22;              // m/s: nothing gets you faster than this
const GRIP = 80;             // m/s2: how hard the feet push on the ground
const FRICTION = 6, STOP = 3;   // 1/s: how fast the ground slows you. Below STOP (m/s) it brakes as hard as at STOP.
const GRAVITY = 20;          // m/s2: twice the real one, so a jump takes 0.7 s and not a second
const JUMP = Math.sqrt(2 * GRAVITY * 1.2);   // m/s: 1.2 m high, as in walk mode
const FASTEST_FALL = 50;
const EARLY = 0.12, COYOTE = 0.1;   // seconds: a jump asked for just before landing, or just after running off an edge, still counts

// In the air the keys may only add speed while you move slower than AIR in the direction they point. Pointing them sideways while
// you turn always leaves room for that, so your speed grows: this is what makes hopping a skill.
const AIR = 0.8, AIR_GRIP = 60;   // m/s, m/s2
const DRIFT = 4;             // m/s: a jump from standing can be steered up to this, to get onto things
const BEND = 20;             // m/s2: holding only the forward key, you curve towards where you look, without gaining speed

const SLIDE = 6, SLIDE_END = 4;   // m/s: ducking slides from this speed, down to that
const SLIDE_DRAG = 4, SLIDE_TURN = 1.5;   // m/s2, radians/s
// A slide starts with a push of BOOST m/s, up to BOOST_TOP, if you press the key on the ground or at most FRESH seconds before landing.
// So hop, press, land, hop again gains speed each time, and holding the key does not. REST: seconds between two pushes, less with a hop between.
const BOOST = 2.5, BOOST_TOP = 15, FRESH = 0.3, REST = 1.5, HOP_REST = 0.5;
const LOW = 1.1, LOW_EYES = 0.92;   // metres: height of the body and the eyes when ducking or sliding

// Getting past things. Heights in metres above the feet.
const HURDLE = 0.8;          // running over it needs no key: pipes and kerbs, but not railings, which keep you from falling
const REACH = 1.3;           // a jump at something this high carries you onto or over it, at the speed you came with
const HAUL = 6;              // m/s: how fast you rise then
const STOOP = 6;             // m/s: under a low pipe, where you duck by yourself
const SLIM = 0.15, SQUEEZE = 3;   // metres, m/s: turned sideways, to get through a gap or between the rails of a ladder
const CLIMB = 5, DROP = 9, KICK = 5;   // m/s: up and down a ladder, sliding down it with the duck key, and jumping off
const TRAPPED = 3, WALLS = 4;   // seconds of trying to leave a hole with no way out, or this many of 8 directions tried twice as long, before you are put back
const ROOM = 22, TRIES = 3;   // metres: a closed place smaller than this lets you look around, and puts you back once you ran into its walls in 3 directions
const CELL = 0.15;           // metres between the places looked at for a way out
const LOST = 0.8;            // seconds of falling with nothing below, before you are put back
const WIDER = CALM ? 0 : 10, LEAN = CALM ? 0 : 0.02, SLIDE_LEAN = CALM ? 0 : 0.05;   // degrees of lens at full speed; radians of roll

// value, moved towards goal; exactly there in the end, so the page can sleep
function ease(value, goal, rate) {
  const next = value + (goal - value) * (1 - Math.exp(-rate * TICK));
  return Math.abs(next - goal) < 1e-4 ? goal : next;
}

export function makeRunner({ feet, solid }) {
  const { ground, blocked, contact } = solid;
  const v = new THREE.Vector3(), safe = new THREE.Vector3();   // safe: the last good place to stand
  const anchor = new THREE.Vector3(), walls = new Set();   // where you have been for a while, and the directions you could not go from there
  let hole = null;   // the search for a way out of a hole you seem to be in
  let room = null;   // a wider look for a way out, a little in each tick: { from, search, cells, walls, closed, again: the tick for the next one }
  let grounded = true, low = false, slim = false, sliding = false;
  let vault = null, ladder = null;   // what you are getting over: { top, x, z: your speed, soft: the camera only follows }. The ladder you are on, from solid.js
  let duckHeld = false, jumpHeld = false, ticks = 0;
  // Seconds left:
  let wanted = 0, coyote = 0, rest = 0, fresh = 0, bent = 0, thin = 0, apart = 0, tired = 0;   // bent, thin: stay low or slim; apart: leave the ladder alone; tired: no hop from what you vault over
  let lost = 0, firm = 0, stopped = 0, trapped = 0;   // seconds so far
  let climbed = 0, sunk = 0;   // metres stepped up and down just now
  let left = 0, lastYaw = null;   // left: time not yet simulated
  // The camera: eye height, how far it trails behind a step up or down, the knees giving way on landing, roll, wider lens
  let eyes = EYES, roll = 0, wider = 0;
  const lag = [0, 0], dip = [0, 0];   // metres, m/s
  let now = [0, 0, 0, 0, 0], before = now;   // x, y, z, roll and lens after the last two ticks; the picture is drawn between them

  const speed = () => Math.hypot(v.x, v.z);
  const height = () => low ? LOW : HEIGHT, radius = () => slim ? SLIM : RADIUS;
  const fits = (x, y, z, tall = height(), wide = radius()) => !blocked(x, y, z, tall, wide);

  const aside = keys => Math.abs(keys.right) > 0.3 * Math.abs(keys.ahead);   // a thumb never pushes a stick quite straight

  function scale(to) {   // keep the direction, change the speed
    const from = speed(), by = from ? THREE.MathUtils.clamp(to, 0, TOP) / from : 0;
    v.x *= by;
    v.z *= by;
  }

  // Speed up in the direction x, z until the speed in that direction is wish
  function push(x, z, wish, grip) {
    const add = Math.min(wish - (v.x * x + v.z * z), grip * TICK);
    if (add > 0) { v.x += add * x; v.z += add * z; }
  }

  // Turn towards the direction x, z, by at most this many radians
  function steer(x, z, most) {
    if (!x && !z) return;
    const angle = Math.atan2(v.x * z - v.z * x, v.x * x + v.z * z);
    if (Math.abs(angle) > 2.5) return;   // the back key does not turn you round
    const turn = THREE.MathUtils.clamp(angle, -most, most), cos = Math.cos(turn), sin = Math.sin(turn);
    [v.x, v.z] = [v.x * cos - v.z * sin, v.x * sin + v.z * cos];
  }

  // The top of what is in the way in the direction x, z, if it is at most reach high and there is room for you on it, sideways if need be
  function ledge(x, z, reach) {
    for (const wide of slim ? [SLIM] : [RADIUS, SLIM]) {
      for (const away of [0.3, 0.5]) {
        const px = feet.x + x * away, pz = feet.z + z * away, y = ground(px, pz, feet.y + reach, reach - STEP);
        if (y === -Infinity || !fits(px, y, pz, LOW, wide) || !fits(feet.x, y, feet.z, LOW, wide)) continue;
        if (wide === SLIM) {
          slim = true;
          thin = 0.4;
        }
        return y;
      }
    }
    return null;
  }

  // Bend for a pipe that only your head would hit: it is at the place x, z, and lower down there is room
  function bend(x, z) {
    const y = Math.max(feet.y, ground(x, z, feet.y + STEP, STEP));
    if (low || fits(x, y, z, HEIGHT) || !fits(x, y, z, LOW)) return false;
    low = true;
    bent = 0.25;
    return true;
  }

  // x, z: where the keys point, a unit vector or 0, 0
  function moveLevel(dt, x, z) {
    if (vault) [v.x, v.z] = [vault.x, vault.z];
    if (!v.x && !v.z) return;
    const y = feet.y, dx = v.x * dt, dz = v.z * dt, was = { x: v.x, z: v.z };
    let met = 0;   // how squarely you ran into something: 1 is head on
    const clip = (nx, nz) => {   // lose the speed that goes into a wall. nx, nz: the way out of it
      const into = v.x * nx + v.z * nz;
      if (into < 0) { v.x -= into * nx; v.z -= into * nz; }
      met = Math.max(met, nx || nz ? -(x * nx + z * nz) : 1);
    };
    const go = (gx, gz) => {
      const [fx, fy, fz] = feet, most = Math.hypot(gx, gz) + 0.02;
      if (!solid.stride(feet, gx, gz, height(), radius(), clip)) return false;
      const far = Math.hypot(feet.x - fx, feet.z - fz);
      if (far > most) {   // you were inside something: out of it a bit at a time, not at once
        feet.x = fx + (feet.x - fx) * most / far;
        feet.z = fz + (feet.z - fz) * most / far;
      }
      if (climbed + feet.y - fy < STEP + 0.01 && (far <= most || fits(feet.x, feet.y, feet.z) || !fits(fx, fy, fz))) {
        climbed += feet.y - fy;
        return true;
      }
      feet.set(fx, fy, fz);   // bars above each other are a wall, not stairs
      return false;
    };
    if (!go(dx, dz)) {   // a corner or a low beam: try along it
      met = 1;
      if (go(dx, 0)) v.z = 0;
      else if (go(0, dz)) v.x = 0;
      else v.x = v.z = 0;
    }
    const step = feet.y - y;
    lag[0] -= step;
    if (step && v.y > 0 && !vault) v.y = Math.sqrt(Math.max(v.y * v.y - 2 * GRAVITY * step, 0));   // stepping up must not make a jump higher
    if (vault || met < 0.4 || !x && !z) return;

    if (bend(feet.x + x * 0.1, feet.z + z * 0.1)) {
      [v.x, v.z] = [was.x, was.z];
      return;
    }
    const top = v.y > -8 ? ledge(x, z, grounded ? HURDLE : REACH) : null;
    if (top !== null) {
      const least = Math.max(DRIFT / (Math.hypot(was.x, was.z) || 1), 1), onward = was.x * x + was.z * z > 0;
      vault = onward ? { top, x: was.x * least, z: was.z * least } : { top, x: x * DRIFT, z: z * DRIFT };
      vault.soft = grounded;
      if (!grounded && v.y < 0) lag[1] += v.y - HAUL;   // the camera turns from falling to rising more slowly than the body
      grounded = sliding = false;
    } else if (apart <= 0 && ticks % 6 === 0) grab(x, z);
  }

  // The feet go to the floor: down at once, up as far as steps may carry you now
  function rise(floor) {
    const up = Math.min(floor - feet.y, Math.max(STEP - climbed, 0));
    feet.y += up;
    climbed += Math.max(up, 0);
  }

  function moveUpright(dt) {
    if (grounded) {
      const floor = ground(feet.x, feet.z, feet.y + STEP, 2 * STEP);
      sunk += Math.max(feet.y - floor, 0);
      if (floor > -Infinity && sunk < STEP + 0.01) {   // a step down, not a fall
        const y = feet.y;
        rise(floor);
        lag[0] += y - feet.y;
        return;
      }
      sunk = 0;
      if (floor === -Infinity && nothing()) return;
      grounded = false;
      coyote = COYOTE;
    }
    if (vault) v.y = HAUL;
    const up = vault ? Math.min(HAUL * dt, Math.max(vault.top - feet.y, 0)) : v.y * dt - GRAVITY * dt * dt / 2;
    if (!vault) v.y = Math.max(v.y - GRAVITY * dt, -FASTEST_FALL);
    if (up > 0 && !fits(feet.x, feet.y + up, feet.z) && fits(feet.x, feet.y, feet.z)) {   // hit the head
      if (vault && !low && fits(feet.x, feet.y + up, feet.z, LOW)) {
        low = true;
        bent = 0.25;
      } else {
        v.y = 0;
        vault = null;
      }
    } else if (up < 0) {
      const floor = ground(feet.x, feet.z, feet.y + STEP, STEP - up), y = feet.y;
      feet.y += up;
      if (feet.y <= floor) {
        if (!CALM) dip[1] += Math.max(0.24 * v.y, -7);
        if (floor > y) {   // landed on something above your feet
          feet.y = y;
          rise(floor);
          lag[0] += y - feet.y;
        } else feet.y = floor;
        v.y = 0;
        grounded = true;
      }
    } else {
      feet.y += up;
      if (vault?.soft) lag[0] -= up;
    }
    if (vault && feet.y > vault.top - 0.02) {   // over it, at the speed you came with
      [v.x, v.y, v.z] = [vault.x, 0, vault.z];
      if (!vault.soft) lag[1] += HAUL;   // the body stops rising at once, the camera does not
      vault = null;
      tired = 0.2;
    }
  }

  // The ground is switched off: stay level
  function nothing() {
    return ground(feet.x, feet.z, feet.y + STEP) === -Infinity && ground(safe.x, safe.z, safe.y + STEP) === -Infinity;
  }

  function grab(x, z) {
    const found = (x || z) && solid.ladder(feet.x, feet.y, feet.z, x, z);
    if (!found || grounded && found.top < feet.y + STEP) return;   // not from the floor it leads up to
    ladder = found;
    wanted = 0;
    v.set(0, 0, 0);
    slim = true;
    grounded = sliding = false;
  }

  function release(x, y, z) {
    ladder = null;
    apart = 0.3;
    v.set(x, y, z);
    thin = 0.2;
    coyote = 0;
  }

  // On a ladder: the forward key goes up, or down when you look down; the back key goes down
  function climb(x, z, keys, pitch) {
    const { nx, nz } = ladder, away = x * nx + z * nz, OUT = 0.3;   // OUT: from the rungs to the middle of the body
    if (wanted > 0 && !jumpHeld) {
      const kick = away > -0.5 && (x || z) ? [x, z] : [nx, nz];
      wanted = 0;
      return release(kick[0] * KICK, KICK, kick[1] * KICK);
    }
    if (keys.ahead > 0 && away > 0.7) return release(x * DRIFT, 0, z * DRIFT);   // you turned round and walk off
    const found = ticks % 6 ? ladder : solid.ladder(feet.x, feet.y, feet.z, -nx, -nz);
    if (found) Object.assign(ladder, { x: found.x, z: found.z, top: found.top });
    const out = (feet.x - ladder.x) * nx + (feet.z - ladder.z) * nz, off = (feet.z - ladder.z) * nx - (feet.x - ladder.x) * nz;
    const move = (gx, gz) => solid.stride(feet, gx, gz, height(), SLIM);

    // Sideways: with the keys, or else back to the middle
    const most = SQUEEZE * TICK, sideways = aside(keys) ? most * Math.sign(x * -nz + z * nx) : THREE.MathUtils.clamp(-off, -most, most);
    const outwards = THREE.MathUtils.clamp(OUT - out, -most, keys.ahead > 0 ? 0 : most);
    const y = feet.y;
    move(sideways * -nz + outwards * nx, sideways * nx + outwards * nz);
    feet.y = y;
    if (Math.abs(off) > 0.45) return release(x * SQUEEZE, 0, z * SQUEEZE);

    const down = keys.ahead < 0 || pitch < -0.7 && keys.ahead > 0;
    const go = keys.duck ? -DROP : down ? -CLIMB : keys.ahead * CLIMB, dy = go * TICK;
    v.y = go;
    if (dy > 0) {
      if (feet.y + dy <= ladder.top + 0.05) {
        if (fits(feet.x, feet.y + dy, feet.z, height(), SLIM)) feet.y += dy;
        else if (!low && fits(feet.x, feet.y + dy, feet.z, LOW, SLIM)) low = true;
      }
      if (feet.y + STEP < ladder.top) return;
      const from = feet.y;   // near the top: onto the last rung, and over it
      move(-nx * most, -nz * most);
      lag[0] -= feet.y - from;
      if ((feet.x - ladder.x) * nx + (feet.z - ladder.z) * nz < 0.02) release(-nx * DRIFT, 0, -nz * DRIFT);
    } else if (dy < 0) {
      const floor = ground(feet.x, feet.z, feet.y + 0.1, 0.1 - dy);
      feet.y = Math.max(feet.y + dy, floor);
      if (feet.y === floor) {
        release(0, 0, 0);
        grounded = true;
      } else if (!found && feet.y < ladder.top - 2) release(0, go, 0);   // the ladder ends above the ground
    }
  }

  // Is there a way to get this far from a spot, by stepping, ducking, squeezing, vaulting, dropping or climbing a ladder?
  // It looks at one place at a time, the farthest one yet, so in the open it ends soon. cells: every place it got to.
  // It counts on 0.2 m less than the highest jump, as a way out that you can hardly take is none.
  // wait: rather yield true until the models there are read than make this frame late.
  function* wayOut(spot, far, wait = true, cells = new Set()) {
    const DEEP = 6;
    const seen = new Set(), asked = new Set(), rings = [];
    const add = (i, k, y) => {
      cells.add(`${i},${k}`);
      (rings[Math.floor(Math.hypot(i, k))] ??= []).push([i, k, y]);
    };
    add(0, 0, spot.y);
    while (rings.length) {
      const place = rings.at(-1)?.pop();
      if (!place) {
        rings.pop();
        continue;
      }
      const [i, k, y] = place;
      while (wait && !solid.ready(spot.x + i * CELL, spot.z + k * CELL, y - DEEP, y + REACH + 1.1 + LOW, 1)) yield true;
      for (const [di, dk] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const key = `${i + di},${k + dk},${Math.round(2 * y)}`, x = spot.x + (i + di) * CELL, z = spot.z + (k + dk) * CELL;
        if (seen.has(key)) continue;
        seen.add(key);
        const fromX = x - di * CELL, fromZ = z - dk * CELL;   // you rise here, with nothing above you on the whole way, and then go there
        const to = [STEP, REACH, REACH + 0.9].map(reach => ground(x, z, y + reach, reach + DEEP))
          .find(h => h > -Infinity && fits(x, Math.max(h, y), z, LOW, SLIM) && (h < y + STEP || fits(fromX, y, fromZ, h - y + LOW, SLIM)));
        if (to === undefined) {
          const side = `${Math.round(2 * fromX)},${Math.round(2 * fromZ)},${Math.round(2 * y)},${di},${dk}`;   // asked once per half metre: it takes long
          if (!asked.has(side)) {
            asked.add(side);
            if (solid.ladder(fromX, y, fromZ, di, dk)?.top > y + 1 && fits(fromX, y, fromZ, 1 + LOW, SLIM)) add(i, k, y + 1);   // it may lead nowhere, so look on from higher up
            if (wait) yield true;
          }
          if (ground(x, z, y + STEP, STEP + DEEP) === -Infinity && fits(x, y, z, LOW, SLIM) && ground(x, z, y) > -Infinity) return true;   // a long way down
          continue;
        }
        if (Math.hypot(i + di, k + dk) * CELL > far) return true;
        add(i + di, k + dk, Math.max(to, y - 0.3));   // falling, you still get ahead
      }
      yield false;
    }
    return false;
  }

  // A little more of a search. undefined: not done yet
  function lookOn(search) {
    for (let i = 0; i < 4; i++) {
      const { done, value } = search.next();
      if (done) return value;
      if (value) return;
    }
  }

  function canLeave(spot) {
    const search = wayOut(spot, 2.5, false);
    for (;;) {
      const { done, value } = search.next();
      if (done) return value;
    }
  }

  const inRoom = spot => !!room?.closed && room.cells.has(`${Math.round((spot.x - room.from.x) / CELL)},${Math.round((spot.z - room.from.z) / CELL)}`);

  // Out of a hole: back to where you last stood well, or if that is this hole too, to the nearest open spot
  function rescue() {
    if (safe.distanceTo(feet) > 3 && !inRoom(safe)) return reset(safe);
    const TURN = 2.4, spot = new THREE.Vector3();   // TURN: as in walk.js
    for (let i = 4; i < 4000; i++) {
      const r = 0.5 * Math.sqrt(i);
      spot.set(feet.x + r * Math.cos(i * TURN), 0, feet.z + r * Math.sin(i * TURN));
      if (inRoom(spot)) continue;
      spot.y = ground(spot.x, spot.z, feet.y + (room?.closed ? 5 : HEIGHT));   // a closed place may be a pit
      const level = [[0.4, 0], [-0.4, 0], [0, 0.4], [0, -0.4]].every(([a, b]) => Math.abs(ground(spot.x + a, spot.z + b, spot.y + STEP, 2 * STEP) - spot.y) < STEP);   // not the top of a wall
      if (level && !contact(spot.x, spot.y, spot.z, HEIGHT, 0.4).depth && canLeave(spot)) return reset(spot);
    }
  }

  // The same for a closed place of up to ROOM wide, where you may just be looking around
  function watchRoom(x, z) {
    if (room && (Math.hypot(feet.x - room.from.x, feet.z - room.from.z) > ROOM || room.closed && !inRoom(feet))) room = null;
    room ??= { from: feet.clone(), walls: new Set(), again: ticks + 240 };
    if (stopped > 0.2) room.walls.add(Math.round(Math.atan2(x, z) / (Math.PI / 4)) & 7);
    if (!room.search && !room.closed && grounded && ticks >= room.again) {
      room.from.copy(feet);
      room.cells = new Set();
      room.search = wayOut(feet.clone(), ROOM, true, room.cells);
    }
    const out = room.search && lookOn(room.search);
    if (out !== undefined && room.search) {
      room.search = null;
      room.closed = !out;
      room.again = ticks + 480;
      if (out) room.walls.clear();
    }
    if (room.closed && room.walls.size >= TRIES) rescue();
  }

  // Gaps and holes. moved: metres in this tick.
  function getUnstuck(x, z, moved) {
    const trying = !!(x || z);
    stopped = trying && moved < 0.2 * CREEP * TICK ? stopped + TICK : 0;
    if (stopped > 0.12 && !slim && ticks % 6 === 0) {   // turn sideways if that opens a way
      for (const angle of [0, 0.5, -0.5]) {
        const dx = x * Math.cos(angle) - z * Math.sin(angle), dz = x * Math.sin(angle) + z * Math.cos(angle);
        const spots = [0.15, 0.4].map(d => [feet.x + dx * d, feet.y, feet.z + dz * d]);
        if (!spots.every(p => fits(...p, LOW, SLIM)) || spots.every(p => fits(...p, LOW, RADIUS))) continue;
        slim = true;
        thin = 0.4;
        if (!spots.every(p => fits(...p, HEIGHT, SLIM))) {
          low = true;
          bent = 0.4;
        }
        break;
      }
    }
    if (Math.hypot(feet.x - anchor.x, feet.z - anchor.z) > 2 || Math.abs(feet.y - anchor.y) > 4) {   // jumping up and down in a hole is no way out of it
      anchor.copy(feet);
      trapped = 0;
      walls.clear();
    } else if (trying) trapped += TICK;
    if (stopped > 0.2) walls.add(Math.round(Math.atan2(x, z) / (Math.PI / 4)) & 7);
    if (trapped < TRAPPED) hole = null;
    else if (!hole && ticks % 120 === 0) hole = wayOut(feet.clone(), 2.5);
    const out = hole && lookOn(hole);
    if (hole && out !== undefined) hole = null;
    if (trapped > 2 * TRAPPED && walls.size >= WALLS || out === false) rescue();
    else watchRoom(x, z);
  }

  function tick(yaw, pitch, keys) {
    before = now;
    ticks++;
    const sin = Math.sin(yaw), cos = Math.cos(yaw), both = Math.max(Math.hypot(keys.right, keys.ahead), 1e-9), full = Math.min(both, 1);
    const x = (keys.right * cos - keys.ahead * sin) / both, z = (-keys.right * sin - keys.ahead * cos) / both;   // where the keys point
    const from = [feet.x, feet.y, feet.z];
    if (keys.jump) wanted = EARLY;   // holding the key keeps you hopping
    if (keys.duck && !duckHeld) fresh = FRESH;
    if (ladder) climb(x, z, keys, pitch);
    else go(x, z, full, keys, cos, sin);
    duckHeld = keys.duck;
    jumpHeld = keys.jump;

    if (!ladder) getUnstuck(x, z, Math.hypot(feet.x - from[0], feet.y - from[1], feet.z - from[2]));
    wanted -= TICK;
    coyote -= TICK;
    rest -= TICK;
    fresh -= TICK;
    bent -= TICK;
    thin -= TICK;
    apart -= TICK;
    tired -= TICK;
    keepSafe();
    moveCamera(cos, sin);
  }

  function go(x, z, full, keys, cos, sin) {
    // Stand up, or turn straight again, as soon as there is room here and a little further on
    const ax = feet.x + v.x * 0.1, az = feet.z + v.z * 0.1;
    if (keys.duck) low = true;
    else if (low && bent <= 0 && fits(feet.x, feet.y, feet.z, HEIGHT) && (fits(ax, feet.y, az, HEIGHT) || !fits(ax, feet.y, az, LOW))) low = false;
    if (slim && thin <= 0 && fits(feet.x, feet.y, feet.z, height(), RADIUS)) slim = false;
    if (!low && grounded && ticks % 3 === 0 && speed() > STOP) bend(feet.x + v.x * 0.12, feet.z + v.z * 0.12);   // before you get there

    if (wanted > 0 && !vault && tired <= 0 && (grounded || coyote > 0) && !nothing()) {   // before the friction, so a hop at the moment of landing costs no speed
      v.y = JUMP;
      grounded = false;
      wanted = coyote = 0;
      rest = Math.min(rest, HOP_REST);
    }
    if (grounded) {
      const fast = keys.duck && speed() > (sliding ? SLIDE_END : SLIDE);
      if (fast && !sliding && fresh > 0 && rest <= 0) {
        scale(Math.max(speed(), Math.min(speed() + BOOST, BOOST_TOP)));
        rest = REST;
        fresh = 0;
      }
      sliding = fast;
      if (sliding) {
        scale(speed() - SLIDE_DRAG * TICK);
        steer(x, z, SLIDE_TURN * TICK);
      } else {
        scale(speed() - Math.max(speed(), STOP) * FRICTION * TICK);
        push(x, z, full * (slim ? SQUEEZE : keys.duck ? CREEP : low ? STOOP : SPEED), GRIP);
      }
    } else if (!vault) {
      sliding = false;
      if (speed() < SLIDE) push(x, z, full * (speed() < DRIFT ? DRIFT : AIR), AIR_GRIP);
      else if (keys.ahead > 0 && !aside(keys)) steer(x, z, BEND / speed() * TICK);
      else {   // fast: with a sideways key the forward key makes no difference, so that you need not let go of it
        const side = keys.ahead > 0 ? Math.sign(keys.right) : 0;
        push(side ? side * cos : x, side ? -side * sin : z, full * AIR, AIR_GRIP);
      }
      if (ticks % 4 === 0 && apart <= 0 && keys.ahead && !aside(keys) && v.y > -12) grab(x * Math.sign(keys.ahead), z * Math.sign(keys.ahead));   // it is in front of you either way
      if (ladder) return;
    }
    if (speed() > TOP) scale(TOP);

    const rate = (speed() + 1) * TICK;   // stairs of up to 45 degrees at any speed. Steeper than that is a wall going up, and a fall going down
    climbed = Math.max(climbed - rate, 0);
    sunk = Math.max(sunk - rate, 0);
    const y = feet.y, parts = Math.max(1, Math.ceil(speed() * TICK / STRIDE));   // short moves, so no wall is skipped
    for (let i = 0; i < parts && !ladder; i++) {
      moveLevel(TICK / parts, x, z);
      if (!ladder) moveUpright(TICK / parts);
    }
    if (sliding && grounded) scale(Math.sqrt(Math.max(speed() ** 2 + 2 * GRAVITY * (y - feet.y), 0)));   // faster downhill, slower uphill
  }

  // Remember good places to stand, and go back to the last one from below the world
  function keepSafe() {
    firm = grounded && !low && !slim ? firm + TICK : 0;
    if (firm > 0.25) {
      firm = 0;
      if (!contact(feet.x, feet.y, feet.z, HEIGHT, 0.6).depth) safe.copy(feet);
    }
    if (grounded || ladder || v.y > 0) lost = 0;
    else if (ticks % 12 === 0) lost = ground(feet.x, feet.z, feet.y + STEP) === -Infinity ? lost + 12 * TICK : 0;
    if (lost > LOST) reset(safe);
  }

  // Back to 0 without bouncing. value: [metres, m/s]
  function settle(value, spring) {
    const slow = Math.exp(-spring * TICK), kick = value[1] + spring * value[0];
    value[0] = (value[0] + kick * TICK) * slow;
    value[1] = (value[1] - spring * kick * TICK) * slow;
    if (Math.abs(value[0]) < 1e-4 && Math.abs(value[1]) < 1e-3) value.fill(0);
  }

  function moveCamera(cos, sin) {
    settle(dip, 12);
    settle(lag, 22);
    lag[0] = THREE.MathUtils.clamp(lag[0], -0.9, 0.9);
    eyes = ease(eyes, low ? LOW_EYES : EYES, 14);
    roll = ease(roll, sliding ? SLIDE_LEAN : -LEAN * (v.x * cos - v.z * sin) / SPEED, 8);
    wider = ease(wider, WIDER * THREE.MathUtils.clamp((speed() - SPEED) / (TOP - SPEED), 0, 1), 5);
    now = [feet.x, feet.y + eyes + lag[0] + dip[0], feet.z, roll, wider];
  }

  // Stand still at a spot
  function reset(spot) {
    feet.copy(spot);
    safe.copy(spot);
    anchor.copy(spot);
    walls.clear();
    room = hole = null;
    v.set(0, 0, 0);
    grounded = true;
    low = slim = sliding = false;
    vault = ladder = null;
    wanted = coyote = rest = fresh = bent = thin = apart = tired = lost = firm = stopped = trapped = climbed = sunk = roll = wider = 0;
    lag.fill(0);
    dip.fill(0);
    eyes = EYES;
    now = before = [feet.x, feet.y + eyes, feet.z, 0, 0];
  }

  return {
    // Take over the body where walk.js has put it
    begin() {
      solid.refresh(true);
      reset(feet);
      left = 0;
      lastYaw = null;
    },
    jump() { wanted = EARLY; },
    get speed() { return speed(); },
    get sliding() { return sliding; },
    get grounded() { return grounded; },
    get climbing() { return !!ladder; },
    get wider() { return before[4] + (now[4] - before[4]) * left / TICK; },   // degrees to add to the lens
    // Moves and rolls the camera for one frame. keys: { ahead, right: -1 to 1, jump, duck: held or not }. yaw, pitch: the way you look, in radians.
    move(camera, keys, yaw, dt, pitch = 0) {
      lastYaw ??= yaw;
      if (dt > 0) {
        solid.refresh();
        solid.ready(feet.x + 0.3 * v.x, feet.z + 0.3 * v.z, feet.y - 1, feet.y + HEIGHT + 1, 1);   // where you will be in a moment
        left += dt;
        while (left >= TICK - 1e-9) {
          left = Math.max(left - TICK, 0);
          tick(yaw - (yaw - lastYaw) * Math.min(left / dt, 1), pitch, keys);   // the mouse turned evenly during the frame
        }
        lastYaw = yaw;
      }
      const [x, y, z, tilt] = now.map((value, i) => before[i] + (value - before[i]) * left / TICK);
      camera.position.set(x, y, z);
      camera.rotateZ(tilt);
    },
  };
}
