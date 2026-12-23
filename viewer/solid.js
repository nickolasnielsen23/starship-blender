// What a person on foot can stand on and bump into: the drawn triangles themselves, so models need no extra data.
// walk.js and run.js move the person; run.test.mjs checks all three.
import * as THREE from "three";

// Metres. Measured on a person in a hard hat who stands on the pipes of Pad 2's flame deflector (SpaceX's episode of 10 July 2026,
// 6:07), scaled by the pipes under their feet, 0.219 m apart: top of the hat 1.81 to 1.86, eyes 1.63 to 1.67.
export const HEIGHT = 1.83, EYES = 1.65, RADIUS = 0.25;
export const STEP = 0.45;           // the highest step taken without jumping: a stair, a kerb, a pipe on the ground
export const STRIDE = 0.12;         // longest move between two collision checks; shorter than RADIUS, so no wall is skipped
export const FOOT = 0.15;           // half the width of the foot print: wide enough to bridge a grating
const TOUCH = 0.01;                 // resting against a wall
const CHUNK = 64, PACK = 32;        // triangles per bounding box, and boxes per larger box
const CELL = 0.5, SIDE = 4, BLOCK = CELL * SIDE;   // metres: triangles are kept in cubes of CELL, made SIDE x SIDE x SIDE at a time
const MOST = 400_000;               // triangles kept, about 35 MB; then start again with what is near
// Materials you pass through: plants, and what is too small or too soft to stop anyone
const SOFT = /^(vLeaf|vPalm|frShrub|frFrond|frGrassy|rubber|tubing|label|dial|zinc)$/;
const PANE = 1;                     // metres: glass smaller than this is the front of a gauge, larger is a window

const LOWEST = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];

// The triangles of one geometry, with a box around every 64 of them. Neighbours in the index are mostly neighbours in space, so
// the boxes skip nearly everything. Copies of a part share their geometry, and so also this. All in the array's own units.
class Shape {
  constructor(g) {
    const a = g.attributes.position;
    this.array = a.isInterleavedBufferAttribute ? a.data.array : a.array;
    this.stride = a.isInterleavedBufferAttribute ? a.data.stride : a.itemSize;
    this.offset = a.isInterleavedBufferAttribute ? a.offset : 0;
    this.index = g.index?.array;
    this.count = g.index?.count ?? a.count;
    this.unit = a.normalized ? THREE.MathUtils.denormalize(1, this.array) : 1;
    this.chunks = this.packs = null;   // six numbers for each box: its lowest x, y, z and its highest
  }

  at(i) { return (this.index ? this.index[i] : i) * this.stride + this.offset; }

  corner(i, to) {
    const at = this.at(i);
    return to.set(this.array[at], this.array[at + 1], this.array[at + 2]);
  }

  build() {
    if (this.chunks) return;
    const { array, count } = this, chunks = Math.ceil(count / 3 / CHUNK), packs = Math.ceil(chunks / PACK);
    this.chunks = new Float32Array(6 * chunks);
    this.packs = new Float32Array(6 * packs);
    const box = [...LOWEST];
    for (let n = 0, i = 0; n < chunks; n++) {
      for (let k = 0; k < 6; k++) box[k] = LOWEST[k];
      for (const end = Math.min((n + 1) * CHUNK * 3, count); i < end; i++) {
        const at = this.at(i);
        for (let k = 0; k < 3; k++) {
          const value = array[at + k];
          if (value < box[k]) box[k] = value;
          if (value > box[k + 3]) box[k + 3] = value;
        }
      }
      this.chunks.set(box, 6 * n);
    }
    for (let n = 0; n < chunks; n++) {
      const p = 6 * Math.floor(n / PACK), first = n % PACK === 0;
      for (let k = 0; k < 3; k++) {
        this.packs[p + k] = Math.min(first ? Infinity : this.packs[p + k], this.chunks[6 * n + k]);
        this.packs[p + k + 3] = Math.max(first ? -Infinity : this.packs[p + k + 3], this.chunks[6 * n + k + 3]);
      }
    }
  }

  // Calls use(i) for the first corner i of each triangle whose chunk reaches into the box
  near({ min, max }, use) {
    this.build();
    const meets = (boxes, n) => boxes[6 * n] <= max.x && boxes[6 * n + 3] >= min.x && boxes[6 * n + 1] <= max.y && boxes[6 * n + 4] >= min.y
      && boxes[6 * n + 2] <= max.z && boxes[6 * n + 5] >= min.z;
    for (let p = 0; p < this.packs.length / 6; p++) {
      if (!meets(this.packs, p)) continue;
      for (let n = p * PACK; n < Math.min((p + 1) * PACK, this.chunks.length / 6); n++) {
        if (!meets(this.chunks, n)) continue;
        for (let i = n * CHUNK * 3; i < Math.min((n + 1) * CHUNK * 3, this.count); i += 3) use(i);
      }
    }
  }
}

const shapes = new WeakMap();   // of each geometry
function shapeOf(g) {
  if (!shapes.has(g)) shapes.set(g, new Shape(g));
  return shapes.get(g);
}

const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();   // the corners of the triangle being looked at
const edge = new THREE.Vector3(), other = new THREE.Vector3();

// A polygon of up to nine corners, cut by one plane after another
let poly = new Float64Array(27), spare = new Float64Array(27), corners = 0;
function whole() {
  a.toArray(poly, 0);
  b.toArray(poly, 3);
  c.toArray(poly, 6);
  corners = 3;
}
// Keep the part where side * (coordinate - at) >= 0. axis: 0, 1, 2 for x, y, z
function cut(axis, at, side) {
  let kept = 0;
  for (let i = 0; i < corners; i++) {
    const p = 3 * i, q = 3 * ((i + 1) % corners), dp = (poly[p + axis] - at) * side, dq = (poly[q + axis] - at) * side;
    if (dp >= 0) {
      for (let k = 0; k < 3; k++) spare[3 * kept + k] = poly[p + k];
      kept++;
    }
    if (dp >= 0 !== dq >= 0) {
      for (let k = 0; k < 3; k++) spare[3 * kept + k] = poly[p + k] + (poly[q + k] - poly[p + k]) * dp / (dp - dq);
      kept++;
    }
  }
  [poly, spare] = [spare, poly];
  corners = kept;
}

// meshes(): every mesh that can be stood on or walked into, visible ones only
export function makeSolid(meshes) {
  const placed = new Map(), blocks = new Map(), around = new THREE.Box3();
  let here = [], unread = [], seen = 0, held = 0, bottom = 0, top = 0, asked = 0, calls = 0, early = true;   // early: a block may still be made ahead of time in this frame; here: the meshes there are now; seen: tells one set of them from another

  function place(mesh) {
    const shape = shapeOf(mesh.geometry), g = mesh.geometry, { unit } = shape;
    if (!g.boundingBox) g.computeBoundingBox();
    const matrix = new THREE.Matrix4().makeScale(unit, unit, unit).premultiply(mesh.matrixWorld);
    return { shape, matrix, back: matrix.clone().invert(), box: g.boundingBox.clone().applyMatrix4(mesh.matrixWorld).expandByScalar(0.01) };
  }

  const isSoft = mesh => SOFT.test(mesh.material.name)
    || mesh.material.name === "glass" && placed.get(mesh).box.getSize(new THREE.Vector3()).length() < PANE;

  // Call this once per frame, before asking anything: models arrive one by one and can be switched off. It looks four times a second,
  // or at once if you say so.
  function refresh(atOnce = false) {
    early = true;
    for (const end = performance.now() + 1; unread.length && performance.now() < end;) unread.pop().build();   // a little per frame, or the first visit stutters
    if (calls++ % 15 && !atOnce) return;
    const list = meshes(), sum = list.reduce((n, m) => n + m.id, list.length);
    if (sum === seen) return;
    seen = sum;
    for (const m of list) if (!placed.has(m)) placed.set(m, place(m));
    here = list.filter(m => !isSoft(m)).map(m => placed.get(m));
    bottom = Math.min(...here.map(({ box }) => box.min.y));
    top = Math.max(...here.map(({ box }) => box.max.y));
    unread = here.map(({ shape }) => shape).filter(shape => !shape.chunks);
    blocks.clear();
    held = 0;
  }

  // Copies the triangles in a cube of BLOCK metres and sorts them into its cells. null when there are none.
  function build(bx, by, bz) {
    const box = new THREE.Box3(new THREE.Vector3(bx, by, bz).multiplyScalar(BLOCK), new THREE.Vector3(bx + 1, by + 1, bz + 1).multiplyScalar(BLOCK));
    box.expandByScalar(1e-4);
    const inner = new THREE.Box3(), list = [], cells = [];
    for (const { shape, matrix, back, box: outer } of here) {
      if (!outer.intersectsBox(box)) continue;
      shape.near(inner.copy(box).expandByScalar(0.005).applyMatrix4(back), i => {
        shape.corner(i, a).applyMatrix4(matrix);
        shape.corner(i + 1, b).applyMatrix4(matrix);
        shape.corner(i + 2, c).applyMatrix4(matrix);
        if (misses(box)) return;
        const n = list.length / 9;
        list.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
        const cell = (v, from) => THREE.MathUtils.clamp(Math.floor((v - from) / CELL), 0, SIDE - 1);
        const x1 = cell(Math.max(a.x, b.x, c.x), box.min.x), y1 = cell(Math.max(a.y, b.y, c.y), box.min.y), z1 = cell(Math.max(a.z, b.z, c.z), box.min.z);
        for (let x = cell(Math.min(a.x, b.x, c.x), box.min.x); x <= x1; x++) {
          for (let y = cell(Math.min(a.y, b.y, c.y), box.min.y); y <= y1; y++) {
            for (let z = cell(Math.min(a.z, b.z, c.z), box.min.z); z <= z1; z++) (cells[(x * SIDE + y) * SIDE + z] ??= []).push(n);
          }
        }
      });
    }
    held += list.length / 9;
    return list.length ? { list: Float64Array.from(list), cells, asked: new Uint32Array(list.length / 9) } : null;
  }

  const keyOf = (bx, by, bz) => ((bx + 65536) * 131072 + bz + 65536) * 1024 + by + 512;

  // Is everything within wide metres of a place, from low to high, read already? If not, this reads one block of it, at most once per frame.
  function ready(x, z, low, high, wide = 0.5) {
    if (unread.length) return false;
    const at = v => Math.floor(v / BLOCK);
    for (let bx = at(x - wide); bx <= at(x + wide); bx++) {
      for (let bz = at(z - wide); bz <= at(z + wide); bz++) {
        for (let by = at(high); by >= at(Math.max(low, bottom)); by--) {
          if (blocks.has(keyOf(bx, by, bz))) continue;
          if (early) blockAt(bx, by, bz);
          early = false;
          return false;
        }
      }
    }
    return true;
  }

  function blockAt(bx, by, bz) {
    const key = keyOf(bx, by, bz);
    let block = blocks.get(key);
    if (block === undefined) {
      if (held > MOST) {
        blocks.clear();
        held = 0;
      }
      blocks.set(key, block = build(bx, by, bz));
    }
    return block;
  }

  // Is the triangle at i wholly below low or above high, on one axis?
  function outside(list, i, low, high, axis) {
    const p = list[i + axis], q = list[i + axis + 3], r = list[i + axis + 6];
    return p < low && q < low && r < low || p > high && q > high && r > high;
  }
  function load(list, i) {
    a.set(list[i], list[i + 1], list[i + 2]);
    b.set(list[i + 3], list[i + 4], list[i + 5]);
    c.set(list[i + 6], list[i + 7], list[i + 8]);
  }

  const misses = box => Math.max(a.x, b.x, c.x) < box.min.x || Math.min(a.x, b.x, c.x) > box.max.x
    || Math.max(a.z, b.z, c.z) < box.min.z || Math.min(a.z, b.z, c.z) > box.max.z
    || Math.max(a.y, b.y, c.y) < box.min.y || Math.min(a.y, b.y, c.y) > box.max.y;

  // Calls use() for each triangle that reaches into the box, with its corners in a, b and c. At a border it may come twice.
  function near(box, use) {
    asked = (asked + 1) >>> 0;
    const cell = v => Math.floor(v / CELL), { min, max } = box, y0 = cell(min.y), y1 = cell(max.y), z0 = cell(min.z), z1 = cell(max.z);
    for (let x = cell(min.x); x <= cell(max.x); x++) {
      for (let z = z0; z <= z1; z++) {
        for (let y = y0; y <= y1; y++) {
          const block = blockAt(Math.floor(x / SIDE), Math.floor(y / SIDE), Math.floor(z / SIDE));
          if (!block) { y = Math.floor(y / SIDE) * SIDE + SIDE - 1; continue; }   // nothing in this one: on to the next
          const mask = SIDE - 1, inside = block.cells[((x & mask) * SIDE + (y & mask)) * SIDE + (z & mask)];
          if (!inside) continue;
          for (const n of inside) {
            if (block.asked[n] === asked) continue;
            block.asked[n] = asked;
            if (outside(block.list, 9 * n, min.y, max.y, 1) || outside(block.list, 9 * n, min.x, max.x, 0) || outside(block.list, 9 * n, min.z, max.z, 2)) continue;
            load(block.list, 9 * n);
            use();
          }
        }
      }
    }
  }

  // Height of the highest surface under a foot print, from high up to depth below that. -Infinity when there is none.
  const PRINT = [[0, 0], [FOOT, 0], [-FOOT, 0], [0, FOOT], [0, -FOOT]];
  function ground(x, z, high, depth = Infinity) {
    let highest = -Infinity;
    const start = Math.min(high, top), end = depth === Infinity ? bottom : Math.max(high - depth, bottom);
    const touch = () => {
      const area = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
      if (Math.abs(area) < 1e-9) return;   // upright: nothing to stand on
      const wx = (b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y), wz = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
      if (area * area * 3 > wx * wx + wz * wz) {   // less than 60 degrees steep: the highest point of the part under the foot
        whole();
        cut(1, high, -1);
        cut(0, x - FOOT, 1);
        cut(0, x + FOOT, -1);
        cut(2, z - FOOT, 1);
        cut(2, z + FOOT, -1);
        for (let i = 0; i < corners; i++) highest = Math.max(highest, poly[3 * i + 1]);
        return;
      }
      for (const [dx, dz] of PRINT) {   // steep: a wall must not lift you, so look at five spots only
        const px = x + dx - c.x, pz = z + dz - c.z;
        const u = ((b.z - c.z) * px + (c.x - b.x) * pz) / area, v = ((c.z - a.z) * px + (a.x - c.x) * pz) / area;
        if (u < -1e-6 || v < -1e-6 || u + v > 1 + 1e-6) continue;
        const y = u * a.y + v * b.y + (1 - u - v) * c.y;
        if (y <= high) highest = Math.max(highest, y);
      }
    };
    for (let y = start; y >= end && highest < y; y -= BLOCK) {   // from the top down, so what lies deeper is not even read
      around.min.set(x - FOOT, Math.max(y - BLOCK, end), z - FOOT);
      around.max.set(x + FOOT, y, z + FOOT);
      near(around, touch);
    }
    return highest >= end ? highest : -Infinity;
  }

  // How far the body, an upright cylinder above step height, is inside something, and the way out: x and z
  function contact(x, y, z, height = HEIGHT, radius = RADIUS) {
    const low = y + STEP, high = y + height, worst = { depth: 0, x: 0, z: 0 };
    around.min.set(x - radius, low, z - radius);
    around.max.set(x + radius, high, z + radius);
    near(around, () => {
      whole();
      cut(1, low, 1);
      cut(1, high, -1);
      let closest = Infinity, cx = 0, cz = 0, left = 0, right = 0;
      for (let i = 0; i < corners; i++) {
        const p = 3 * i, q = 3 * ((i + 1) % corners);
        const px = x - poly[p], pz = z - poly[p + 2], ex = poly[q] - poly[p], ez = poly[q + 2] - poly[p + 2];
        const t = THREE.MathUtils.clamp((px * ex + pz * ez) / (ex * ex + ez * ez || 1), 0, 1);
        const dx = px - t * ex, dz = pz - t * ez, d = Math.sqrt(dx * dx + dz * dz);
        if (d < closest) [closest, cx, cz] = [d, dx, dz];
        const turn = ex * pz - ez * px;
        if (turn > 1e-9) left++;
        else if (turn < -1e-9) right++;
        else { left++; right++; }
      }
      const over = corners >= 3 && (!left || !right);   // a low ceiling or a steep slope: no way out to the side
      const depth = over ? radius : radius - closest;
      if (depth > worst.depth) Object.assign(worst, { depth, x: over || !closest ? 0 : cx / closest, z: over || !closest ? 0 : cz / closest });
    });
    return worst;
  }
  const blocked = (x, y, z, height, radius) => contact(x, y, z, height, radius).depth > TOUCH;

  // One short move of the feet: slide along walls, then follow the ground. onWall(x, z): the way out of each wall met.
  // Returns false when there was no way to move.
  function stride(feet, dx, dz, height = HEIGHT, radius = RADIUS, onWall = null) {
    let x = feet.x + dx, z = feet.z + dz;
    for (let i = 0; i < 4; i++) {
      const hit = contact(x, feet.y, z, height, radius);
      if (hit.depth <= TOUCH / 2) break;
      onWall?.(hit.x, hit.z);
      x += hit.x * hit.depth;
      z += hit.z * hit.depth;
    }
    const y = Math.max(feet.y, ground(x, z, feet.y + STEP, STEP));
    // If you are inside something already, such as a model that was just switched on, let you walk out
    if (blocked(x, y, z, height, radius) && !blocked(feet.x, feet.y, feet.z, height, radius)) return false;
    feet.set(x, y, z);
    return true;
  }

  // The ladder within reach in the direction dx, dz (a unit vector) of someone at x, y, z: three or more thin level bars above each
  // other. Returns { x, z: its middle, nx, nz: from there to the climber, top, bottom: the highest and lowest rung near }, or null.
  const RUNG = [0.25, 1.15], THIN = 0.075, APART = [0.18, 0.46], REACH = 0.6;   // metres: length, width and spacing of the rungs
  function ladder(x, y, z, dx, dz) {
    const bars = [], px = x + dx * REACH / 2, pz = z + dz * REACH / 2;
    const wx = Math.abs(dx) * REACH / 2 + Math.abs(dz) * 0.45 + 0.1, wz = Math.abs(dz) * REACH / 2 + Math.abs(dx) * 0.45 + 0.1;
    around.min.set(px - wx, y - 1.4, pz - wz);   // from below the feet, to get onto it from above
    around.max.set(px + wx, y + 2.1, pz + wz);
    near(around, () => {
      const ab = a.distanceToSquared(b), bc = b.distanceToSquared(c), ca = c.distanceToSquared(a), long = Math.sqrt(Math.max(ab, bc, ca));
      const from = ab >= bc && ab >= ca ? a : bc >= ca ? b : c, to = from === a ? b : from === b ? c : a;
      if (long < RUNG[0] || long > RUNG[1] || Math.abs(from.y - to.y) > 0.03) return;
      const area = edge.subVectors(b, a).cross(other.subVectors(c, a)).length();
      if (area / long > THIN) return;
      bars.push({ y: Math.max(a.y, b.y, c.y), x: (from.x + to.x) / 2, z: (from.z + to.z) / 2, ax: (to.x - from.x) / long, az: (to.z - from.z) / long });
    });
    let best = null;
    for (const bar of bars) {
      const ahead = (bar.x - x) * dx + (bar.z - z) * dz, aside = Math.abs((bar.z - z) * dx - (bar.x - x) * dz);
      if (ahead < 0 || ahead > REACH || aside > 0.45 || Math.abs(bar.ax * dx + bar.az * dz) > 0.7) continue;
      const rungs = bars.filter(o => Math.hypot(o.x - bar.x, o.z - bar.z) < 0.08 && Math.abs(o.ax * bar.az - o.az * bar.ax) < 0.2)
        .map(o => o.y).sort((p, q) => p - q);
      const levels = rungs.filter((v, i) => v - (rungs[i - 1] ?? -Infinity) > THIN);   // a bar has a top and an underside
      const gaps = levels.slice(1).map((v, i) => v - levels[i]);
      if (levels.length < 3 || gaps.some(gap => gap < APART[0] || gap > APART[1])) continue;
      if (best && best.ahead <= ahead) continue;
      const side = Math.sign((x - bar.x) * -bar.az + (z - bar.z) * bar.ax) || 1;
      best = { x: bar.x, z: bar.z, nx: -bar.az * side, nz: bar.ax * side, top: rungs.at(-1), bottom: rungs[0], ahead };
    }
    return best;
  }

  return { refresh, ready, near, ground, contact, blocked, stride, ladder, get empty() { return !here.length; } };
}
