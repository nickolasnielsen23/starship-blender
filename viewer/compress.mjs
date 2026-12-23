// Shrink a .glb for the web and split it in PARTS: node viewer/compress.mjs viewer/w3.glb writes w3_pad.glb and so on, then removes w3.glb
// Positions become whole numbers of a small step, normals and tones 8-bit. Parts that differ only in colour share their shape, and all copies
// of a part share one list of places. Then everything is packed with meshopt. No vertex or triangle is removed.
import { statSync, unlinkSync, writeFileSync } from "node:fs";
import { Accessor, NodeIO, PropertyType } from "@gltf-transform/core";
import { EXTMeshGPUInstancing, EXTMeshoptCompression, KHRMeshQuantization } from "@gltf-transform/extensions";
import { dedup, prune, quantize, reorder } from "@gltf-transform/functions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";

// Positions are stored as 16-bit counts of a step: this one (m) for parts, a coarser one for meshes too wide for it, about 5 mm at 300 m.
// Wider meshes than that (sea, beach, soil: 120 km) keep exact positions. Labels and plates lie 0.6 mm above what they are on: stay below that.
const STEP = 1 / 2048;
const MAX_WIDTH = 300;
const MAX_ERROR = 0.005;
// Their positions are only rounded, to these steps (m; x, height, z): the zeros that leaves pack well. Height is finer, to keep thin layers apart.
const WIDE_STEP = [1 / 256, 1 / 2048, 1 / 256];

// The viewer loads the parts in this order, so the opening view comes first. "rest" gets every model that is not listed.
const PARTS = {
  pad: ["tower", "mount", "booster", "site", "apron", "leftside", "buildings"],
  farm: ["farm", "rackfield", "farm1", "tower1", "pad1", "works1", "asu"],
  rest: null,
};
const listed = Object.values(PARTS).flatMap(names => names ?? []);

const file = process.argv[2];
await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
const io = new NodeIO()
  .registerExtensions([EXTMeshGPUInstancing, EXTMeshoptCompression, KHRMeshQuantization])
  .registerDependencies({ "meshopt.encoder": MeshoptEncoder, "meshopt.decoder": MeshoptDecoder });

const meshNodes = doc => doc.getRoot().listNodes().filter(n => n.getMesh());
const positions = node => node.getMesh().listPrimitives().map(p => p.getAttribute("POSITION"));

function width(accessor) {
  const lo = accessor.getMin([]), hi = accessor.getMax([]);
  return Math.max(...hi.map((h, i) => h - lo[i]));
}

// x, y, z of every vertex of a mesh at the place m, in one flat array: an array per vertex runs out of memory on a scene this size
function worldPoints(node, m = node.getWorldMatrix()) {
  const accessors = positions(node), e = [];
  const points = new Float64Array(3 * accessors.reduce((n, a) => n + a.getCount(), 0));
  let at = 0;
  for (const a of accessors) {
    for (let i = 0; i < a.getCount(); i++) {
      const [x, y, z] = a.getElement(i, e);
      for (let k = 0; k < 3; k++) points[at++] = m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k];
    }
  }
  return points;
}

function rounded(accessor) {
  const a = accessor.clone(), e = [];
  for (let i = 0; i < a.getCount(); i++) a.setElement(i, a.getElement(i, e).map((v, k) => Math.round(v / WIDE_STEP[k]) * WIDE_STEP[k]));
  return a;
}

// Store a mesh's positions as whole steps from its middle, and move and scale the nodes that use it to match
function countSteps(mesh, nodes) {
  const accessors = mesh.listPrimitives().map(p => p.getAttribute("POSITION")), e = [];
  const lo = [0, 1, 2].map(k => Math.min(...accessors.map(a => a.getMin([])[k])));
  const hi = [0, 1, 2].map(k => Math.max(...accessors.map(a => a.getMax([])[k])));
  const middle = lo.map((v, k) => Math.round((v + hi[k]) / 2 / STEP) * STEP);
  const step = Math.max(STEP, ...hi.map((h, k) => (h - lo[k]) / 65000));
  for (const p of mesh.listPrimitives()) {
    const a = p.getAttribute("POSITION"), counts = new Int16Array(3 * a.getCount());
    for (let i = 0; i < a.getCount(); i++) a.getElement(i, e).forEach((v, k) => { counts[3 * i + k] = Math.round((v - middle[k]) / step); });
    p.setAttribute("POSITION", a.clone().setArray(counts).setType(Accessor.Type.VEC3).setNormalized(false));
  }
  for (const n of nodes) {
    const m = n.getMatrix();
    for (let k = 0; k < 3; k++) m[12 + k] += m[k] * middle[0] + m[4 + k] * middle[1] + m[8 + k] * middle[2];
    for (let k = 0; k < 12; k++) m[k] *= step;
    n.setMatrix(m);
  }
}

// Tones run from 0 to 1
function byteTones(doc) {
  for (const p of doc.getRoot().listMeshes().flatMap(m => m.listPrimitives())) {
    const tone = p.getAttribute("_TONE");
    if (tone && !tone.getNormalized()) tone.setArray(Uint8Array.from(tone.getArray(), v => Math.round(v * 255))).setNormalized(true);
  }
}

// Replace the nodes that share a mesh and a parent by one node with a list of places. Returns which nodes each new one replaces.
function shareNodes(doc) {
  const extension = doc.createExtension(EXTMeshGPUInstancing).setRequired(true), buffer = doc.getRoot().listBuffers()[0], replaced = new Map();
  const list = (type, rows) => doc.createAccessor().setType(type).setArray(Float32Array.from(rows.flat())).setBuffer(buffer);
  for (const parent of new Set(meshNodes(doc).map(n => n.getParentNode()))) {
    if (!parent) continue;
    for (const [mesh, nodes] of Map.groupBy(parent.listChildren().filter(n => n.getMesh()), n => n.getMesh())) {
      if (nodes.length === 1 || nodes.some(n => n.listChildren().length)) continue;
      const places = extension.createInstancedMesh()
        .setAttribute("TRANSLATION", list(Accessor.Type.VEC3, nodes.map(n => n.getTranslation())))
        .setAttribute("ROTATION", list(Accessor.Type.VEC4, nodes.map(n => n.getRotation())))
        .setAttribute("SCALE", list(Accessor.Type.VEC3, nodes.map(n => n.getScale())));
      const one = doc.createNode(mesh.getName()).setMesh(mesh).setExtension("EXT_mesh_gpu_instancing", places);
      parent.addChild(one);
      replaced.set(one, nodes);
      nodes.forEach(n => n.dispose());
    }
  }
  return replaced;
}

// The world matrix of every copy that a node draws
function matrices(node) {
  const places = node.getExtension("EXT_mesh_gpu_instancing"), world = node.getWorldMatrix();
  if (!places) return [world];
  const [t, r, s] = ["TRANSLATION", "ROTATION", "SCALE"].map(k => places.getAttribute(k));
  return Array.from({ length: t.getCount() }, (_, i) => {
    const [x, y, z, w] = r.getElement(i, []), [a, b, c] = s.getElement(i, []), [u, v, h] = t.getElement(i, []);
    const m = [
      (1 - 2 * (y * y + z * z)) * a, 2 * (x * y + z * w) * a, 2 * (x * z - y * w) * a, 0,
      2 * (x * y - z * w) * b, (1 - 2 * (x * x + z * z)) * b, 2 * (y * z + x * w) * b, 0,
      2 * (x * z + y * w) * c, 2 * (y * z - x * w) * c, (1 - 2 * (x * x + y * y)) * c, 0,
      u, v, h, 1,
    ];
    return m.map((_, k) => [0, 1, 2, 3].reduce((sum, j) => sum + world[4 * j + (k % 4)] * m[4 * Math.floor(k / 4) + j], 0));
  });
}

// The file has a packed block for each of thousands of lists. Join those of one kind: fewer descriptions, and it unpacks faster. Images stay.
function joinBlocks(glb) {
  const view = new DataView(glb.buffer, glb.byteOffset), length = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + length))), data = glb.subarray(28 + length);
  const EXT = "EXT_meshopt_compression", kinds = new Map(), moved = [];
  json.bufferViews.forEach((v, i) => {
    const { mode, filter, byteStride, count = 0, byteOffset = 0, byteLength } = v.extensions?.[EXT] ?? v;
    const source = data.subarray(byteOffset, byteOffset + byteLength);
    const key = mode === "ATTRIBUTES" ? [byteStride, filter, v.target, v.byteStride].join() : `block ${i}`;
    if (!kinds.has(key)) kinds.set(key, { mode, filter, stride: byteStride, target: v.target, viewStride: v.byteStride, count: 0, raw: [], source });
    const kind = kinds.get(key);
    moved[i] = { kind, offset: kind.count * byteStride || 0 };
    if (mode === "ATTRIBUTES") {
      const raw = new Uint8Array(count * byteStride);
      MeshoptDecoder.decodeVertexBuffer(raw, count, byteStride, source);
      kind.raw.push(raw);
    }
    kind.count += count;
  });
  const blocks = [];
  let packed = 0, full = 0;
  const add = block => {
    const place = { byteOffset: packed, byteLength: block.length };
    blocks.push(block, Buffer.alloc(-block.length & 3));
    packed += block.length + (-block.length & 3);
    return place;
  };
  json.bufferViews = [...kinds.values()].map((k, i) => {
    k.index = i;
    if (!k.mode) return { buffer: 0, ...add(k.source) };
    const size = k.count * k.stride;
    const block = k.mode === "ATTRIBUTES" ? MeshoptEncoder.encodeGltfBuffer(Buffer.concat(k.raw), k.count, k.stride, k.mode) : k.source;
    const extension = { buffer: 0, ...add(block), mode: k.mode, filter: k.filter, byteStride: k.stride, count: k.count };
    const out = { buffer: 1, byteOffset: full, byteLength: size, target: k.target, byteStride: k.viewStride, extensions: { [EXT]: extension } };
    full += size + (-size & 3);
    return out;
  });
  for (const a of json.accessors) {
    const { kind, offset } = moved[a.bufferView];
    a.bufferView = kind.index;
    a.byteOffset = (a.byteOffset ?? 0) + offset || undefined;
    a.normalized ||= undefined;
  }
  for (const image of json.images ?? []) image.bufferView = moved[image.bufferView].kind.index;
  json.buffers = [{ byteLength: packed }, { byteLength: full, extensions: { [EXT]: { fallback: true } } }];
  const text = Buffer.from(JSON.stringify(json)), head = Buffer.alloc(20), middle = Buffer.alloc(8), pad = Buffer.alloc(-text.length & 3, " ");
  head.writeUInt32LE(0x46546c67, 0); // "glTF"
  head.writeUInt32LE(2, 4);
  head.writeUInt32LE(28 + text.length + pad.length + packed, 8);
  head.writeUInt32LE(text.length + pad.length, 12);
  head.writeUInt32LE(0x4e4f534a, 16); // "JSON"
  middle.writeUInt32LE(packed, 0);
  middle.writeUInt32LE(0x004e4942, 4); // "BIN"
  return Buffer.concat([head, text, pad, middle, ...blocks]);
}

async function writePart(out, names) {
  const doc = await io.read(file);
  for (const n of doc.getRoot().listScenes().flatMap(s => s.listChildren())) {
    const name = n.getName().replace("GRP_", "");
    if (names ? names.includes(name) : !listed.includes(name)) continue;
    n.traverse(child => child.dispose());
  }
  await doc.transform(prune({ keepAttributes: true, keepSolidTextures: true }));
  await doc.transform(reorder({ encoder: MeshoptEncoder }));
  const original = new Map(meshNodes(doc).map(n => [n, worldPoints(n)]));
  const wide = meshNodes(doc)
    .filter(n => positions(n).some(a => width(a) > MAX_WIDTH))
    .map(n => ({ node: n, exact: positions(n).map(rounded) }));
  const users = Map.groupBy(meshNodes(doc), n => n.getMesh());
  for (const { node } of wide) users.delete(node.getMesh());
  for (const [mesh, nodes] of users) countSteps(mesh, nodes);
  for (const { node, exact } of wide) node.getMesh().listPrimitives().forEach((p, i) => p.setAttribute("POSITION", exact[i]));
  byteTones(doc);
  await doc.transform(quantize({ pattern: /^(NORMAL|TEXCOORD_\d)$/, quantizeNormal: 8, cleanup: false }));
  const replaced = shareNodes(doc);
  await doc.transform(prune({ propertyTypes: [PropertyType.ACCESSOR], keepAttributes: true }));
  await doc.transform(dedup({ propertyTypes: [PropertyType.ACCESSOR] }));
  doc.createExtension(EXTMeshoptCompression)
    .setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  const packed = joinBlocks(await io.writeBinary(doc));

  // Read it back and compare every vertex before replacing the file
  let worst = 0, vertices = 0;
  const copies = meshNodes(await io.readBinary(packed)).flatMap(node => matrices(node).map(m => ({ node, m })));
  const old = meshNodes(doc).flatMap(n => replaced.get(n) ?? [n]).map(n => original.get(n));
  if (copies.length !== original.size || old.length !== original.size) throw new Error(`${out}: ${original.size} meshes became ${copies.length}`);
  for (const [n, points] of old.entries()) {
    const now = worldPoints(copies[n].node, copies[n].m);
    if (now.length !== points.length) throw new Error(`${copies[n].node.getName()} lost vertices in compression`);
    vertices += points.length / 3;
    for (let i = 0; i < points.length; i += 3) {
      const moved = Math.hypot(points[i] - now[i], points[i + 1] - now[i + 1], points[i + 2] - now[i + 2]);
      if (!(moved <= worst)) worst = moved; // also keeps NaN, which then fails the test below
    }
  }
  if (!(worst <= MAX_ERROR)) throw new Error(`compression moved a vertex by ${worst.toFixed(4)} m`);
  writeFileSync(out, packed);
  return { size: statSync(out).size, worst, vertices };
}

const before = statSync(file).size;
for (const [part, names] of Object.entries(PARTS)) {
  const out = file.replace(".glb", `_${part}.glb`);
  const { size, worst, vertices } = await writePart(out, names);
  if (!vertices) throw new Error(`${out} is empty`);
  console.log(`COMPRESSED ${out} ${(size / 1e6).toFixed(1)} MB, ${vertices} vertices moved at most ${(worst * 1000).toFixed(1)} mm`);
}
unlinkSync(file);
console.log(`was ${(before / 1e6).toFixed(1)} MB`);
