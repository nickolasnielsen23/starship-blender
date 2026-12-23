// Draws many meshes of one shader with a single call. Each mesh keeps its own culling, on/off switch and surface values.
import * as THREE from "three";

// glTF pads its packed attributes to 4 bytes. Keeping the padding as an unused component lets each one be copied as a block.
function padded(a) {
  const whole = a.isInterleavedBufferAttribute && a.offset === 0 && a.data.count === a.count && a.data.stride <= 4;
  return whole ? new THREE.BufferAttribute(a.data.array, a.data.stride, a.normalized) : a;
}

const layout = g => Object.keys(g.attributes).sort()
  .map(n => { const a = g.attributes[n]; return `${n} ${a.array.constructor.name} ${a.itemSize} ${a.normalized}`; }).join();

// three.js 0.170 forgets that a wireframe has two indices for each one of the solid mesh
class Batch extends THREE.BatchedMesh {
  onBeforeRender(renderer, scene, camera, geometry, material) {
    super.onBeforeRender(renderer, scene, camera, geometry, material);
    if (!material.wireframe) return;
    for (let i = 0; i < this._multiDrawCount; i++) { this._multiDrawStarts[i] *= 2; this._multiDrawCounts[i] *= 2; }
  }
}

// Takes the meshes out of the scene and returns [{ batch, meshes }], where instance i of a batch draws meshes[i].
// The meshes' world matrices must be up to date.
export function makeBatches(meshes, materialFor) {
  const kinds = new Map(), known = new Map();   // copies of a part share one geometry, which is stored once
  for (const m of meshes) {
    const g = known.get(m.geometry) ?? new THREE.BufferGeometry();
    if (!known.has(m.geometry)) known.set(m.geometry, g);
    for (const [name, a] of Object.entries(m.geometry.attributes)) g.setAttribute(name, padded(a));
    g.setIndex(m.geometry.index);
    g.boundingBox = m.geometry.boundingBox; g.boundingSphere = m.geometry.boundingSphere;   // from the file; slow to work out
    const key = `${m.castShadow} ${layout(g)}`;
    if (!kinds.has(key)) kinds.set(key, []);
    kinds.get(key).push({ m, g });
  }
  return [...kinds.values()].map(items => {
    const single = [...new Set(items.map(({ g }) => g))], stored = new Map(), list = items.map(({ m }) => m);
    const total = f => single.reduce((n, g) => n + f(g), 0);
    const batch = new Batch(items.length, total(g => g.attributes.position.count), total(g => g.index.count), materialFor(list));
    for (const { m, g } of items) {
      if (!stored.has(g)) stored.set(g, batch.addGeometry(g));
      batch.setMatrixAt(batch.addInstance(stored.get(g)), m.matrixWorld);
      m.removeFromParent();
    }
    batch.castShadow = list[0].castShadow; batch.receiveShadow = true;
    batch.frustumCulled = false;   // it culls its meshes one by one
    return { batch, meshes: list };
  });
}
