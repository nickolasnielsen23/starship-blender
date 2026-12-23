// Draws many meshes of one shader with a single call. Each mesh keeps its own culling, on/off switch and surface values.
import * as THREE from "three";

// glTF pads its packed attributes to 4 bytes. Keeping the padding as an unused component lets each one be copied as a block.
function padded(a) {
  const whole = a.isInterleavedBufferAttribute && a.offset === 0 && a.data.count === a.count && a.data.stride <= 4;
  return whole ? new THREE.BufferAttribute(a.data.array, a.data.stride, a.normalized) : a;
}

const layout = g => Object.keys(g.attributes).sort()
  .map(n => { const a = g.attributes[n]; return `${n} ${a.array.constructor.name} ${a.itemSize} ${a.normalized}`; }).join();

const TOO_SMALL = 1.25;   // a mesh whose radius is under this many pixels is not drawn: far bolts and valves cost most and show least
const SLICES = 64;        // depth steps for drawing near things first
const frustum = new THREE.Frustum(), matrix = new THREE.Matrix4(), sphere = new THREE.Sphere(), eye = new THREE.Vector3(), ahead = new THREE.Vector3();

// Chooses what to draw as three.js 0.170 does, but works out each mesh's place once (nothing moves) and skips what is too small to see.
class Batch extends THREE.BatchedMesh {
  onBeforeRender(renderer, scene, camera, geometry, material) {
    const info = this._instanceInfo, n = info.length;
    if (!this.places) {   // x, y, z, radius
      this.places = new Float32Array(n * 4); this.depths = new Float32Array(n); this.slices = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        this.getMatrixAt(i, matrix);
        this.getBoundingSphereAt(info[i].geometryIndex, sphere).applyMatrix4(matrix);
        this.places.set([sphere.center.x, sphere.center.y, sphere.center.z, sphere.radius], i * 4);
      }
    }
    const { places, depths, slices } = this, shapes = this._geometryInfo;
    frustum.setFromProjectionMatrix(matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(this.matrixWorld), renderer.coordinateSystem);
    const sides = frustum.planes.map(({ normal, constant }) => [normal.x, normal.y, normal.z, constant]);
    matrix.copy(this.matrixWorld).invert();
    eye.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(matrix);
    ahead.set(0, 0, -1).transformDirection(camera.matrixWorld).transformDirection(matrix);
    const flat = camera.isOrthographicCamera;   // the sun's view for shadows
    const height = renderer.getRenderTarget()?.height ?? renderer.domElement.height;
    const smallest = TOO_SMALL * (flat ? 1 : renderer.getPixelRatio()) / (camera.projectionMatrix.elements[5] * height / 2);

    const inSlice = new Uint32Array(SLICES + 1);
    let far = 1;
    for (let i = 0; i < n; i++) {
      slices[i] = 255;
      if (!info[i].visible || !info[i].active) continue;
      const x = places[i * 4], y = places[i * 4 + 1], z = places[i * 4 + 2], r = places[i * 4 + 3];
      const depth = (x - eye.x) * ahead.x + (y - eye.y) * ahead.y + (z - eye.z) * ahead.z;
      if (r < smallest * (flat ? 1 : Math.max(depth, 0))) continue;
      if (sides.some(([a, b, c, d]) => a * x + b * y + c * z + d < -r)) continue;
      depths[i] = Math.max(depth, 0); slices[i] = 0;
      if (depth > far) far = depth;
    }
    // near to far in SLICES steps; the square root makes the near ones thinner
    for (let i = 0; i < n; i++) {
      if (slices[i] === 255) continue;
      slices[i] = Math.min(SLICES - 1, Math.floor(Math.sqrt(depths[i] / far) * SLICES));
      inSlice[slices[i] + 1]++;
    }
    for (let s = 0; s < SLICES; s++) inSlice[s + 1] += inSlice[s];
    const count = inSlice[SLICES], order = this._indirectTexture.image.data;
    const lines = material.wireframe ? 2 : 1;   // three.js forgets that a wireframe has two indices for each one of the solid mesh
    const bytes = geometry.index.array.BYTES_PER_ELEMENT;
    for (let i = 0; i < n; i++) {
      if (slices[i] === 255) continue;
      const k = inSlice[slices[i]]++, shape = shapes[info[i].geometryIndex];
      order[k] = i; this._multiDrawStarts[k] = shape.start * bytes * lines; this._multiDrawCounts[k] = shape.count * lines;
    }
    this._indirectTexture.needsUpdate = true;
    this._multiDrawCount = count;
    this._visibilityChanged = false;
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
