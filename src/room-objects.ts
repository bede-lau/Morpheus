import * as THREE from 'three';
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { RoomObject } from './rooms';
import type { Vec3 } from './types';

export type Solid = Pick<RoomObject, 'dimensions' | 'shape' | 'rgba'> & { assetId?: string | null };

/** Scale per axis that makes a model exactly this large. */
export function axisScale(dimensions: readonly number[], model: readonly number[]): Vec3 {
  if (dimensions.length !== 3 || model.length !== 3 || [...dimensions, ...model].some(v => !Number.isFinite(v) || v <= 0)) throw new Error('Invalid object size');
  return dimensions.map((v, i) => v / model[i]) as Vec3;
}
/** Draw order of the see-through solid shapes. The scan is one see-through object too, so sorting by distance would paint it over every shape that is farther away than its origin. */
export const SOLID_ORDER = 5;
/** The same shape and size the simulator uses, standing along Z. */
export function solidMesh(item: Solid, material: THREE.Material) {
  const mesh = new THREE.Mesh(item.shape === 'cylinder' ? new THREE.CylinderGeometry(.5, .5, 1, 40).rotateX(Math.PI / 2)
    : item.shape === 'ellipsoid' ? new THREE.SphereGeometry(.5, 32, 20) : new THREE.BoxGeometry(1, 1, 1), material);
  mesh.scale.fromArray(item.dimensions);
  return mesh;
}
/** The filled slices of a thing with a handle, as the simulator uses them. The walls between two slices are left out, so that the see-through shape shows only its outside. */
export function slicedMesh(slices: readonly number[][][], dimensions: readonly number[], material: THREE.Material) {
  const axis = dimensions[1] > dimensions[0] ? 1 : 0, half = dimensions[axis] / 2, hulls = slices.map(points => {
    const hull = new ConvexGeometry(points.map(p => new THREE.Vector3(p[0], p[1], p[2]))), at = hull.getAttribute('position'), kept: number[] = [];
    for (let i = 0; i < at.count; i += 3) {
      const along = [0, 1, 2].map(k => at.getComponent(i + k, axis)), wall = Math.max(...along) - Math.min(...along) < 2e-5 && Math.abs(along[0]) < half - 1e-4;
      if (!wall) for (let k = 0; k < 3; k++) kept.push(at.getX(i + k), at.getY(i + k), at.getZ(i + k));
    }
    hull.dispose(); return new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(kept, 3));
  });
  const geometry = mergeGeometries(hulls).scale(1 / dimensions[0], 1 / dimensions[1], 1 / dimensions[2]); geometry.computeVertexNormals(); for (const h of hulls) h.dispose();
  const mesh = new THREE.Mesh(geometry, material); mesh.scale.fromArray(dimensions); return mesh;
}
/** What an object looks like at its own size: its model, or its plain shape when it has none or the model cannot load. */
export function objectNode(item: Solid, onReady: () => void = () => {}, onMissing: () => void = () => {}) {
  const node = new THREE.Group(); let gone = false;
  const plain = () => { node.add(solidMesh(item, new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(item.rgba[0], item.rgba[1], item.rgba[2]), roughness: .75 }))); onReady(); };
  if (item.assetId) void new GLTFLoader().loadAsync(`/api/objects/assets/${encodeURIComponent(item.assetId)}/model.glb`).then(({ scene }) => {
    if (gone) return free(scene);
    const bounds = new THREE.Box3().setFromObject(scene), size = bounds.getSize(new THREE.Vector3()), scale = axisScale(item.dimensions, size.toArray());
    const holder = new THREE.Group(); scene.position.sub(bounds.getCenter(new THREE.Vector3())); holder.add(scene); holder.scale.fromArray(scale); node.add(holder); onReady();
  }).catch(() => { if (!gone) { plain(); onMissing(); } });
  else plain();
  return { node, dispose() { gone = true; node.removeFromParent(); free(node); } };
}
/** Size of what is really drawn, in the object's own axes. Read back for acceptance checks, never assumed. */
export function drawnSize(node: THREE.Object3D): number[] {
  const copy = new THREE.Group(); for (const child of node.children) copy.add(child.clone());
  copy.updateMatrixWorld(true); return new THREE.Box3().setFromObject(copy, true).getSize(new THREE.Vector3()).toArray();
}
export function free(root: THREE.Object3D) {
  root.traverse(o => { if (!(o instanceof THREE.Mesh)) return; o.geometry.dispose();
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) { for (const v of Object.values(m)) if (v instanceof THREE.Texture) v.dispose(); m.dispose(); } });
}
