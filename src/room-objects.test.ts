import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import * as THREE from 'three';
import { axisScale, objectNode, slicedMesh, solidMesh } from './room-objects';
import type { RoomObject } from './rooms';

const measured = (node: THREE.Object3D) => { node.updateMatrixWorld(true); return new THREE.Box3().setFromObject(node, true).getSize(new THREE.Vector3()).toArray(); };
const tolerance = .001;                                        // DIMENSION_TOLERANCE_M in pipeline/calibrated_room.py
for (const [name, id, axis, metres] of [['galley', 'tea-box', 1, .07], ['reading-room', 'candle', 2, .085]] as const)
  test(`what is drawn in the ${name} has the saved size on every axis, before and after one edit`, () => {
    const objects = JSON.parse(readFileSync(`tests/fixtures/rooms/${name}.json`, 'utf8')).objects as RoomObject[];
    for (const o of objects) {
      const sizes = [o.dimensions]; if (o.id === id) { const next = [...o.dimensions] as typeof o.dimensions; next[axis] = metres; sizes.push(next); }
      for (const dimensions of sizes) {
        const { node } = objectNode({ ...o, dimensions, rgba: o.rgba ?? [.5, .5, .5, 1], assetId: null });
        measured(node).forEach((v, i) => assert.ok(Math.abs(v - dimensions[i]) < tolerance, `${o.id} axis ${i}: ${v}`));
      }
    }
  });
test('each axis of a model scales alone, and a broken size is refused', () => {
  assert.deepEqual(axisScale([.1, .2, .3], [.1, .1, .1]).map(v => Math.round(v * 1e9) / 1e9), [1, 2, 3]);
  assert.throws(() => axisScale([.1, .2, 0], [.1, .1, .1]));
  assert.throws(() => axisScale([.1, .2, .3], [.1, NaN, .1]));
  const oval = solidMesh({ dimensions: [.1, .2, .3], shape: 'ellipsoid', rgba: [] }, new THREE.MeshBasicMaterial());
  measured(oval).forEach((v, i) => assert.ok(Math.abs(v - [.1, .2, .3][i]) < tolerance));
});
test('a thing with a handle is drawn as its filled slices, at its own size and without walls inside', () => {
  const block = (x: number, from: number, to: number) => [-x, x].flatMap(a => [from, to].flatMap(b => [-.04, .04].map(c => [a, b, c])));
  const mesh = slicedMesh([block(.035, -.05, 0), block(.035, 0, .02), block(.005, .02, .05)], [.07, .1, .08], new THREE.MeshBasicMaterial());
  measured(mesh).forEach((v, i) => assert.ok(Math.abs(v - [.07, .1, .08][i]) < tolerance));
  const at = mesh.geometry.getAttribute('position'), walls = Array.from({ length: at.count / 3 }, (_, i) => [0, 1, 2].map(k => at.getY(3 * i + k))).filter(y => Math.max(...y) - Math.min(...y) < 1e-6);
  assert.ok(walls.length && walls.every(y => Math.abs(Math.abs(y[0]) - .5) < 1e-6));
});
