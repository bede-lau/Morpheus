import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import { visibleSurface, type EachSplat } from './splat-pick';

/** A flat sheet of thin splats at each height, like the top of a table above a floor. */
const sheets = (...heights: [number, number][]): EachSplat => visit => { let i = 0;
  for (const [z, opacity] of heights) for (let x = -1; x <= 1.0001; x += .05) for (let y = -1; y <= 1.0001; y += .05)
    visit(i++, new THREE.Vector3(x, y, z), new THREE.Vector3(.03, .03, .0005), new THREE.Quaternion(), opacity); };
const down = (x: number, y: number) => new THREE.Ray(new THREE.Vector3(x, y, 3), new THREE.Vector3(0, 0, -1));

test('a click never slips between thin splats to the surface behind them', () => {
  for (let k = 0; k < 40; k++) { const hit = visibleSurface(sheets([.46, .95], [0, .95]), down(-.5 + k * .0237, .3 - k * .0171)); assert.ok(hit && Math.abs(hit.z - .46) < .002, String(hit?.z)); }
});
test('a slanted click lands on the sheet, haze is ignored, and nothing gives no hit', () => {
  const ray = new THREE.Ray(new THREE.Vector3(-1, 0, 1.46), new THREE.Vector3(1, 0, -1).normalize());
  const hit = visibleSurface(sheets([.46, .95], [0, .95]), ray)!; assert.ok(hit.distanceTo(new THREE.Vector3(0, 0, .46)) < .003, hit.toArray().join());
  assert.ok(Math.abs(visibleSurface(sheets([.9, .05], [.46, .95]), down(0, 0))!.z - .46) < .002);
  assert.equal(visibleSurface(sheets([.46, .95]), down(3, 3)), null);
});
test('surfaces that were cut away are skipped', () => assert.ok(Math.abs(visibleSurface(sheets([2, .95], [.46, .95]), down(0, 0), c => c.z < 1)!.z - .46) < .002));
