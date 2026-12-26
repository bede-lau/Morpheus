import test from 'node:test';
import assert from 'node:assert/strict';
import { computeBounds, estimateFloorZ, fitToScan, proposeColliders, roomFootprintBounds, scaleFromMeasurement, transformPoints } from './geometry.ts';

test('room footprint drops a thin exterior strip that percentile bounds keep', () => {
  const points: number[] = [];
  // 3 x 6 m room with floor and ceiling.
  for (let x = 0; x <= 3; x += 0.05) for (let y = 0; y <= 6; y += 0.05) points.push(x, y, 0, x, y, 2.4);
  // 3.5 m garden strip west of the room, only 1.5 m deep.
  for (let x = -3.5; x < 0; x += 0.05) for (let y = 0; y <= 1.5; y += 0.05) points.push(x, y, 0.5);
  const cloud = new Float32Array(points);
  assert.ok(computeBounds(cloud, 0.008).min[0] < -3);
  const room = roomFootprintBounds(cloud, 0.008);
  assert.ok(room.min[0] > -0.3 && room.min[0] < 0.1, `min x ${room.min[0]}`);
  assert.ok(room.max[0] > 2.8 && room.min[1] < 0.2 && room.max[1] > 5.8);
  assert.ok(Math.abs(room.max[2] - 2.4) < 1e-6);
});

function roomPoints(): Float32Array {
  const points: number[] = [];
  for (let x = 0; x <= 4; x += 0.1) for (let y = 0; y <= 4; y += 0.1) {
    points.push(x, y, 0);
    // Counter along one wall; open central aisle must remain open.
    if (x < 0.5) points.push(x, y, 0.9);
  }
  return new Float32Array(points);
}

test('bounds ignore invalid points and suppress distant floaters', () => {
  const points = new Float32Array([...roomPoints(), 1e6, 1e6, 1e6, NaN, 0, 0]);
  const bounds = computeBounds(points);
  assert.ok(bounds.max[0] < 5);
  assert.ok(bounds.max[2] < 1);
  assert.equal(estimateFloorZ(points), 0);
});

test('floor and obstacle proposals preserve an open central aisle', () => {
  const colliders = proposeColliders(roomPoints(), { floorZ: 0, cellSize: 0.25 });
  assert.equal(colliders[0].role, 'floor');
  assert.equal(colliders[0].position[2] + colliders[0].size[2] / 2, 0);
  assert.ok(colliders.some(c => c.role === 'obstacle'));
  for (const box of colliders.filter(c => c.role === 'obstacle')) {
    assert.ok(box.position[0] + box.size[0] / 2 < 1);
    assert.ok(box.position[2] + box.size[2] / 2 >= 0.9);
    assert.ok(box.size.every(n => n > 0 && Number.isFinite(n)));
  }
});

test('box budget coarsens without returning more boxes than requested', () => {
  const points: number[] = [...roomPoints()];
  for (let x = 0; x < 4; x += 0.2) for (let y = 0; y < 4; y += 0.2) {
    points.push(x, y, 0.4 + ((Math.round(x * 5) + Math.round(y * 5)) % 3) * 0.2);
  }
  const colliders = proposeColliders(new Float32Array(points), { maxBoxes: 8, cellSize: 0.1, minPoints: 1 });
  assert.ok(colliders.length <= 8);
  assert.ok(colliders.length > 1);
});

test('known ceiling samples are excluded', () => {
  const points = new Float32Array([...roomPoints(), 2, 2, 2.5, 2.01, 2, 2.5, 2, 2.01, 2.5]);
  const colliders = proposeColliders(points, { ceilingZ: 2.5, trimFraction: 0, minPoints: 1 });
  assert.ok(colliders.filter(c => c.role === 'obstacle').every(c => c.position[2] + c.size[2] / 2 < 2));
});

test('measurement and transform agree on metric scale and quaternion rotation', () => {
  assert.equal(scaleFromMeasurement([0, 0, 0], [2, 0, 0], 1), 0.5);
  const points = transformPoints(new Float32Array([2, 0, 0]), 0.5, [0, 0, 2], [Math.SQRT1_2, 0, 0, Math.SQRT1_2]);
  assert.ok(Math.abs(points[0]) < 1e-6);
  assert.ok(Math.abs(points[1] - 1) < 1e-6);
  assert.equal(points[2], 2);
});

test('invalid input and calibration fail clearly', () => {
  assert.throws(() => computeBounds(new Float32Array()), /No finite/);
  assert.throws(() => computeBounds(new Float32Array([0, 0])), /triples/);
  assert.throws(() => scaleFromMeasurement([0, 0, 0], [0, 0, 0], 1), /distinct/);
  assert.throws(() => proposeColliders(roomPoints(), { cellSize: 0 }), /Invalid/);
  assert.throws(() => proposeColliders(roomPoints(), { maxBoxes: 1 }), /Invalid/);
  assert.throws(() => proposeColliders(roomPoints(), { floorZ: 100 }), /above/);
});

test('proposed boxes shrink to the scan, pieces of one table are level, and nothing grows', () => {
  const points: number[] = [];
  for (let x = 0; x <= .7001; x += .02) for (let y = 0; y <= 1.0001; y += .02) points.push(x, y, .46 + ((points.length % 7) - 3) * .0005);
  const box = (id: string, x0: number, x1: number, y0: number, y1: number, top: number) => ({ id, name: id, type: 'box' as const, role: 'obstacle' as const, source: 'geometry-proposal' as const, enabled: true,
    position: [(x0 + x1) / 2, (y0 + y1) / 2, top / 2] as [number, number, number], size: [x1 - x0, y1 - y0, top] as [number, number, number], quaternion: [1, 0, 0, 0] as [number, number, number, number] });
  const before = [box('a', 0, .44, 0, 1.1, .5), box('b', .44, .88, 0, 1.1, .6)], after = fitToScan(before, points);
  const top = (c: typeof before[0]) => c.position[2] + c.size[2] / 2, right = (c: typeof before[0]) => c.position[0] + c.size[0] / 2;
  assert.equal(top(after[0] as typeof before[0]), top(after[1] as typeof before[0]));
  assert.ok(Math.abs(top(after[0] as typeof before[0]) - .461) < .003);
  assert.ok(Math.abs(right(after[1] as typeof before[0]) - .7) < .01);
  assert.ok(Math.abs(right(after[0] as typeof before[0]) - .44) < 1e-9, 'the joint between two pieces stays closed');
  after.forEach((c, i) => c.size.forEach((v, k) => assert.ok(v <= before[i].size[k] + 1e-9)));
  assert.deepEqual(fitToScan(before, []), before);
});

test('a notebook on a table gets its own box and does not lift the table', () => {
  const points: number[] = [], box = { id: 'table', name: 'table', type: 'box' as const, role: 'obstacle' as const, source: 'geometry-proposal' as const, enabled: true,
    position: [.22, .22, .3] as [number, number, number], size: [.44, .44, .6] as [number, number, number], quaternion: [1, 0, 0, 0] as [number, number, number, number] };
  for (let x = 0; x <= .4401; x += .015) for (let y = 0; y <= .4401; y += .015) points.push(x, y, x > .1 && x < .2 && y > .2 && y < .3 ? .495 : .46);
  const [table, ...things] = fitToScan([box], points);
  assert.ok(Math.abs(table.position[2] + table.size[2] / 2 - .46) < 1e-6);
  assert.equal(things.length, 1);
  assert.ok(Math.abs(things[0].position[0] - .15) < .01 && Math.abs(things[0].position[1] - .25) < .012 && things[0].size[0] <= .1 && Math.abs(things[0].size[2] - .035) < 1e-6);
});
