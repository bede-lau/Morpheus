import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { allowedCheck, allowedFit, estimatedWords, fitDistances, fixPlace, hiddenBox, isRoomId, measuredWell, offBy, rescaled, type Distance, type RoomObject } from './rooms';

for (const name of ['galley', 'reading-room']) test(`the browser finds the scale of the ${name} within half a percent and its check passes`, () => {
  const room = JSON.parse(readFileSync(`tests/fixtures/rooms/${name}.json`, 'utf8'));
  const scale = fitDistances(room.calibration.references)!;
  assert.ok(Math.abs(scale / room.truth.metresPerUnit - 1) < .005, String(scale));
  for (const r of room.calibration.references as Distance[]) assert.ok(Math.abs(offBy(r, scale)) < allowedFit(r.metres));
  assert.ok(Math.abs(offBy(room.calibration.check, scale)) < allowedCheck(room.calibration.check.metres));
  assert.ok(measuredWell(room.calibration.references, room.calibration.check, scale));
  assert.ok(!measuredWell(room.calibration.references, null, scale) && !measuredWell(room.calibration.references, { ...room.calibration.check, metres: room.calibration.check.metres * 1.05 }, scale));
});
test('no distance gives no scale, and a precise tape counts for more', () => {
  assert.equal(fitDistances([]), null);
  const d = (metres: number, sigmaM: number): Distance => ({ name: '', a: [0, 0, 0], b: [1, 0, 0], metres, sigmaM });
  assert.equal(fitDistances([d(2, .005), d(3, .005)]), 2.5);
  assert.ok(fitDistances([d(2, .001), d(3, .01)])! < 2.02);
});
test('measuring again moves an object with its surface but keeps its real size, and asks for another check', () => {
  const tin = { position: [1, 2, 1.05], dimensions: [.07, .07, .1], reviewed: true, replaces: { position: [1, 2, 1.05], size: [.1, .1, .1], surfaceZ: 1 } } as unknown as RoomObject;
  const [next] = rescaled([tin], 1.1);
  assert.deepEqual(next.dimensions, [.07, .07, .1]);
  assert.ok(Math.abs(next.position[2] - 1.15) < 1e-12 && Math.abs(next.replaces!.surfaceZ - 1.1) < 1e-12 && !next.reviewed);
});
test('hiding the original never cuts into the surface under it', () => {
  const box = hiddenBox({ position: [0, 0, 1], size: [.1, .1, .2], surfaceZ: .95 });
  assert.ok(Math.abs(box.position[2] - box.size[2] / 2 - .95) < 1e-12 && Math.abs(box.position[2] + box.size[2] / 2 - 1.11) < 1e-12);
});
test('problems lead to the page that fixes them, and estimates are named in plain words', () => {
  const p = { message: '', fix: '' };
  assert.match(fixPlace({ ...p, code: 'unknown_scale' }, 'room-0123456789ab').href, /view=builder&room=room-0123456789ab/);
  assert.match(fixPlace({ ...p, code: 'penetration', object: 'tin' }, 'room-0123456789ab').href, /view=objects/);
  assert.deepEqual(estimatedWords({ estimates: ['massKg', 'friction'] }), ['weight', 'grip']);
  assert.ok(isRoomId('room-0123456789ab') && !isRoomId('kitchen') && !isRoomId('room-0123456789ab/../x'));
});
