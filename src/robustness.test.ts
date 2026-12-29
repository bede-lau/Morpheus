import assert from 'node:assert/strict';
import { test } from 'node:test';
import { defaultAssetIds, destinationsAfterRemove } from './robustness';

test('removing a destination reassigns each task to a surviving surface of its kind', () => {
  const surfaces = [
    { id: 'counter_2', kind: 'counter' },
    { id: 'sink_1', kind: 'sink' },
    { id: 'table_1', kind: 'table' },
  ];
  const next = destinationsAfterRemove(
    { bowl: 'sink_1', cup: 'table_1', plate: 'counter_1' },
    surfaces,
    'counter_1',
  );
  assert.equal(next.plate, 'counter_2');
  assert.equal(next.bowl, 'sink_1');
  assert.equal(next.cup, 'table_1');
});

test('removing the last surface of a kind clears that destination', () => {
  const next = destinationsAfterRemove(
    { bowl: 'sink_1', cup: 'table_1', plate: 'counter_1' },
    [{ id: 'table_1', kind: 'table' }],
    'sink_1',
  );
  assert.equal(next.bowl, null);
  assert.equal(next.cup, 'table_1');
  assert.equal(next.plate, 'counter_1');
});

test('default asset selection matches the backend bowl/cup/plate/mug/spoon pool', () => {
  const ids = defaultAssetIds([
    { id: 'bowl-a', category: 'bowl' },
    { id: 'book', category: 'book' },
    { id: 'spoon-a', category: 'spoon' },
    { id: 'mug-a', category: 'mug' },
  ]);
  assert.deepEqual(ids, ['bowl-a', 'spoon-a', 'mug-a']);
  assert.ok(!ids.includes('book'));
});
