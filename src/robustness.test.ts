import assert from 'node:assert/strict';
import { test } from 'node:test';
import { canImportReplay, defaultAssetIds, destinationsAfterRemove, restoreAssetSelection } from './robustness';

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

test('restoring config drops unavailable asset IDs and reports missing task coverage', () => {
  const assets = [
    { id: 'bowl-a', category: 'bowl' },
    { id: 'cup-a', category: 'cup' },
  ];
  const restored = restoreAssetSelection(
    ['bowl-a', 'gone-plate', 'cup-a'],
    assets,
    ['bowl', 'cup', 'plate'],
  );
  assert.deepEqual(restored.assetIds, ['bowl-a', 'cup-a']);
  assert.deepEqual(restored.removed, ['gone-plate']);
  assert.deepEqual(restored.missingTasks, ['plate']);
});

test('restoring config falls back to defaults when every saved ID is gone', () => {
  const assets = [
    { id: 'bowl-a', category: 'bowl' },
    { id: 'book', category: 'book' },
    { id: 'spoon-a', category: 'spoon' },
  ];
  const restored = restoreAssetSelection(['retired'], assets, ['bowl']);
  assert.deepEqual(restored.assetIds, ['bowl-a', 'spoon-a']);
  assert.deepEqual(restored.removed, ['retired']);
  assert.deepEqual(restored.missingTasks, []);
});

test('import replay stays blocked while Robustness owns the scene', () => {
  assert.equal(canImportReplay(true), false);
  assert.equal(canImportReplay(false), true);
});
