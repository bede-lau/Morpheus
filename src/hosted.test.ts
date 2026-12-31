import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { discoveryLocation } from './discovery-player';
import { HOSTED, LOCAL_CHORE, LOCAL_VIEW_INFO, hostedBuild, type LocalView } from './hosted';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

test('hostedBuild marks only explicit hosted builds', () => {
  assert.equal(hostedBuild(undefined), false);
  assert.equal(hostedBuild({}), false);
  assert.equal(hostedBuild({ VITE_MORPHEUS_VERCEL: '1' }), true);
  assert.equal(hostedBuild({ VITE_MORPHEUS_HOSTED: '1' }), true);
  assert.equal(hostedBuild({ VITE_MORPHEUS_HOSTED: '0', VITE_MORPHEUS_VERCEL: '0' }), false);
  assert.equal(HOSTED, false, 'unmarked test build must keep local views enabled');
});

test('every local-only view has a handoff with a verified setup guide', () => {
  const kinds: LocalView[] = ['train', 'discover', 'vision', 'crossing'];
  for (const kind of kinds) {
    const info = LOCAL_VIEW_INFO[kind];
    assert.ok(info.title && info.blurb, kind);
    const match = /^https:\/\/github\.com\/bede-lau\/Morpheus\/blob\/main\/(docs\/[^#]+)$/.exec(info.guide);
    assert.ok(match, `${kind} guide must link a repo doc: ${info.guide}`);
    assert.ok(existsSync(join(root, match![1])), `${kind} guide target missing: ${match![1]}`);
  }
  assert.equal('so101' in LOCAL_VIEW_INFO, false);
  assert.equal(LOCAL_VIEW_INFO.vision.guide, LOCAL_VIEW_INFO.crossing.guide);
});

test('hosted Discover hands off the documented tabletop chore as an unsubmitted local draft', () => {
  const path = 'docs/DISCOVER_ROOM_CHORE.md';
  assert.equal(LOCAL_CHORE.guide, 'https://github.com/bede-lau/Morpheus/blob/main/' + path);
  const guide = readFileSync(join(root, path), 'utf8');
  const local = new URL(LOCAL_CHORE.url);
  assert.equal(local.origin, 'http://127.0.0.1:5197');
  assert.equal(local.pathname, '/');
  assert.deepEqual(discoveryLocation(local.search), { room: 'sequence-demo', run: undefined });
  assert.equal(local.searchParams.get('view'), 'discover');
  assert.equal(local.searchParams.get('task'), 'Pick up the blue mug, place it beside the sink, then bring the sponge to the table.');
  assert.ok(guide.includes('> ' + local.searchParams.get('task')));
  local.searchParams.delete('task');
  assert.ok(guide.includes(local.href));
  assert.match(LOCAL_VIEW_INFO.discover.blurb, /local G1 simulator/);
  assert.match(LOCAL_VIEW_INFO.discover.blurb, /Kitchen lacks the blue mug/);
});
