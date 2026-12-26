import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { HOSTED, LOCAL_VIEW_INFO, hostedBuild, type LocalView } from './hosted';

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
  const kinds: LocalView[] = ['train', 'so101', 'discover', 'vision', 'crossing'];
  for (const kind of kinds) {
    const info = LOCAL_VIEW_INFO[kind];
    assert.ok(info.title && info.blurb, kind);
    const match = /^https:\/\/github\.com\/bede-lau\/Morpheus\/blob\/main\/(docs\/[^#]+)$/.exec(info.guide);
    assert.ok(match, `${kind} guide must link a repo doc: ${info.guide}`);
    assert.ok(existsSync(join(root, match![1])), `${kind} guide target missing: ${match![1]}`);
  }
  assert.equal(LOCAL_VIEW_INFO.train.guide, LOCAL_VIEW_INFO.so101.guide);
  assert.equal(LOCAL_VIEW_INFO.vision.guide, LOCAL_VIEW_INFO.crossing.guide);
});
