import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { brainNetwork, brainTokenBranch, createBrainSignal, sampleBrainSignal } from '../src/scene/production/brainSignal.ts';
import { sampleCommunication } from '../src/scene/communication/communication.ts';
import { advancePreview, createSyntheticEvents, initialPreview, previewClock } from '../src/scene/communication/previewState.ts';

const data = (file) => readFileSync(new URL(file, import.meta.url));
const hasLight = (output) => output.traces.some((value) => value > 0);
const event = { id: 'record-fixture', timestamp: 0, duration: 4, sourceAgentId: 'sender',
  targetAgentId: 'receiver', tokenIds: [1, 4, 2] };
const sample = (events, time, slot, output = createBrainSignal()) => {
  sampleBrainSignal(sampleCommunication(events, time).activations, slot, output, true);
  return output;
};

test('the interior route configuration matches the shipped anatomy and connects all five hubs', () => {
  const glb = data('../public/assets/brain/brain.glb');
  assert.equal(brainNetwork.sourceSha256, createHash('sha256').update(glb).digest('hex'));
  assert.equal(brainNetwork.hubs.length, 5);
  assert.equal(brainNetwork.nodes.length, 35);
  assert.equal(brainNetwork.edges.length, 55);
  const reachable = new Set([brainNetwork.hubs[0].node]);
  for (const next of reachable) {
    for (const [a, b, points] of brainNetwork.edges) {
      assert.deepEqual(points[0], brainNetwork.nodes[a]);
      assert.deepEqual(points.at(-1), brainNetwork.nodes[b]);
      if (a === next) reachable.add(b);
      if (b === next) reachable.add(a);
    }
  }
  assert.equal(reachable.size, brainNetwork.nodes.length);
});

test('token identity and sequence order produce different deterministic route and pulse states', () => {
  assert.equal(new Set(Array.from({ length: 8 }, (_, token) => brainTokenBranch(token, 0))).size, 8);
  assert.notEqual(brainTokenBranch(1, 0), brainTokenBranch(1, 1));
  const normal = sample([event], .57, 'sender');
  assert.ok(hasLight(normal));
  assert.deepEqual(normal, sample([event], .57, 'sender'));
  assert.notDeepEqual(normal.traces, sample([{ ...event, tokenIds: [2, 4, 1] }], .57, 'sender').traces);
  assert.notDeepEqual(normal.traces, sample([{ ...event, tokenIds: [1, 5, 2] }], .57, 'sender').traces);
  assert.notDeepEqual(normal.traces, sample([event], .7, 'sender').traces);
  assert.notDeepEqual(normal.traces, sample([event], 3.37, 'receiver').traces);
});

test('seek, pause, resume and reset overwrite a previously active network state', () => {
  const clock = previewClock();
  const events = createSyntheticEvents('forward', .16, 1.55);
  const run = { ...initialPreview, revision: 1, events, seek: { revision: 1, seconds: 0.65 } };
  const out = createBrainSignal();
  sampleBrainSignal(advancePreview(clock, run, 0).activations, 'sender', out, true);
  const paused = structuredClone(out);
  assert.ok(hasLight(paused));
  sampleBrainSignal(advancePreview(clock, run, 0).activations, 'sender', out, true);
  assert.deepEqual(out, paused);
  sampleBrainSignal(advancePreview(clock, run, .15).activations, 'sender', out, true);
  assert.notDeepEqual(out.traces, paused.traces);
  const later = { ...run, seek: { revision: 2, seconds: 4.2 } };
  sampleBrainSignal(advancePreview(clock, later, 0).activations, 'sender', out, true);
  assert.ok(!hasLight(out));
  const rewound = { ...run, seek: { revision: 3, seconds: .65 } };
  sampleBrainSignal(advancePreview(clock, rewound, 0).activations, 'sender', out, true);
  assert.deepEqual(out, paused);
  sampleBrainSignal(advancePreview(clock, { ...initialPreview, revision: 2 }, 0).activations, 'sender', out, true);
  assert.deepEqual(out, createBrainSignal());
});

test('direction changes, concurrent stages and authentic HAR tokens use each agent’s own buffers', () => {
  const reverse = { ...event, id: 'reverse', sourceAgentId: 'receiver', targetAgentId: 'sender' };
  assert.ok(!hasLight(sample([reverse], .57, 'sender')));
  assert.ok(hasLight(sample([reverse], .57, 'receiver')));
  assert.ok(hasLight(sample([reverse], 3.37, 'sender')));
  assert.ok(!hasLight(sample([reverse], 3.37, 'receiver')));

  const combined = createSyntheticEvents('both', .16, 1.55);
  for (const slot of ['sender', 'receiver']) {
    const overlap = sample(combined, 4.2, slot);
    assert.ok(hasLight(overlap));
    assert.match(overlap.pattern, /\/source\//);
    assert.match(overlap.pattern, /\/target\//);
  }
  const recorded = JSON.parse(data('../public/research/har-replay.json')).episodes[0].event;
  assert.deepEqual(recorded.tokenIds, [1, 4, 2]);
  assert.match(sample([recorded], .95, recorded.sourceAgentId).pattern, /\/source\/1\.4\.2;/);
});
