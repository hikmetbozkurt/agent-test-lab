import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { sampleCommunication } from '../src/scene/communication/communication.ts';
import { advancePreview, createSyntheticEvents, initialPreview, previewClock } from '../src/scene/communication/previewState.ts';
import { nodeHighlights } from '../src/scene/production/activation.ts';

const directory = new URL('../public/assets/agent_01/', import.meta.url);
const load = (name) => readFileSync(new URL(name, directory));
const graph = JSON.parse(load('agent_01.graph.json'));
const manifest = JSON.parse(load('agent_01.manifest.json'));

test('the distributed files match the manifest and contain compressed, instanced frozen geometry', () => {
  for (const [file, record] of Object.entries(manifest.files)) {
    const data = load(file);
    assert.equal(data.length, record.bytes);
    assert.equal(createHash('sha256').update(data).digest('hex'), record.sha256);
  }
  const glb = load('agent_01.glb');
  assert.equal(glb.toString('ascii', 0, 4), 'glTF');
  assert.equal(glb.readUInt32LE(4), 2);
  const directory = JSON.parse(glb.subarray(20, 20 + glb.readUInt32LE(12)));
  assert.ok(directory.extensionsUsed.includes('EXT_mesh_gpu_instancing'));
  assert.ok(directory.extensionsUsed.includes('EXT_meshopt_compression'));
  assert.ok(directory.nodes.some((node) => node.name === graph.anchor.name));
  assert.equal(manifest.cleanSceneReimport.triangles, 152268);
  assert.equal(manifest.cleanSceneReimport.status, 'passed');
});

test('every production activation step follows a real visual edge and every logical binding resolves', () => {
  const pairs = new Set(graph.edges.map(([a, b]) => [a, b].sort((x, y) => x - y).join(':')));
  const within = (n) => Number.isInteger(n) && n >= 0 && n < graph.nodes.length;
  assert.equal(graph.nodes.length, 2475);
  assert.equal(graph.edges.length, 4647);
  assert.equal(pairs.size, graph.edges.length);
  assert.deepEqual(graph.nodes[graph.anchor.node].slice(1, 4), graph.anchor.position);
  for (const path of Object.values(graph.activationPaths)) {
    assert.equal(path.at(-1), graph.anchor.node);
    for (let i = 1; i < path.length; i++) {
      assert.ok(pairs.has([path[i - 1], path[i]].sort((x, y) => x - y).join(':')));
    }
  }
  assert.equal(new Set(graph.logicalNodes.map(([id]) => id)).size, 3144);
  assert.equal(new Set(graph.logicalEdges.map(([id]) => id)).size, 5273);
  for (const [, node] of graph.logicalNodes) assert.ok(within(node));
  for (const [, a, b, direct] of graph.logicalEdges) {
    assert.ok(within(a) && within(b));
    if (direct !== null) assert.deepEqual(graph.edges[direct].slice(0, 2).sort(), [a, b].sort());
  }
});

test('Agent 1 highlights send, receive and overlapping stages from the existing event sampler', () => {
  const phases = (mode, time) => nodeHighlights(
    sampleCommunication(createSyntheticEvents(mode, 0.16, 1.55), time).activations, graph, 'sender',
  );
  assert.deepEqual(new Set(phases('forward', 0.6).map((entry) => entry.stage)), new Set(['source']));
  assert.deepEqual(new Set(phases('reverse', 4.2).map((entry) => entry.stage)), new Set(['target']));
  const overlap = phases('both', 4.2);
  assert.deepEqual(new Set(overlap.map((entry) => entry.stage)), new Set(['source', 'target']));
  assert.ok(overlap.every(({ index, strength }) => graph.nodes[index] && strength > 0));
});

test('preview pause, backward seek, new run, and reset have deterministic frame states', () => {
  const clock = previewClock();
  const run = { ...initialPreview, revision: 1, events: createSyntheticEvents('both', 0.16, 1.55) };
  advancePreview(clock, run, 0);
  const seek = { ...run, seek: { revision: 1, seconds: 4.2 } };
  const overlapping = advancePreview(clock, seek, 0);
  assert.deepEqual(advancePreview(clock, seek, 0), overlapping);
  const earlier = { ...seek, seek: { revision: 2, seconds: 0.6 } };
  assert.notDeepEqual(advancePreview(clock, earlier, 0), overlapping);
  assert.deepEqual(advancePreview(clock, { ...run, revision: 2 }, 0.9), { activations: [], channels: [] });
  assert.deepEqual(advancePreview(clock, { ...initialPreview, revision: 3 }, 1), { activations: [], channels: [] });
});
