import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { sampleCommunication } from '../src/scene/communication/communication.ts';
import { createSyntheticEvents } from '../src/scene/communication/previewState.ts';
import { nodeHighlights } from '../src/scene/production/activation.ts';

const read = (agent, kind) => {
  const folder = agent === '02' ? 'agent_02_v3' : 'agent_01';
  return readFileSync(new URL(`../public/assets/${folder}/agent_${agent}.${kind}`, import.meta.url));
};

test('Agent 2 is independently packaged and each activation route walks its own connected graph', () => {
  const a = JSON.parse(read('01', 'graph.json'));
  const b = JSON.parse(read('02', 'graph.json'));
  const manifest = JSON.parse(read('02', 'manifest.json'));
  assert.equal(b.agentId, 'agent-2');
  assert.equal(manifest.cleanSceneReimport.status, 'passed');
  assert.equal(manifest.graph.nodes, b.nodes.length);
  assert.equal(manifest.graph.edges, b.edges.length);
  assert.deepEqual(b.logicalNodes, []);
  assert.deepEqual(b.logicalEdges, []);
  const existingIds = new Set(a.nodes.map(([id]) => id));
  assert.equal(new Set(b.nodes.map(([id]) => id)).size, b.nodes.length);
  assert.ok(b.nodes.every(([id]) => id.startsWith('a02:') && !existingIds.has(id)));
  assert.deepEqual(b.nodes[b.anchor.node].slice(1, 4), b.anchor.position);
  const key = (x, y) => x < y ? `${x}:${y}` : `${y}:${x}`;
  const pairs = new Set();
  const neighbors = Array.from({ length: b.nodes.length }, () => []);
  for (const [x, y] of b.edges) {
    assert.ok(b.nodes[x] && b.nodes[y] && x !== y && !pairs.has(key(x, y)));
    pairs.add(key(x, y));
    neighbors[x].push(y);
    neighbors[y].push(x);
  }
  const reached = new Set([b.anchor.node]);
  for (const visited of reached) for (const neighbor of neighbors[visited]) reached.add(neighbor);
  assert.equal(reached.size, b.nodes.length);
  assert.ok(neighbors.every((connected) => connected.length >= 2));
  for (const path of Object.values(b.activationPaths)) {
    assert.ok(path.length >= 4);
    assert.equal(path.at(-1), b.anchor.node);
    for (let index = 1; index < path.length; index++) assert.ok(pairs.has(key(path[index - 1], path[index])));
  }
  const mesh = read('02', 'glb');
  assert.equal(createHash('sha256').update(mesh).digest('hex'), manifest.files['agent_02.glb'].sha256);
  assert.notEqual(createHash('sha256').update(mesh).digest('hex'), createHash('sha256').update(read('01', 'glb')).digest('hex'));
  const header = JSON.parse(mesh.subarray(20, 20 + mesh.readUInt32LE(12)));
  assert.ok(header.extensionsUsed.includes('EXT_mesh_gpu_instancing'));
  assert.ok(header.extensionsUsed.includes('EXT_meshopt_compression'));
  assert.ok(header.nodes.some((node) => node.name === b.anchor.name));
});

test('Agent 2 preserves the approved scaffold and routes its own swept bands over existing edges', () => {
  const a = JSON.parse(read('01', 'graph.json'));
  const b = JSON.parse(read('02', 'graph.json'));
  const old = JSON.parse(readFileSync(new URL('../public/assets/agent_02_v2/agent_02.graph.json', import.meta.url)));
  assert.deepEqual(b.nodes.map((node) => node.slice(1, 4)), a.nodes.map((node) => node.slice(1, 4)));
  assert.deepEqual(b.edges, a.edges);
  assert.equal(b.anchor.name, old.anchor.name);
  assert.equal(b.nodes[b.anchor.node][0], old.nodes[old.anchor.node][0]);
  assert.equal(b.anchor.direction, 'bidirectional');
  const pairs = new Set(b.edges.map(([x, y]) => [Math.min(x, y), Math.max(x, y)].join(':')));
  for (const [label, path] of Object.entries(b.directionalBands)) {
    assert.ok(path.length >= 5);
    const sign = label.startsWith('left') ? -1 : 1;
    assert.ok(path.every((i) => b.nodes[i][1] * sign > 0));
    assert.ok(b.nodes[path.at(-1)][3] < b.nodes[path[0]][3]);
    for (let i = 1; i < path.length; i++) {
      assert.ok(pairs.has([Math.min(path[i - 1], path[i]), Math.max(path[i - 1], path[i])].join(':')));
    }
  }
  assert.equal(Object.keys(b.directionalBands).length, 6);
});

test('simultaneous fixtures activate both directions on both independent graphs', () => {
  const a = JSON.parse(read('01', 'graph.json'));
  const b = JSON.parse(read('02', 'graph.json'));
  const fixture = createSyntheticEvents('both', 0.16, 1.55);
  const transit = sampleCommunication(fixture, 2.5);
  assert.deepEqual(new Set(transit.channels.map((channel) => channel.sourceAgentId)), new Set(['sender', 'receiver']));
  const frame = sampleCommunication(fixture, 4.2);
  for (const [slot, graph] of [['sender', a], ['receiver', b]]) {
    const highlights = nodeHighlights(frame.activations, graph, slot);
    assert.deepEqual(new Set(highlights.map(({ stage }) => stage)), new Set(['source', 'target']));
    assert.ok(highlights.every(({ index }) => graph.nodes[index]));
  }
  const forward = sampleCommunication(createSyntheticEvents('forward', .16, 1.55), 4.2);
  assert.equal(nodeHighlights(forward.activations, a, 'sender').length, 0);
  assert.deepEqual(new Set(nodeHighlights(forward.activations, b, 'receiver').map(({ stage }) => stage)), new Set(['target']));
});
