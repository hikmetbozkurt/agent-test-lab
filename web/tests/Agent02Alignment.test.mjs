import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const asset = (path) => readFileSync(new URL('../public/assets/' + path, import.meta.url));
const graph = (version) => JSON.parse(asset(`${version}/agent_02.graph.json`));

test('the aligned Agent 2 is mirrored, connected and has no free endpoints', () => {
  const current = graph('agent_02_v2');
  const points = new Set(current.nodes.map(([, x, y, z]) => `${x},${y},${z}`));
  for (const [, x, y, z] of current.nodes) assert.ok(points.has(`${-x},${y},${z}`), `Unpaired point ${x},${y},${z}`);
  const adjacency = current.nodes.map(() => []);
  for (const [a, b] of current.edges) {
    adjacency[a].push(b);
    adjacency[b].push(a);
  }
  assert.ok(adjacency.every((edges) => edges.length >= 2));
  const reached = new Set([current.anchor.node]);
  for (const vertex of reached) for (const other of adjacency[vertex]) reached.add(other);
  assert.equal(reached.size, current.nodes.length);
});

test('the previous Agent 2 and recorded anchor remain compatible with the new asset', () => {
  const old = graph('agent_02');
  const current = graph('agent_02_v2');
  assert.equal(old.version, 'a02.1');
  assert.equal(current.version, 'a02.2');
  assert.equal(current.anchor.name, old.anchor.name);
  assert.equal(current.nodes[current.anchor.node][0], old.nodes[old.anchor.node][0]);
  assert.deepEqual(current.coordinateSystem, old.coordinateSystem);
  const low = (g) => Math.max(...g.nodes.filter(([, , y]) => y < .018).map(([, x]) => Math.abs(x)));
  assert.ok(low(current) > low(old) + .004);
  const meta = JSON.parse(asset('agent_02_v2/agent_02.manifest.json'));
  assert.equal(meta.cleanSceneReimport.status, 'passed');
  assert.equal(meta.alignment.looseEndpoints, 0);
});
