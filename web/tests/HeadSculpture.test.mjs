import assert from 'node:assert/strict';
import { test } from 'node:test';
import { InstancedMesh, LineSegments } from 'three';
import { sampleAnatomy } from '../src/scene/head/anatomy.ts';
import { buildHeadGraph } from '../src/scene/head/headGraph.ts';
import { HeadSculpture } from '../src/scene/head/HeadSculpture.ts';
import { agents } from '../src/agents.ts';

test('shared anatomy has a projecting nose, rounded cranium and tapered neck', () => {
  const tip = sampleAnatomy('head', 2.02, 0);
  assert.ok(tip[2] > sampleAnatomy('head', 2.22, 0)[2]);
  assert.ok(tip[2] > sampleAnatomy('head', 2.02, 0.55)[2]);
  assert.ok(sampleAnatomy('head', 2.66, Math.PI / 2)[0] > sampleAnatomy('neck', 0.4, Math.PI / 2)[0]);
  assert.ok(sampleAnatomy('head', 3.44, Math.PI / 2)[0] < 0.10);
});

test('deterministic profiles produce distinct connectivity on the same anatomical surface', () => {
  const sender = buildHeadGraph(agents.sender.sculpture);
  const receiver = buildHeadGraph(agents.receiver.sculpture);
  assert.deepEqual(buildHeadGraph(agents.sender.sculpture), sender);
  assert.ok(sender.edges.length > 3000);
  assert.ok(receiver.edges.length > sender.edges.length);
  assert.ok(receiver.facets.some(({ offset }) => offset > 0.03));
  const averageLength = ({ edges }) => edges.reduce((sum, edge) => sum + edge.from.distanceTo(edge.to), 0) / edges.length;
  assert.ok(averageLength(sender) > averageLength(receiver));
});

test('sculpture uses batched lines and nodes and disposes owned geometry once', () => {
  const head = new HeadSculpture(agents.sender.sculpture);
  const lines = head.root.getObjectByName('anatomical-lattice');
  assert.ok(lines instanceof LineSegments);
  assert.ok(head.root.getObjectByName('connection-nodes') instanceof InstancedMesh);
  const origin = head.root.position.clone();
  head.animate(2, false);
  assert.deepEqual(head.root.position, origin);
  let disposals = 0;
  lines.geometry.addEventListener('dispose', () => disposals++);
  head.dispose();
  head.dispose();
  assert.equal(disposals, 1);
});
