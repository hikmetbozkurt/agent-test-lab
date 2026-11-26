import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Vector3 } from 'three';
import { agents } from '../src/agents.ts';
import { heightRange, sampleAnatomy } from '../src/scene/head/anatomy.ts';
import { buildHeadGraph } from '../src/scene/head/headGraph.ts';

test('the lower skull joins the neck with shared positions and tangents', () => {
  const [seam] = heightRange('head');
  assert.equal(heightRange('neck')[1], seam);
  for (const angle of [0, 0.6, Math.PI / 2, Math.PI]) {
    const join = new Vector3(...sampleAnatomy('head', seam, angle));
    const neck = new Vector3(...sampleAnatomy('neck', seam, angle));
    assert.deepEqual(join, neck);
    const below = new Vector3(...sampleAnatomy('neck', seam - 0.001, angle));
    const above = new Vector3(...sampleAnatomy('head', seam + 0.001, angle));
    assert.ok(join.clone().sub(below).normalize().dot(above.sub(join).normalize()) > 0.999);
  }
});

test('facial relief defines the orbit, cheek, nasal profile and chin', () => {
  const depth = (height, angle) => sampleAnatomy('head', height, angle)[2];
  assert.ok(depth(2.42, 0.44) - depth(2.27, 0.44) > 0.13);
  assert.ok(depth(2.03, 0.61) - depth(2.27, 0.61) > 0.10);
  const nasalProjection = depth(2.11, 0) - depth(2.43, 0);
  assert.ok(nasalProjection > 0.20 && nasalProjection < 0.32);
  assert.ok(depth(2.13, 0) - depth(2.23, 0) > 0.12);
  assert.ok(depth(1.37, 0) - depth(1.18, 0) > 0.31);
  assert.ok(depth(2.35, Math.PI) < -1.1);
});

const edgeLength = ({ from, to }) => from.distanceTo(to);
const meanLength = (edges) => edges.reduce((sum, edge) => sum + edgeLength(edge), 0) / edges.length;

test('the graph layers use surface normals, distinct length scales and a connected neckline', () => {
  for (const agent of Object.values(agents)) {
    const graph = buildHeadGraph(agent.sculpture);
    assert.ok(graph.edges.length > 3000);
    assert.ok(graph.primary.length >= 220 && graph.primary.length <= 700);
    assert.ok(meanLength(graph.filaments) < meanLength(graph.edges) * 0.82);
    assert.ok(graph.edges.some(({ from, to }) => from.y < 1.13 && to.y > 1.13));
    for (const edge of [...graph.edges, ...graph.primary, ...graph.filaments]) {
      assert.ok(edgeLength(edge) > 0.0001 && edgeLength(edge) < 0.35);
      assert.ok(Number.isFinite(edge.light) && edge.light > 0);
      assert.ok(Math.abs(edge.fromNormal.length() - 1) < 1e-9);
      assert.ok(Math.abs(edge.toNormal.length() - 1) < 1e-9);
    }
    assert.ok(graph.primary.some(({ from, fromNormal }) => from.y > 3.35 && fromNormal.y > 0.8));
  }
});

test('receiver triangulation increases the number of closed local graph cells', () => {
  function triangleCount(edges) {
    const adjacency = new Map();
    for (const { from, to } of edges) {
      if (!adjacency.has(from)) adjacency.set(from, new Set());
      if (!adjacency.has(to)) adjacency.set(to, new Set());
      adjacency.get(from).add(to);
      adjacency.get(to).add(from);
    }
    return edges.reduce((sum, { from, to }) => sum + [...adjacency.get(from)]
      .filter((point) => adjacency.get(to).has(point)).length, 0) / 3;
  }

  const sender = buildHeadGraph(agents.sender.sculpture);
  const receiver = buildHeadGraph(agents.receiver.sculpture);
  assert.ok(meanLength(sender.edges) > meanLength(receiver.edges) * 1.3);
  assert.ok(triangleCount(receiver.edges) / receiver.edges.length > 0.35);
  assert.ok(triangleCount(sender.edges) / sender.edges.length < 0.2);
});

test('fragment placement is repeatable and stays restrained near structural regions', () => {
  const sender = buildHeadGraph(agents.sender.sculpture);
  const receiver = buildHeadGraph(agents.receiver.sculpture);
  assert.deepEqual(buildHeadGraph(agents.sender.sculpture).facets, sender.facets);
  assert.ok(receiver.facets.length > sender.facets.length);
  assert.ok(receiver.facets.some(({ offset }) => offset > 0.03));
  for (const { points: [a, b, c], offset } of receiver.facets) {
    assert.ok(offset > 0 && offset < 0.11);
    assert.ok(Math.min(a.y, b.y, c.y) > 0.35);
    assert.ok(new Vector3().subVectors(b, a).cross(new Vector3().subVectors(c, a)).length() > 1e-6);
    assert.ok(Math.max(a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)) < 0.12);
  }
});
