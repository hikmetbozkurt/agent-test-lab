import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { sampleCommunication } from '../src/scene/communication/communication.ts';
import { parseResearchReplay } from '../src/replay/parseReplay.ts';

const load = (name) => JSON.parse(readFileSync(new URL('../public/' + name, import.meta.url)));
const source = () => load('research/har-replay.json');

test('recorded HAR replay validates against both production graph anchors and the existing event sampler', () => {
  const replay = parseResearchReplay(source());
  assert.equal(replay.provenance.kind, 'recorded');
  assert.equal(replay.metrics.episodes, 5900);
  assert.equal(new Set(replay.episodes.map((episode) => episode.outcome)).size, 2);
  assert.equal(new Set(replay.episodes.map((episode) => episode.event.sourceAgentId)).size, 2);
  for (const [slot, number] of [['sender', '01'], ['receiver', '02']]) {
    const assetFolder = number === '02' ? 'agent_02_v3' : 'agent_01';
    const graph = load(`assets/${assetFolder}/agent_${number}.graph.json`);
    assert.deepEqual(replay.anchors[slot], { name: graph.anchor.name, nodeId: graph.nodes[graph.anchor.node][0] });
  }
  for (const { event } of replay.episodes) {
    assert.equal(sampleCommunication([event], .45).activations[0].agentId, event.sourceAgentId);
    assert.equal(sampleCommunication([event], 2).channels[0].targetAgentId, event.targetAgentId);
    assert.equal(sampleCommunication([event], 3.55).activations[0].agentId, event.targetAgentId);
    assert.equal(sampleCommunication([event], 0).channels.length, 0);
  }
});

test('invalid tokens, provenance, role IDs and outcomes are rejected', () => {
  for (const corrupt of [
    (data) => { data.episodes[0].event.tokenIds[0] = 99; },
    (data) => { data.provenance.kind = 'illustrative'; },
    (data) => { data.episodes[0].event.targetAgentId = data.episodes[0].event.sourceAgentId; },
    (data) => { data.episodes[0].outcome = 'guess'; },
  ]) {
    const data = source();
    corrupt(data);
    assert.throws(() => parseResearchReplay(data));
  }
});
