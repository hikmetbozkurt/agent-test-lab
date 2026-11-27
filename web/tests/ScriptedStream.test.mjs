import assert from 'node:assert/strict';
import test from 'node:test';
import { readScriptedRun } from '../src/lab/scriptedStream.ts';

const header = {
  type: 'start', version: 1, source: 'scripted', scenario: 'solo', case: 'detour',
  condition: 'scripted', manifest: 'a'.repeat(64), board: { walls: [], markers: [] },
  cases: [{ id: 'detour', label: 'Detour' }],
};
const first = {
  type: 'frame', frame: {
    sequence: 0, actors: { sender: [2, 0] }, label: 'Start', detail: 'Position',
    status: 'running', score: { value: 0, unit: 'reward' },
  },
};
const last = {
  type: 'frame', frame: {
    sequence: 1, actors: { sender: [2, 1] }, label: 'Goal', detail: 'Reached',
    status: 'success', score: { value: 1, unit: 'reward' },
  },
};
const end = { type: 'end', count: 2 };

function response(items) {
  const text = items.map(item => JSON.stringify(item) + '\n').join('');
  return new Response(new ReadableStream({
    start(controller) {
      const encode = new TextEncoder();
      for (let i = 0; i < text.length; i += 17) controller.enqueue(encode.encode(text.slice(i, i + 17)));
      controller.close();
    },
  }), { headers: { 'Content-Type': 'application/x-ndjson' } });
}

test('score and movement arrive together within each ordered frame', async () => {
  const events = [];
  await readScriptedRun(response([header, first, last, end]), 'solo', 'detour', item => events.push(item));
  assert.deepEqual(events, [header, first, last, end]);
});

test('truncated, wrong-case, and invalid movement streams are rejected', async () => {
  await assert.rejects(readScriptedRun(response([header, first]), 'solo', undefined, () => {}), /incomplete/i);
  await assert.rejects(readScriptedRun(response([header, first, last, end]), 'solo', 'timeout', () => {}), /header/i);
  const jump = { ...last, frame: { ...last.frame, actors: { sender: [4, 4] } } };
  await assert.rejects(readScriptedRun(response([header, first, jump, end]), 'solo', undefined, () => {}), /movement/i);
});

test('a buffered stream waits for each frame consumer before publishing the next record', async () => {
  let release;
  const blocked = new Promise(resolve => { release = resolve; });
  let firstPublished;
  const started = new Promise(resolve => { firstPublished = resolve; });
  const events = [];
  const run = readScriptedRun(response([header, first, last, end]), 'solo', 'detour', async item => {
    events.push(item.type === 'frame' ? item.frame.sequence : item.type);
    if (item.type === 'frame' && item.frame.sequence === 0) {
      firstPublished();
      await blocked;
    }
  });
  await started;
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(events, ['start', 0]);
  } finally {
    release();
    await run;
  }
  assert.deepEqual(events, ['start', 0, 1, 'end']);
});

test('a terminal outcome requires an explicit reset before another episode', async () => {
  const reopened = { ...first, frame: { ...first.frame, sequence: 2 } };
  const finishedAgain = { ...last, frame: { ...last.frame, sequence: 3 } };
  await assert.rejects(
    readScriptedRun(response([header, first, last, reopened, finishedAgain, { type: 'end', count: 4 }]),
      'solo', 'detour', () => {}), /reset/i,
  );
  const reset = { ...reopened, frame: { ...reopened.frame, reset: true } };
  await readScriptedRun(response([header, first, last, reset, finishedAgain, { type: 'end', count: 4 }]),
    'solo', 'detour', () => {});
});


test('live playback requires actual policy provenance and preserves a blocked decision', async () => {
  const live = { ...header, source: 'live-policy', policy: 'Random navigation baseline', seed: 17 };
  const blocked = { ...first, frame: { ...first.frame, sequence: 1, label: 'Move blocked' } };
  const finish = { ...last, frame: { ...last.frame, sequence: 2 } };
  const events = [];
  await readScriptedRun(response([live, first, blocked, finish, { ...end, count: 3 }]),
    'solo', 'detour', event => events.push(event), undefined, true);
  assert.equal(events[2].frame.label, 'Move blocked');
  assert.deepEqual(events[2].frame.actors, events[1].frame.actors);
  await assert.rejects(readScriptedRun(response([header, first, last, end]),
    'solo', 'detour', () => {}, undefined, true), /live policy/i);
});


test('agent identity and paired head provenance are attached to the matching live case', async () => {
  const solo = { ...header, source: 'inference-generated', checkpoint: 'b'.repeat(64), seed: 18,
    policy: 'Agent 2', map: 'solo-evaluation-02', agentId: 2, case: 'agent-2-live',
    cases: [{ id: 'agent-2-live', label: 'Agent 2' }] };
  const pair = { ...header, source: 'inference-generated', checkpoint: 'c'.repeat(64), seed: 17,
    policy: 'Agent 1 + Agent 2', trainingSeed: 41, scenario: 'communication', case: 'agent-pair-erased',
    cases: [{ id: 'agent-pair-erased', label: 'Erased channel' }] };
  for (const record of [solo, pair]) {
    const events = [];
    await readScriptedRun(response([record, first, last, end]), record.scenario, record.case,
      event => events.push(event), undefined, true);
    assert.deepEqual(events[0], record);
  }
  await assert.rejects(readScriptedRun(response([{ ...solo, agentId: 1 }, first, last, end]),
    'solo', solo.case, () => {}), /header/i);
  await assert.rejects(readScriptedRun(response([{ ...pair, trainingSeed: undefined }, first, last, end]),
    pair.scenario, pair.case, () => {}), /header/i);
});
