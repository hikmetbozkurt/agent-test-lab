import assert from 'node:assert/strict';
import test from 'node:test';
import { initialRuleRun, ruleRunReducer } from '../src/lab/scriptedLifecycle.ts';
import { readScriptedRun, RuleDataTimeout, waitForRuleData } from '../src/lab/scriptedStream.ts';

test('stop retains accepted frames and rejects events from the stopped request', () => {
  const run = ruleRunReducer(initialRuleRun, { type: 'start', request: 1 });
  const frame = { sequence: 0, status: 'running' };
  const running = ruleRunReducer(run, { type: 'frame', request: 1, frame });
  const stopped = ruleRunReducer(running, { type: 'stop' });
  assert.equal(stopped.phase, 'stopped');
  assert.deepEqual(stopped.frames, [frame]);
  assert.equal(ruleRunReducer(stopped, { type: 'end', request: 1 }), stopped);
  assert.equal(ruleRunReducer(stopped, { type: 'frame', request: 1, frame: { sequence: 1 } }), stopped);
});

test('reset clears frames and ignores late data even after another request begins', () => {
  const first = ruleRunReducer(initialRuleRun, { type: 'start', request: 1 });
  const cleared = ruleRunReducer(first, { type: 'reset' });
  assert.deepEqual(cleared, initialRuleRun);
  const second = ruleRunReducer(cleared, { type: 'start', request: 2 });
  assert.equal(ruleRunReducer(second, { type: 'error', request: 1, message: 'old' }), second);
  const failed = ruleRunReducer(second, { type: 'error', request: 2, message: 'unavailable' });
  assert.equal(failed.phase, 'error');
  assert.equal(failed.error, 'unavailable');
  assert.equal(ruleRunReducer(failed, { type: 'start', request: 3 }).error, undefined);
});

test('transport timeout and a completed scenario timeout have distinct lifecycle states', () => {
  const run = ruleRunReducer(initialRuleRun, { type: 'start', request: 4 });
  const transportTimeout = ruleRunReducer(run, { type: 'timeout', request: 4 });
  assert.equal(transportTimeout.phase, 'timed-out');
  const frame = { sequence: 0, status: 'timeout' };
  const arrived = ruleRunReducer(run, { type: 'frame', request: 4, frame });
  const completed = ruleRunReducer(arrived, { type: 'end', request: 4 });
  assert.equal(completed.phase, 'complete');
  assert.equal(completed.frames.at(-1).status, 'timeout');
});

test('an unresponsive request times out and explicit cancellation keeps its reason', async () => {
  const controller = new AbortController();
  const pending = new Promise(() => {});
  await assert.rejects(waitForRuleData(pending, { signal: controller.signal, timeoutMs: 15 }), RuleDataTimeout);
  const external = waitForRuleData(pending, { signal: controller.signal, timeoutMs: 500 });
  controller.abort();
  await assert.rejects(external, { name: 'AbortError' });
});

test('a stream that stalls after the header expires and cancels its reader', async () => {
  const header = {
    type: 'start', version: 1, source: 'scripted', scenario: 'solo', case: 'detour',
    condition: 'scripted', manifest: 'a'.repeat(64), board: { walls: [], markers: [] },
    cases: [{ id: 'detour', label: 'Detour' }],
  };
  let cancelled = false;
  const response = new Response(new ReadableStream({
    start: controller => controller.enqueue(new TextEncoder().encode(JSON.stringify(header) + '\n')),
    cancel: () => { cancelled = true; },
  }), { headers: { 'Content-Type': 'application/x-ndjson' } });
  const events = [];
  await assert.rejects(readScriptedRun(response, 'solo', 'detour', event => { events.push(event); }, {
    signal: new AbortController().signal, timeoutMs: 20,
  }), RuleDataTimeout);
  assert.equal(cancelled, true);
  assert.deepEqual(events, [header]);
});
