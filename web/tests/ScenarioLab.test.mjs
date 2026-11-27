import assert from 'node:assert/strict';
import test from 'node:test';
import { scenarios, validateFrame } from '../src/lab/scenarios.ts';

test('all six selectable scenarios contain protocol metadata without prerecorded timelines', () => {
  assert.deepEqual(scenarios.map(({ id }) => id), [
    'solo', 'learning', 'presence', 'cooperation', 'communication', 'modeling',
  ]);
  for (const scenario of scenarios) {
    assert.ok(scenario.control && scenario.measure);
    assert.equal('preview' in scenario, false);
    assert.equal('board' in scenario, false);
  }
});

const board = { walls: [[2, 2]], markers: [] };
const first = { sequence: 0, actors: { sender: [2, 1] }, label: 'Initial', detail: 'Start.' };

test('a blocked move is a frame, while invalid coordinates and out-of-order records are rejected', () => {
  const blocked = { ...first, sequence: 1, label: 'Move blocked' };
  assert.doesNotThrow(() => validateFrame(board, blocked, first));
  assert.throws(() => validateFrame(board, first, first), /order/);
  assert.throws(() => validateFrame(board, { ...blocked, actors: { sender: [2, 2] } }, first), /wall/);
  assert.throws(() => validateFrame(board, { ...blocked, actors: { sender: [4, 4] } }, first), /movement/);
});

test('simultaneous actors cannot swap cells without resolving a collision', () => {
  const firstPair = { ...first, actors: { sender: [2, 0], receiver: [2, 1] } };
  const overlap = { ...firstPair, sequence: 1, actors: { sender: [2, 1], receiver: [2, 1] } };
  const swap = { ...firstPair, sequence: 1, actors: { sender: [2, 1], receiver: [2, 0] } };
  assert.throws(() => validateFrame(board, overlap, firstPair), /same cell/);
  assert.throws(() => validateFrame(board, swap, firstPair), /swap/);
});
