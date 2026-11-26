import assert from 'node:assert/strict';
import test from 'node:test';
import { scenarios, validateFrame } from '../src/lab/scenarios.ts';

test('the six test designs ship with controlled, valid illustrative timelines', () => {
  assert.deepEqual(scenarios.map(({ id }) => id), [
    'solo', 'learning', 'presence', 'cooperation', 'communication', 'modeling',
  ]);
  for (const scenario of scenarios) {
    assert.equal(scenario.preview.kind, 'illustrative');
    assert.ok(scenario.control && scenario.measure);
    assert.ok(scenario.preview.frames.length >= 3);
    assert.ok(scenario.preview.frames.some(({ actors }, index) => index &&
      Object.entries(actors).some(([id, point]) =>
        point.join() !== scenario.preview.frames[index - 1].actors[id]?.join(),
      )),
    );
    let prior;
    for (const frame of scenario.preview.frames) {
      validateFrame(scenario.board, frame, prior);
      prior = frame;
    }
  }
});

test('a live or fixture frame cannot rewind the clock or move agents through walls', () => {
  const scenario = scenarios[0];
  const [first, second] = scenario.preview.frames;
  assert.throws(() => validateFrame(scenario.board, first, first), /order/);
  assert.throws(() => validateFrame(scenario.board, {
    ...second, actors: { sender: scenario.board.walls[0] },
  }, first), /wall/);
  assert.throws(() => validateFrame(scenario.board, {
    ...second, actors: { sender: [4, 4] },
  }, first), /movement/);
});

test('simultaneous actors cannot swap cells without resolving a collision', () => {
  const scenario = scenarios[2];
  const first = { ...scenario.preview.frames[0], actors: { sender: [2, 1], receiver: [2, 2] } };
  const overlap = { ...first, sequence: 1, actors: { sender: [2, 2], receiver: [2, 2] } };
  const swap = { ...first, sequence: 1, actors: { sender: [2, 2], receiver: [2, 1] } };
  assert.throws(() => validateFrame(scenario.board, overlap, first), /same cell/);
  assert.throws(() => validateFrame(scenario.board, swap, first), /swap/);
});
