import type { AgentRole } from '../agents';

export const boardSize = 5;
export type Cell = readonly [row: number, column: number];
export type ActorPositions = Readonly<Partial<Record<AgentRole, Cell>>>;

export interface Marker {
  cell: Cell;
  label: string;
  kind: 'goal' | 'input' | 'prediction';
}

export interface ScenarioBoard {
  walls: readonly Cell[];
  markers: readonly Marker[];
}

export interface ScenarioFrame {
  sequence: number;
  actors: ActorPositions;
  label: string;
  detail: string;
  reset?: boolean;
  token?: { from: AgentRole; text: string };
  predictions?: readonly Marker[];
}

interface Scenario {
  id: string;
  title: string;
  objective: string;
  control: string;
  measure: string;
  board: ScenarioBoard;
  preview: { kind: 'illustrative'; frames: readonly ScenarioFrame[] };
}

export function cellKey([row, column]: Cell): string {
  return `${row},${column}`;
}

function onBoard(cell: Cell): boolean {
  return cell.length === 2 && cell.every((value) => Number.isInteger(value) && value >= 0 && value < boardSize);
}

export function validateFrame(board: ScenarioBoard, frame: ScenarioFrame, previous?: ScenarioFrame): void {
  if (frame.sequence !== (previous ? previous.sequence + 1 : 0)) throw new Error('Invalid frame order');
  const positions = Object.entries(frame.actors);
  if (!frame.actors.sender || positions.some(([role]) => role !== 'sender' && role !== 'receiver')) {
    throw new Error('Invalid actor roles');
  }
  if (previous && Boolean(frame.actors.receiver) !== Boolean(previous.actors.receiver)) {
    throw new Error('Actor roles changed within a run');
  }
  if (new Set(positions.map(([, cell]) => cellKey(cell))).size !== positions.length) {
    throw new Error('Two actors occupy the same cell');
  }
  for (const [role, cell] of positions) {
    if (!onBoard(cell)) throw new Error('Actor is outside the board');
    if (board.walls.some((wall) => cellKey(wall) === cellKey(cell))) throw new Error('Actor is inside a wall');
    const prior = previous?.actors[role as AgentRole];
    if (prior && !frame.reset && Math.abs(prior[0] - cell[0]) + Math.abs(prior[1] - cell[1]) > 1) {
      throw new Error('Invalid movement between frames');
    }
  }
  if (previous && !frame.reset && frame.actors.receiver && previous.actors.sender &&
    previous.actors.receiver && cellKey(frame.actors.sender) === cellKey(previous.actors.receiver) &&
    cellKey(frame.actors.receiver) === cellKey(previous.actors.sender)) {
    throw new Error('Actors cannot swap cells in one turn');
  }
  if (frame.token && (!frame.actors.receiver || !frame.actors[frame.token.from] || !frame.token.text.trim())) {
    throw new Error('Invalid communication event');
  }
  if ([...board.markers, ...(frame.predictions ?? [])].some(({ cell }) => !onBoard(cell))) {
    throw new Error('Marker is outside the board');
  }
}

function scenario(
  metadata: Omit<Scenario, 'preview'>,
  example: readonly Omit<ScenarioFrame, 'sequence'>[],
): Scenario {
  const frames = example.map((frame, sequence) => ({ ...frame, sequence }));
  frames.forEach((frame, i) => validateFrame(metadata.board, frame, frames[i - 1]));
  return { ...metadata, preview: { kind: 'illustrative', frames } };
}

export const scenarios: readonly Scenario[] = [
  scenario({
    id: 'solo',
    title: 'Solo problem solving',
    objective: 'Can one agent reach a goal around a barrier?',
    control: 'Compare the frozen policy with uniform random and shortest-path policies on the same held-out maps.',
    measure: 'Goal reached within 12 moves, path length, blocked moves and timeout rate.',
    board: { walls: [[2, 2]], markers: [{ cell: [2, 3], label: 'Goal', kind: 'goal' }] },
  }, [
    { actors: { sender: [2, 1] }, label: 'Start', detail: 'Agent 1 sees its position, the wall and the goal.' },
    { actors: { sender: [2, 1] }, label: 'Blocked move', detail: 'The east move meets a wall. The position stays fixed and the move counts.' },
    { actors: { sender: [1, 1] }, label: 'Detour', detail: 'The agent moves north to go around the wall.' },
    { actors: { sender: [1, 2] }, label: 'Move east', detail: 'The route passes above the wall.' },
    { actors: { sender: [1, 3] }, label: 'Approach', detail: 'The cell south of the agent is the goal.' },
    { actors: { sender: [2, 3] }, label: 'Goal reached', detail: 'Entering the goal ends the episode.' },
  ]),
  scenario({
    id: 'learning',
    title: 'Trial-and-error learning',
    objective: 'Does task feedback improve performance on unseen layouts?',
    control: 'Start from matched seeds. Compare task-feedback training with a frozen policy and a shuffled-feedback control on the same fixed evaluation set.',
    measure: 'Held-out success by experience budget, blocked moves, steps to goal and variation across independent seeds.',
    board: { walls: [[2, 2]], markers: [{ cell: [1, 2], label: 'Goal', kind: 'goal' }] },
  }, [
    { actors: { sender: [2, 1] }, label: 'Attempt 1 excerpt', detail: 'Each attempt starts with fresh episode memory.' },
    { actors: { sender: [2, 1] }, label: 'Collision feedback', detail: 'The first action is blocked and the environment supplies the step penalty.' },
    { actors: { sender: [2, 1] }, reset: true, label: 'Attempt 2', detail: 'The preview skips the remaining turns of the first attempt, then resets the layout.' },
    { actors: { sender: [1, 1] }, label: 'Alternative move', detail: 'The agent tries a different direction.' },
    { actors: { sender: [1, 2] }, label: 'Goal reached', detail: 'A real learning claim depends on repeated held-out evaluation.' },
  ]),
  scenario({
    id: 'presence',
    title: 'Detecting another agent',
    objective: 'Can an agent detect a partner that responds to its behavior?',
    control: 'Randomize responsive partner, yoked replay of matched motion, and inert actor. Hold appearance and marginal movement statistics fixed where applicable.',
    measure: 'Balanced accuracy and false alarms on the responsive-partner judgment after a bounded action probe.',
    board: { walls: [[1, 2], [3, 2]], markers: [{ cell: [2, 1], label: 'Probe cell', kind: 'input' }] },
  }, [
    { actors: { sender: [2, 0], receiver: [2, 4] }, label: 'Initial observation', detail: 'Agent 1 sees motion and positions. The condition label is hidden.' },
    { actors: { sender: [2, 1], receiver: [2, 4] }, label: 'Action probe', detail: 'Agent 1 chooses a probe move.' },
    { actors: { sender: [2, 1], receiver: [2, 3] }, label: 'Candidate response', detail: 'The other actor moves after the probe.' },
    { actors: { sender: [2, 1], receiver: [2, 3] }, label: 'Judgment', detail: 'The result is scored against the hidden condition across many trials.' },
  ]),
  scenario({
    id: 'cooperation',
    title: 'Cooperation and division of work',
    objective: 'Can two agents complete complementary roles under a shared deadline?',
    control: 'Compare the coordinated pair with a solo policy and independently acting pairs at the same per-agent action budget.',
    measure: 'Joint completion, duplicate assignments, completion time and success after swapping roles.',
    board: { walls: [[2, 2]], markers: [
      { cell: [1, 1], label: 'Pad A', kind: 'goal' }, { cell: [3, 3], label: 'Pad B', kind: 'goal' },
    ] },
  }, [
    { actors: { sender: [1, 0], receiver: [3, 4] }, label: 'Shared objective', detail: 'The goal requires both distinct pads to be occupied in the same round.' },
    { actors: { sender: [1, 1], receiver: [3, 4] }, label: 'First assignment', detail: 'Agent 1 occupies Pad A. The team waits for the complementary role.' },
    { actors: { sender: [1, 1], receiver: [3, 3] }, label: 'Joint success', detail: 'Both pads are occupied before the deadline.' },
  ]),
  scenario({
    id: 'communication',
    title: 'Learned communication',
    objective: 'Does a bounded message help a partner choose the correct target?',
    control: 'Run the same frozen pair with clean, erased and shuffled messages. Include an independently trained no-message pair and a fixed-code reference.',
    measure: 'Paired success differences, payload bits, interventions on the received message and held-out partner performance.',
    board: { walls: [[1, 2], [3, 2]], markers: [
      { cell: [2, 3], label: 'Choice A', kind: 'goal' }, { cell: [3, 4], label: 'Choice B', kind: 'goal' },
    ] },
  }, [
    { actors: { sender: [2, 0], receiver: [2, 4] }, label: 'Complementary views', detail: 'Agent 1 sees the private target cue. Agent 2 sees its available choices.' },
    { actors: { sender: [2, 0], receiver: [2, 4] }, token: { from: 'sender', text: 'T1' }, label: 'Message delivered', detail: 'One bounded symbol reaches Agent 2 before commitment.' },
    { actors: { sender: [2, 0], receiver: [2, 3] }, label: 'Choice made', detail: 'Agent 2 commits to Choice A. Matched ablations would test whether the message changed this choice.' },
  ]),
  scenario({
    id: 'modeling',
    title: 'Self and partner modeling',
    objective: 'Can an agent predict its own and a partner’s action outcomes after their capabilities change?',
    control: 'Freeze predictions before each action. Compare with a last-position predictor and a policy without access to its observation history.',
    measure: 'Separate prediction accuracy for self and partner, before and after a held-out capability change.',
    board: { walls: [[2, 2]], markers: [{ cell: [1, 2], label: 'Target', kind: 'goal' }] },
  }, [
    { actors: { sender: [1, 0], receiver: [3, 4] }, label: 'Observe capability', detail: 'Each agent receives only its allowed observations, including previous transitions.' },
    { actors: { sender: [1, 0], receiver: [3, 4] }, predictions: [
      { cell: [1, 1], label: 'Predicted self', kind: 'prediction' },
      { cell: [3, 3], label: 'Predicted partner', kind: 'prediction' },
    ], label: 'Commit predictions', detail: 'The evaluator records predictions before either action resolves.' },
    { actors: { sender: [1, 1], receiver: [3, 4] }, predictions: [
      { cell: [3, 3], label: 'Predicted partner', kind: 'prediction' },
    ], label: 'Observe prediction error', detail: 'The partner stays in place after a capability change.' },
    { actors: { sender: [1, 2], receiver: [3, 4] }, label: 'Next prediction trial', detail: 'A subsequent committed prediction tests whether the agent updated its model.' },
  ]),
];
