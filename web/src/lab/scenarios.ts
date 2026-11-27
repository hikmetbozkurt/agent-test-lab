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

export const scenarios: readonly Scenario[] = [
  {
    id: 'solo',
    title: 'Solo problem solving',
    objective: 'Can one agent reach a goal around a barrier?',
    control: 'Compare the frozen policy with uniform random and shortest-path policies on the same held-out maps.',
    measure: 'Goal reached within 12 moves, path length, blocked moves and timeout rate.',
  },
  {
    id: 'learning',
    title: 'Trial-and-error learning',
    objective: 'Does task feedback improve performance on unseen layouts?',
    control: 'Start from matched seeds. Compare task-feedback training with a frozen policy and a shuffled-feedback control on the same fixed evaluation set.',
    measure: 'Held-out success by experience budget, blocked moves, steps to goal and variation across independent seeds.',
  },
  {
    id: 'presence',
    title: 'Detecting another agent',
    objective: 'Can an agent detect a partner that responds to its behavior?',
    control: 'Randomize responsive partner, yoked replay of matched motion, and inert actor. Hold appearance and marginal movement statistics fixed where applicable.',
    measure: 'Balanced accuracy and false alarms on the responsive-partner judgment after a bounded action probe.',
  },
  {
    id: 'cooperation',
    title: 'Cooperation and division of work',
    objective: 'Can two agents complete complementary roles under a shared deadline?',
    control: 'Compare the coordinated pair with a solo policy and independently acting pairs at the same per-agent action budget.',
    measure: 'Joint completion, duplicate assignments, completion time and success after swapping roles.',
  },
  {
    id: 'communication',
    title: 'Learned communication',
    objective: 'Does a bounded message help a partner choose the correct target?',
    control: 'Run the same frozen pair with clean, erased and shuffled messages. Include an independently trained no-message pair and a fixed-code reference.',
    measure: 'Paired success differences, payload bits, interventions on the received message and held-out partner performance.',
  },
  {
    id: 'modeling',
    title: 'Self and partner modeling',
    objective: 'Can an agent predict its own and a partner’s action outcomes after their capabilities change?',
    control: 'Freeze predictions before each action. Compare with a last-position predictor and a policy without access to its observation history.',
    measure: 'Separate prediction accuracy for self and partner, before and after a held-out capability change.',
  },
];
