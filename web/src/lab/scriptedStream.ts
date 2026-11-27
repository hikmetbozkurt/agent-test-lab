import { boardSize, validateFrame } from './scenarios.ts';
import type { Cell, Marker, ScenarioBoard, ScenarioFrame } from './scenarios.ts';

export interface ScriptedFrame extends ScenarioFrame {
  status: 'running' | 'success' | 'timeout' | 'correct' | 'incorrect' | 'complete';
  score: { value: number; unit: string };
  navigation?: { moves: number; blockedMoves: number; shortestPath: number };
}

export function checkpointCase(id?: string): boolean {
  return id === 'agent-1-live' || id === 'agent-2-live' || Boolean(id?.startsWith('agent-pair-'));
}

export interface ScriptedHeader {
  type: 'start';
  version: 1;
  source: 'scripted' | 'inference-generated' | 'live-policy';
  policy?: string;
  seed?: number;
  checkpoint?: string;
  agentId?: 1 | 2;
  trainingSeed?: number;
  partnerSeed?: number;
  partnerCheckpoint?: string;
  observationProtocol?: string;
  roleOrderReversed?: boolean;
  map?: string;
  scenario: string;
  case: string;
  condition: string;
  manifest: string;
  board: ScenarioBoard;
  cases: { id: string; label: string }[];
}

export type ScriptedEvent = ScriptedHeader | { type: 'frame'; frame: ScriptedFrame } | { type: 'end'; count: number };
export type RuleCase = ScriptedHeader['cases'][number];

interface RuleDataWait {
  signal: AbortSignal;
  timeoutMs?: number;
}

export class RuleDataTimeout extends Error {
  constructor() {
    super('The local rule engine stopped responding.');
    this.name = 'RuleDataTimeout';
  }
}

/** Time only the wait for network data. Animation and local playback have their own clocks. */
export function waitForRuleData<T>(task: Promise<T>, { signal, timeoutMs = 6000 }: RuleDataWait): Promise<T> {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  let abort: (() => void) | undefined;
  return new Promise<T>((resolve, reject) => {
    task.then(resolve, reject);
    abort = () => reject(signal.reason);
    if (signal.aborted) abort();
    else {
      signal.addEventListener('abort', abort, { once: true });
      timeout = setTimeout(() => reject(new RuleDataTimeout()), timeoutMs);
    }
  }).finally(() => {
    clearTimeout(timeout);
    if (abort) signal.removeEventListener('abort', abort);
  });
}

const object = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);
const text = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0;
const cell = (value: unknown): value is Cell => Array.isArray(value) && value.length === 2 &&
  value.every((coordinate: unknown) => typeof coordinate === 'number' && Number.isInteger(coordinate) && coordinate >= 0 && coordinate < boardSize);
const marker = (item: unknown): item is Marker => object(item) && cell(item.cell) && text(item.label) &&
  (item.kind === 'goal' || item.kind === 'prediction' || item.kind === 'input');

const digest = (value: unknown) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const ruleCases = (items: unknown): items is RuleCase[] =>
  Array.isArray(items) && items.length > 0 &&
  items.every(entry => object(entry) && text(entry.id) && text(entry.label)) &&
  new Set(items.map(entry => entry.id)).size === items.length;

export function readRuleCases(item: unknown, scenario: string): RuleCase[] {
  if (!object(item) || item.scenario !== scenario || !digest(item.manifest) || !ruleCases(item.cases)) {
    throw new Error('Invalid rule check catalog.');
  }
  return item.cases;
}

function isHeader(item: Record<string, unknown>, scenario: string, caseId?: string): item is Record<string, unknown> & ScriptedHeader {
  const seed = (value: unknown) => typeof value === 'number' &&
    Number.isInteger(value) && value >= 0 && value <= 2147483647;
  const soloModel = scenario === 'solo' &&
    ((item.case === 'agent-1-live' && item.agentId === 1) || (item.case === 'agent-2-live' && item.agentId === 2)) &&
    text(item.map);
  const originalPairCases = {
    cooperation: ['agent-pair-cooperation', 'agent-pair-cooperation-swapped'],
    communication: ['agent-pair-clean', 'agent-pair-erased'],
  };
  const observationCases = {
    cooperation: ['agent-pair-self-assigned', 'agent-pair-self-assigned-swapped'],
    communication: ['agent-pair-cross-clean', 'agent-pair-cross-erased', 'agent-pair-new-layout'],
    presence: ['agent-pair-presence-responsive', 'agent-pair-presence-yoked', 'agent-pair-presence-inert'],
    modeling: ['agent-pair-modeling-change', 'agent-pair-modeling-unchanged'],
  };
  const caseKey = typeof item.case === 'string' ? item.case : '';
  const crossRun = caseKey === 'agent-pair-cross-clean' || caseKey === 'agent-pair-cross-erased';
  const observation = observationCases[scenario as keyof typeof observationCases]?.includes(caseKey) &&
    digest(item.observationProtocol) &&
    (!crossRun || (seed(item.partnerSeed) && item.partnerSeed !== item.trainingSeed && digest(item.partnerCheckpoint))) &&
    (item.roleOrderReversed === undefined || (scenario === 'presence' && item.roleOrderReversed === true));
  const pairModel = seed(item.trainingSeed) &&
    (originalPairCases[scenario as keyof typeof originalPairCases]?.includes(caseKey) || observation);
  const validSource = checkpointCase(typeof item.case === 'string' ? item.case : undefined)
    ? item.source === 'inference-generated' && digest(item.checkpoint) && text(item.policy) &&
      seed(item.seed) && (soloModel || pairModel)
    : item.source === 'scripted' || (item.source === 'live-policy' && text(item.policy) && seed(item.seed));
  return item.type === 'start' && item.version === 1 && validSource && item.scenario === scenario &&
    text(item.case) && (caseId === undefined || item.case === caseId) && text(item.condition) &&
    digest(item.manifest) &&
    object(item.board) && Array.isArray(item.board.walls) && item.board.walls.every(cell) &&
    Array.isArray(item.board.markers) && item.board.markers.every(marker) &&
    ruleCases(item.cases) &&
    item.cases.some(entry => entry.id === item.case);
}

function isFrame(item: unknown): item is ScriptedFrame {
  if (!object(item) || !object(item.actors) || !Object.values(item.actors).every(cell) ||
    !text(item.label) || !text(item.detail) || !object(item.score) ||
    typeof item.score.value !== 'number' || !Number.isFinite(item.score.value) || !text(item.score.unit) ||
    !['running', 'success', 'timeout', 'correct', 'incorrect', 'complete'].some(status => status === item.status)) return false;
  if (item.navigation !== undefined) {
    const nav = item.navigation;
    const nonnegativeInteger = (value: unknown): value is number =>
      typeof value === 'number' && Number.isInteger(value) && value >= 0;
    if (!object(nav) || !nonnegativeInteger(nav.moves) || !nonnegativeInteger(nav.blockedMoves) ||
      nav.blockedMoves > nav.moves || !nonnegativeInteger(nav.shortestPath) || nav.shortestPath === 0 ||
      (item.status === 'success' && nav.moves < nav.shortestPath)) return false;
  }
  if (item.reset !== undefined && item.reset !== true) return false;
  if (item.token !== undefined && (!object(item.token) || !text(item.token.text) ||
    (item.token.from !== 'sender' && item.token.from !== 'receiver'))) return false;
  return item.predictions === undefined || (Array.isArray(item.predictions) && item.predictions.every(marker));
}

export async function readScriptedRun(
  response: Response, scenario: string, caseId: string | undefined,
  publish: (event: ScriptedEvent) => void | Promise<void>,
  wait?: RuleDataWait, liveOnly = false,
): Promise<void> {
  if (!response.ok || !response.body || !response.headers.get('Content-Type')?.includes('application/x-ndjson')) {
    throw new Error('The local rule-engine stream is unavailable.');
  }
  let header: ScriptedHeader | undefined;
  let previous: ScriptedFrame | undefined;
  let end: { type: 'end'; count: number } | undefined;
  async function accept(line: string) {
    if (line.length > 65536) throw new Error('Scripted run record is too large.');
    const item: unknown = JSON.parse(line);
    if (!object(item) || end) throw new Error('Unexpected stream record.');
    if (!header) {
      if (!isHeader(item, scenario, caseId)) throw new Error('Invalid scripted run header.');
      if (liveOnly && item.source === 'scripted') throw new Error('This run requires a live policy.');
      header = item;
      await publish(item);
    } else if (item.type === 'error' && text(item.message)) {
      throw new Error(item.message);
    } else if (item.type === 'frame' && isFrame(item.frame)) {
      const wasTerminal = previous !== undefined && previous.status !== 'running';
      if ((item.frame.reset === true) !== wasTerminal ||
        ((!previous || wasTerminal) && item.frame.status !== 'running')) {
        throw new Error('Invalid scripted episode reset.');
      }
      if (previous && previous.score.unit !== item.frame.score.unit) throw new Error('Score unit changed during the check.');
      validateFrame(header.board, item.frame, previous);
      previous = item.frame;
      await publish({ type: 'frame', frame: previous });
    } else if (item.type === 'end' && previous && previous.status !== 'running' && item.count === previous.sequence + 1) {
      end = { type: 'end', count: previous.sequence + 1 };
    } else throw new Error('Invalid scripted run record.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let pending = '';
  try {
    for (;;) {
      const next = reader.read();
      const { done, value } = await (wait ? waitForRuleData(next, wait) : next);
      pending += decoder.decode(value, { stream: !done });
      const lines = pending.split('\n');
      pending = lines.pop() ?? '';
      for (const line of lines) await accept(line);
      if (done) break;
      if (pending.length > 65536) throw new Error('Scripted run record is too large.');
    }
    if (pending || !end) throw new Error('The scripted run stream is incomplete.');
    await publish(end);
  } catch (error) {
    void reader.cancel().catch(() => {});
    throw error;
  } finally {
    reader.releaseLock();
  }
}
