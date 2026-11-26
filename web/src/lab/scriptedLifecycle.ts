import type { ScriptedFrame, ScriptedHeader } from './scriptedStream';

type TransportPhase = 'idle' | 'connecting' | 'running' | 'complete' | 'stopped' | 'error' | 'timed-out';

export interface RuleRun {
  phase: TransportPhase;
  request: number;
  header?: ScriptedHeader;
  frames: ScriptedFrame[];
  error?: string;
}

type RequestAction = { request: number } & (
  | { type: 'start' | 'end' | 'timeout' }
  | { type: 'header'; header: ScriptedHeader }
  | { type: 'frame'; frame: ScriptedFrame }
  | { type: 'error'; message: string }
);
type RuleAction = RequestAction | { type: 'stop' } | { type: 'reset' };

export const initialRuleRun: RuleRun = { phase: 'idle', request: 0, frames: [] };

export function ruleRunActive(run: RuleRun): boolean {
  return run.phase === 'connecting' || run.phase === 'running';
}

export function ruleRunReducer(run: RuleRun, action: RuleAction): RuleRun {
  if (action.type === 'reset') return initialRuleRun;
  if (action.type === 'stop') return ruleRunActive(run) ? { ...run, phase: 'stopped' } : run;
  if (action.type === 'start') return { phase: 'connecting', request: action.request, frames: [] };
  if (!ruleRunActive(run) || run.request !== action.request) return run;
  switch (action.type) {
    case 'header': return { ...run, header: action.header, phase: 'running' };
    case 'frame': return { ...run, frames: [...run.frames, action.frame] };
    case 'end': return { ...run, phase: 'complete' };
    case 'timeout': return { ...run, phase: 'timed-out' };
    case 'error': return { ...run, phase: 'error', error: action.message };
  }
}
