import { sampleCommunication } from './communication.ts';
import type { CommunicationEvent } from './communication.ts';

export interface PreviewRun {
  revision: number;
  events: readonly CommunicationEvent[];
  seek: { revision: number; seconds: number };
  interruptRevision: number;
}

export const initialPreview: PreviewRun = {
  revision: 0, events: [], seek: { revision: 0, seconds: 0 }, interruptRevision: 0,
};

export function createSyntheticEvents(mode: 'forward' | 'reverse' | 'both', amplitude: number, frequency: number) {
  const base = { timestamp: 0, duration: 5, tokenIds: [2, 7], visual: { amplitude, frequency } };
  const forward: CommunicationEvent = { ...base, id: 'fixture-forward', sourceAgentId: 'sender', targetAgentId: 'receiver' };
  const reverse: CommunicationEvent = {
    ...base, id: 'fixture-reverse', sourceAgentId: 'receiver', targetAgentId: 'sender',
    sourceRegion: 'brow', targetRegion: 'cheek', visual: { amplitude, frequency, phase: 1.2 },
  };
  // Both channels overlap in flight, then both agents receive the first pair while sending the second.
  return mode === 'both' ? [
    forward, reverse, { ...forward, id: 'fixture-forward-2', timestamp: 3.6 },
    { ...reverse, id: 'fixture-reverse-2', timestamp: 3.6 },
  ] : [mode === 'forward' ? forward : reverse];
}

export function previewClock() {
  return { time: 0, revision: 0, seek: 0, interrupt: 0, events: [] as readonly CommunicationEvent[] };
}

export function advancePreview(clock: ReturnType<typeof previewClock>, run: PreviewRun, step: number) {
  if (clock.revision !== run.revision) {
    clock.revision = run.revision;
    clock.time = run.seek.seconds;
    clock.seek = run.seek.revision;
    clock.interrupt = run.interruptRevision;
    clock.events = run.events;
  } else {
    clock.time += step;
    if (clock.seek !== run.seek.revision) {
      clock.seek = run.seek.revision;
      clock.time = run.seek.seconds;
    }
    if (clock.interrupt !== run.interruptRevision) {
      clock.interrupt = run.interruptRevision;
      clock.events = clock.events.filter((event) => event.timestamp <= clock.time)
        .map((event) => ({ ...event, interruptedAt: event.interruptedAt ?? clock.time }));
    }
  }
  return sampleCommunication(clock.events, clock.time);
}
