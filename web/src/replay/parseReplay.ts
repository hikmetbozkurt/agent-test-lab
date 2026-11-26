import type { AgentId, CommunicationEvent } from '../scene/communication/communication';

interface Candidate {
  id: string;
  activity: string;
}

interface Episode {
  id: string;
  participant: number;
  difficulty: 'easy' | 'hard';
  candidates: Candidate[];
  correctIndex: number;
  predictedIndex: number;
  confidence: number;
  outcome: 'success' | 'failure';
  event: CommunicationEvent;
}

export interface ResearchReplay {
  schemaVersion: 1;
  experiment: 'har-cross-modal';
  runId: string;
  provenance: { kind: 'recorded'; split: 'official-test'; checkpointId: string; seed: number; artifactDigest: string };
  config: { vocabularySize: number; messageLength: number };
  metrics: { learned: number; noMessage: number; shuffled: number; random: number; episodes: number };
  anchors: Record<AgentId, { nodeId: string; name: string }>;
  episodes: Episode[];
}

const record = (item: unknown): item is Record<string, unknown> => !!item && typeof item === 'object' && !Array.isArray(item);
const text = (item: unknown): item is string => typeof item === 'string' && item.trim().length > 0;
const probability = (item: unknown): item is number => typeof item === 'number' && item >= 0 && item <= 1;
const integer = (item: unknown, min: number, max = Number.MAX_SAFE_INTEGER): item is number =>
  typeof item === 'number' && Number.isSafeInteger(item) && item >= min && item <= max;
const address = (item: unknown): item is AgentId => item === 'sender' || item === 'receiver';

export function parseResearchReplay(value: unknown): ResearchReplay {
  if (!record(value) || value.schemaVersion !== 1 || value.experiment !== 'har-cross-modal' ||
      !text(value.runId) || !record(value.provenance) || !record(value.config) ||
      !record(value.metrics) || !record(value.anchors) || !Array.isArray(value.episodes) || !value.episodes.length) {
    throw new Error('Unsupported research replay.');
  }
  const { provenance, config, anchors, metrics } = value;
  if (provenance.kind !== 'recorded' || provenance.split !== 'official-test' ||
      !text(provenance.checkpointId) || !integer(provenance.seed, 0) || !text(provenance.artifactDigest) ||
      !/^sha256:[a-f0-9]{64}$/.test(provenance.artifactDigest) ||
      !integer(config.vocabularySize, 2) || !integer(config.messageLength, 1) || !integer(metrics.episodes, 1) ||
      !['learned', 'noMessage', 'shuffled', 'random'].every((name) => probability(metrics[name]))) {
    throw new Error('Invalid research provenance, configuration or metrics.');
  }
  for (const key of ['sender', 'receiver']) {
    const anchor = anchors[key];
    if (!record(anchor) || !text(anchor.name) || !text(anchor.nodeId)) throw new Error('Missing visual anchor.');
  }
  const seen = new Set<string>();
  for (const row of value.episodes) {
    if (!record(row) || !text(row.id) || seen.has(row.id) || !integer(row.participant, 1, 30) ||
        (row.difficulty !== 'easy' && row.difficulty !== 'hard') ||
        !integer(row.correctIndex, 0, 3) || !integer(row.predictedIndex, 0, 3) || !probability(row.confidence) ||
        row.outcome !== (row.correctIndex === row.predictedIndex ? 'success' : 'failure') ||
        !Array.isArray(row.candidates) || row.candidates.length !== 4 ||
        !row.candidates.every((candidate) => record(candidate) && text(candidate.id) && text(candidate.activity)) ||
        new Set(row.candidates.map((candidate) => candidate.id)).size !== 4 || !record(row.event)) {
      throw new Error('Invalid research episode.');
    }
    const event = row.event;
    if (event.id !== row.id || !address(event.sourceAgentId) || !address(event.targetAgentId) ||
        event.sourceAgentId === event.targetAgentId || event.timestamp !== 0 || typeof event.duration !== 'number' ||
        !Number.isFinite(event.duration) || event.duration <= 0 || !Array.isArray(event.tokenIds) ||
        event.tokenIds.length !== config.messageLength ||
        !event.tokenIds.every((token) => integer(token, 0, Number(config.vocabularySize) - 1))) {
      throw new Error('Invalid recorded communication event.');
    }
    seen.add(row.id);
  }
  return value as unknown as ResearchReplay;
}
