import type { AgentActivationSample, AgentId } from '../communication/communication';

export interface ProductionGraph {
  schema: string;
  version: string;
  agentId: string;
  nodes: readonly (readonly [string, number, number, number, string, string, string])[];
  activationPaths: Readonly<Record<string, readonly number[]>>;
  anchor: { name: string; node: number; position: [number, number, number]; direction: string };
}

const stages = ['source', 'target'] as const;
export type ActivationStage = typeof stages[number];
export type NodeHighlight = { index: number; stage: ActivationStage; strength: number };

export function nodeHighlights(samples: readonly AgentActivationSample[], graph: ProductionGraph, slot: AgentId): NodeHighlight[] {
  const result: NodeHighlight[] = [];
  for (const stage of stages) {
    let strongest: AgentActivationSample | undefined;
    for (const sample of samples) {
      if (sample.agentId === slot && sample.stage === stage && sample.strength > (strongest?.strength ?? 0)) {
        strongest = sample;
      }
    }
    if (!strongest) continue;
    const fallback = stage === 'source' ? 'temple' : 'cheek';
    const path = (Object.hasOwn(graph.activationPaths, strongest.region) && graph.activationPaths[strongest.region]) ||
      graph.activationPaths[fallback];
    const travel = stage === 'source' ? strongest.progress : 1 - strongest.progress;
    const center = Math.round(Math.max(0, Math.min(1, travel)) * (path.length - 1));
    for (let offset = -1; offset <= 1; offset++) {
      const index = path[center + offset];
      if (index !== undefined) result.push({ index, stage, strength: strongest.strength * (offset === 0 ? 1 : 0.42) });
    }
  }
  return result;
}
