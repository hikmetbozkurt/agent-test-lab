import type { AgentActivationSample, AgentId } from '../communication/communication.ts';
import config from './brainNetwork.json' with { type: 'json' };

export const brainNetwork = config as {
  sourceSha256: string;
  space: string;
  hubs: { node: number; region: string }[];
  nodes: [number, number, number][];
  edges: [number, number, [number, number, number][]][];
};

const arrivalHub = brainNetwork.hubs.at(-1)!.node;
const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const neighbors = brainNetwork.nodes.map(() => [] as { node: number; edge: number; weight: number }[]);
brainNetwork.edges.forEach(([a, b, points], edge) => {
  const weight = points.slice(1).reduce((total, next, i) => total + distance(points[i], next), 0);
  neighbors[a].push({ node: b, edge, weight });
  neighbors[b].push({ node: a, edge, weight });
});

const costs = brainNetwork.nodes.map(() => Infinity);
const nextToHub: (typeof neighbors)[number] = [];
const pending = new Set(brainNetwork.nodes.keys());
costs[arrivalHub] = 0;
while (pending.size) {
  const node = [...pending].reduce((min, i) => costs[i] < costs[min] ? i : min);
  pending.delete(node);
  if (!Number.isFinite(costs[node])) throw new Error('The brain network contains a disconnected node.');
  for (const neighbor of neighbors[node]) {
    const cost = costs[node] + neighbor.weight;
    if (cost < costs[neighbor.node]) {
      costs[neighbor.node] = cost;
      nextToHub[neighbor.node] = { ...neighbor, node };
    }
  }
}

const routes = brainNetwork.nodes.map((_, start) => {
  const path: { edge: number; from: number; to: number; start: number; end: number }[] = [];
  let node = start;
  while (node !== arrivalHub) {
    const next = nextToHub[node];
    path.push({ edge: next.edge, from: node, to: next.node,
      start: 1 - costs[node] / costs[start], end: 1 - costs[next.node] / costs[start] });
    node = next.node;
  }
  return path;
});

const majorNodes = new Set(brainNetwork.hubs.map(({ node }) => node));
export const isBrainHub = (node: number) => majorNodes.has(node);
// Interleave branches across hemispheres. Ordinal offsets encode repeated tokens
// on distinct routes and preserve order without consulting wall-clock time.
const tokenBranches = [1, 8, 4, 11, 3, 10, 6, 13, 15, 22, 19, 26, 2, 9, 5, 12, 17, 24, 18, 25, 16, 23, 20, 27];

export function brainTokenBranch(token: number, ordinal: number) {
  const index = ((token + 7 * ordinal) % tokenBranches.length + tokenBranches.length) % tokenBranches.length;
  return tokenBranches[index];
}

const ranges = [0];
const linePositions: number[] = [];
const fractions: number[] = [];
for (const [,,points] of brainNetwork.edges) {
  const length = points.slice(1).reduce((total, p, i) => total + distance(points[i], p), 0);
  let elapsed = 0;
  for (let i = 1; i < points.length; i++) {
    linePositions.push(...points[i - 1], ...points[i]);
    fractions.push(elapsed / length);
    elapsed += distance(points[i - 1], points[i]);
    fractions.push(elapsed / length);
  }
  ranges.push(fractions.length);
}
export const brainLinePositions = Float32Array.from(linePositions);

export function createBrainSignal() {
  return { nodes: new Float32Array(brainNetwork.nodes.length), traces: new Float32Array(fractions.length), pattern: '' };
}

type BrainSignal = ReturnType<typeof createBrainSignal>;
const bump = (t: number) => Math.max(0, 1 - Math.abs(t)) ** 2;
const glowAt = (at: number, travel: number, gain: number) =>
  gain * (.27 + .73 * bump((at - travel) / .27));

/** The caller owns the buffers. Each sample reconstructs the visible state from scratch. */
export function sampleBrainSignal(samples: readonly AgentActivationSample[], slot: AgentId, out: BrainSignal,
  diagnostics = false) {
  out.nodes.fill(0);
  out.traces.fill(0);
  out.pattern = '';
  for (const sample of samples) {
    if (sample.agentId !== slot) continue;
    const { tokenIds, progress, strength, stage } = sample;
    if (diagnostics && tokenIds.length) out.pattern += `${sample.eventId}/${stage}/${tokenIds.join('.')};`;
    for (let ordinal = 0; ordinal < tokenIds.length; ordinal++) {
      if (!Number.isSafeInteger(tokenIds[ordinal])) continue;
      const sequence = ordinal / Math.max(1, tokenIds.length - 1);
      const phase = Math.min(1.15, Math.max(-0.15, progress * 1.38 - 0.38 * sequence));
      const travel = stage === 'source' ? phase : 1 - phase;
      const gain = strength * (0.24 + .76 * bump((phase - .51) / .66));
      for (const { edge, from, to, start, end } of routes[brainTokenBranch(tokenIds[ordinal], ordinal)]) {
        const forward = brainNetwork.edges[edge][0] === from;
        out.nodes[from] = Math.max(out.nodes[from], glowAt(start, travel, gain));
        out.nodes[to] = Math.max(out.nodes[to], glowAt(end, travel, gain));
        for (let i = ranges[edge]; i < ranges[edge + 1]; i++) {
          const along = forward ? fractions[i] : 1 - fractions[i];
          out.traces[i] = Math.max(out.traces[i], glowAt(start + (end - start) * along, travel, gain));
        }
      }
    }
  }
}
