import { CatmullRomCurve3, Vector3 } from 'three';
import { heightRange, sampleAnatomy, sampleAnatomyFrame } from './anatomy.ts';

type Connectivity = { pattern: 'directional'; sweep: number } | { pattern: 'triangulated'; closure: number };

export interface HeadProfile {
  seed: number;
  verticalSpacing: number;
  angularSpacing: number;
  contourSpacing: number;
  connectivity: Connectivity;
  filamentDensity: number;
  fragmentDensity: number;
  fragmentLift: number;
  accent: string;
}

interface SurfacePoint {
  position: Vector3;
  normal: Vector3;
}

interface RingPoint extends SurfacePoint {
  angle: number;
}

interface Edge {
  from: Vector3;
  to: Vector3;
  fromNormal: Vector3;
  toNormal: Vector3;
  light: number;
}

interface Node {
  position: Vector3;
  size: number;
  emissive: boolean;
}

interface Facet {
  points: [Vector3, Vector3, Vector3];
  offset: number;
  thickness: number;
}

type Landmark = readonly [angle: number, height: number];
type Contour = { landmarks: Landmark[]; light: number; paired?: true; segmentScale?: number };

const contours: Contour[] = [
  // Nasal dorsum, brows, and the lower orbital rims.
  { landmarks: [[0, 2.53], [0, 2.34], [0, 2.19], [0, 2.06], [0, 1.997]], light: 0.85 },
  { landmarks: [[0.18, 2.36], [0.32, 2.445], [0.50, 2.442], [0.70, 2.36]], light: 0.94, paired: true },
  { landmarks: [[0.22, 2.235], [0.36, 2.139], [0.55, 2.144], [0.68, 2.224]], light: 0.68, paired: true },
  // Nasal wings, lip line, and cheekbone ridges.
  { landmarks: [[0.082, 2.29], [0.125, 2.16], [0.194, 2.064], [0.226, 1.993], [0.132, 1.973]], light: 0.83, paired: true },
  { landmarks: [[0, 1.681], [0.13, 1.688], [0.25, 1.676], [0.375, 1.657]], light: 0.69, paired: true },
  { landmarks: [[0.33, 1.982], [0.53, 2.014], [0.78, 2.104], [1.06, 2.165], [1.43, 2.115]], light: 0.87, paired: true },
  // Mandible and sternocleidomastoid.
  {
    landmarks: [[0, 1.367], [0.32, 1.375], [0.64, 1.449], [0.93, 1.545], [1.23, 1.622], [1.45, 1.752], [1.63, 1.933]],
    light: 0.93, paired: true, segmentScale: 1.24,
  },
  {
    landmarks: [[0.51, 0.12], [0.56, 0.44], [0.77, 0.78], [0.99, 1.08], [1.21, 1.34], [1.48, 1.67]],
    light: 0.69, paired: true, segmentScale: 1.4,
  },
  // Cranial arcs and the occipital slope into the neck.
  {
    landmarks: [[0.55, 2.49], [0.72, 2.75], [0.97, 3.08], [1.42, 3.355], [2.04, 3.419], [2.63, 3.26], [2.83, 2.96]],
    light: 0.58, paired: true, segmentScale: 1.38,
  },
  {
    landmarks: [[0.22, 2.60], [0.29, 2.89], [0.39, 3.17], [0.70, 3.37], [1.62, 3.434], [2.32, 3.33], [2.66, 3.14]],
    light: 0.65, paired: true, segmentScale: 1.38,
  },
  {
    landmarks: [[2.1, 1.01], [2.17, 1.30], [2.28, 1.62], [2.42, 1.87], [2.60, 2.09]],
    light: 0.62, paired: true, segmentScale: 1.4,
  },
  {
    landmarks: [
      [Math.PI, 0.50], [Math.PI, 1.03], [Math.PI, 1.49], [Math.PI, 1.98],
      [Math.PI, 2.37], [Math.PI, 2.84], [Math.PI, 3.24], [Math.PI, 3.437],
    ],
    light: 0.52, segmentScale: 1.38,
  },
];

const turn = Math.PI * 2;
const [base, neckline] = heightRange('neck');
const [, crown] = heightRange('head');

function randomSequence(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function surfacePoint(y: number, angle: number, offset = 0): SurfacePoint {
  const frame = sampleAnatomyFrame(y, angle);
  const normal = new Vector3(...frame.normal);
  return { position: new Vector3(...frame.position).addScaledVector(normal, offset), normal };
}

function makeEdge(from: SurfacePoint, to: SurfacePoint, light: number): Edge {
  return { from: from.position, to: to.position, fromNormal: from.normal, toNormal: to.normal, light };
}

function baseFade(y: number) {
  return Math.min(1, 0.30 + y * 1.10);
}

function buildContours(baseSpacing: number) {
  const edges: Edge[] = [];
  for (const { landmarks, light, paired, segmentScale = 1 } of contours) {
    const spacing = baseSpacing * segmentScale;
    for (const side of paired ? [-1, 1] : [1]) {
      const curve = new CatmullRomCurve3(landmarks.map(([angle, y]) => new Vector3(side * angle, y, 0)));
      const steps = Math.ceil(curve.getLength() / spacing) * 7;
      const parameter = new Vector3();
      const start = curve.getPoint(0, parameter);
      let previous = surfacePoint(start.y, start.x, 0.003);
      // Resample in physical space because a radian near the crown spans very little distance.
      for (let step = 1; step <= steps; step += 1) {
        const { y, x: angle } = curve.getPoint(step / steps, parameter);
        const current = surfacePoint(y, angle, 0.003);
        const distance = previous.position.distanceTo(current.position);
        if (distance >= spacing || (step === steps && distance > spacing * 0.3)) {
          edges.push(makeEdge(previous, current, light * baseFade(y)));
          previous = current;
        }
      }
    }
  }
  return edges;
}

function ringCircumference(y: number) {
  const surface = y < neckline ? 'neck' : 'head';
  let [priorX, , priorZ] = sampleAnatomy(surface, y, 0);
  let length = 0;
  for (let step = 1; step <= 16; step += 1) {
    const [x, , z] = sampleAnatomy(surface, y, turn * step / 16);
    length += Math.hypot(x - priorX, z - priorZ);
    priorX = x;
    priorZ = z;
  }
  return length;
}

function buildRings(profile: HeadProfile, random: () => number) {
  const rows = Math.round((crown - base) / profile.verticalSpacing);
  const heightStep = (crown - base) / rows;
  return Array.from({ length: rows + 1 }, (_, row) => {
    const y = base + row * heightStep;
    const count = Math.max(8, Math.round(ringCircumference(y) / profile.angularSpacing));
    return Array.from({ length: count }, (_, column): RingPoint => {
      const pointHeight = y + (random() - 0.5) * heightStep * 0.76;
      const phase = row % 2 ? 0.65 : 0.30;
      const angle = turn * (column + phase + (random() - 0.5) * 0.57) / count;
      return { ...surfacePoint(pointHeight, angle), angle };
    });
  });
}

function ringIndex(ring: RingPoint[], angle: number) {
  const reference = (angle + turn) % turn;
  let start = 0;
  let end = ring.length;
  while (start < end) {
    const middle = Math.floor((start + end) / 2);
    if (ring[middle].angle < reference) start = middle + 1;
    else end = middle;
  }
  return start % ring.length;
}

function interpolatePoint(from: SurfacePoint, to: SurfacePoint, fraction: number, offset: number): SurfacePoint {
  const normal = from.normal.clone().lerp(to.normal, fraction).normalize();
  return { position: from.position.clone().lerp(to.position, fraction).addScaledVector(normal, offset), normal };
}

function fragmentWeight(y: number, angle: number) {
  const side = Math.abs(Math.atan2(Math.sin(angle), Math.cos(angle)));
  const patch = (yCenter: number, sideCenter: number, height: number, width: number) =>
    Math.exp(-(((y - yCenter) / height) ** 2 + ((side - sideCenter) / width) ** 2));
  return patch(2.03, 0.86, 0.22, 0.36) + 0.70 * patch(2.48, 1.36, 0.37, 0.38)
    + 0.37 * patch(0.92, 0.82, 0.24, 0.36) + 0.43 * patch(2.69, 2.55, 0.40, 0.52);
}

function addFragment(facets: Facet[], point: SurfacePoint, lift: number, random: () => number) {
  const offset = 0.006 + random() * lift;
  const center = point.position.clone().addScaledVector(point.normal, offset);
  const tangent = new Vector3(0, 1, 0).cross(point.normal).normalize()
    .applyAxisAngle(point.normal, random() * turn);
  const tilt = point.normal.clone().applyAxisAngle(tangent, (random() - 0.5) * 0.65);
  const across = tilt.cross(tangent).normalize();
  const size = 0.012 + random() ** 1.7 * 0.033;
  const thickness = 0.0015 + random() * 0.0033;
  const sides = random() < 0.29 ? 4 : 3;
  const corners = Array.from({ length: sides }, (_, index) => {
    const angle = turn * (index + (random() - 0.5) * 0.30) / sides;
    const radius = size * (0.64 + random() * 0.36);
    return center.clone().addScaledVector(tangent, radius * Math.cos(angle))
      .addScaledVector(across, 0.76 * radius * Math.sin(angle));
  });
  facets.push({ points: [corners[0], corners[1], corners[2]], offset, thickness });
  if (sides === 4) facets.push({ points: [corners[0], corners[2], corners[3]], offset, thickness });
}

export function buildHeadGraph(profile: HeadProfile) {
  const random = randomSequence(profile.seed);
  const rings = buildRings(profile, random);
  const primary = buildContours(profile.contourSpacing);
  const edges: Edge[] = [];
  const filaments: Edge[] = [];
  const nodes: Node[] = [];
  const facets: Facet[] = [];

  for (const [row, ring] of rings.entries()) {
    const next = rings[row + 1];
    const following = rings[row + 2];
    for (const [column, point] of ring.entries()) {
      const { angle, position: { y } } = point;
      const neighbor = ring[(column + 1) % ring.length];
      const light = baseFade(y) * (0.61 + 0.38 * random());
      const frontal = Math.max(0, Math.cos(angle));
      const local = 0.5 + 0.5 * Math.cos(3 * angle - y * 2.7);
      const connect = (to: RingPoint, weight: number) => {
        if (point.position.distanceToSquared(to.position) < 0.32 ** 2) {
          edges.push(makeEdge(point, to, light * weight));
        }
      };

      if (profile.connectivity.pattern === 'directional') {
        const opening = 0.74 + 0.15 * frontal + 0.10 * local;
        const sweep = Math.sign(Math.sin(angle)) * (0.68 + 0.32 * Math.abs(Math.sin(2 * angle)));
        const deflection = sweep * profile.connectivity.sweep * turn / ring.length;
        if (next && random() < opening) connect(next[ringIndex(next, angle + deflection)], 1);
        if (following && random() < opening * 0.78) {
          connect(following[ringIndex(following, angle + deflection * 0.42)], 0.77);
        }
        if (random() < opening * 0.33) connect(neighbor, 0.73);
      } else {
        const closure = profile.connectivity.closure * (0.76 + 0.13 * local + 0.11 * frontal);
        if (random() < closure) connect(neighbor, 0.90);
        if (next) {
          const right = ringIndex(next, angle);
          connect(next[right], 0.89);
          if (random() < closure) connect(next[(right + next.length - 1) % next.length], 0.76);
        }
      }

      if (random() < profile.filamentDensity * (0.50 + 0.27 * local + 0.23 * frontal)) {
        const to = next && random() < 0.62 ? next[ringIndex(next, angle)] : neighbor;
        const depth = -(0.026 + random() * 0.071);
        const start = interpolatePoint(point, to, 0.10, depth);
        const end = interpolatePoint(point, to, 0.51 + random() * 0.32, depth * 0.85);
        if (start.position.distanceToSquared(end.position) < 0.15 ** 2) {
          filaments.push(makeEdge(start, end, light * 0.67));
        }
      }
      if (random() < (0.035 + 0.042 * frontal) * baseFade(y)) {
        nodes.push({ position: point.position, size: 0.003 + random() * 0.0045, emissive: random() < 0.13 });
      }
      if (y > 0.46 && random() < profile.fragmentDensity * fragmentWeight(y, angle)) {
        addFragment(facets, point, profile.fragmentLift, random);
      }
    }
  }
  return { edges, primary, filaments, nodes, facets };
}
