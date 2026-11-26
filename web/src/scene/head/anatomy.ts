export type AnatomicalSurface = 'head' | 'neck';
type Point = [number, number, number];
type Section = readonly [height: number, width: number, front: number, back: number];

const base = 0.02;
const neckline = 1.13;
const crown = 3.45;

// A single profile gives the lower jaw and the back of the skull a continuous
// connection to the neck. Positive z is anterior.
const sections: readonly Section[] = [
  [base, 0.59, 0.44, -0.72],
  [0.30, 0.54, 0.38, -0.67],
  [0.62, 0.47, 0.33, -0.63],
  [0.91, 0.46, 0.31, -0.64],
  [neckline, 0.48, 0.37, -0.67],
  [1.25, 0.50, 0.59, -0.71],
  [1.37, 0.57, 0.79, -0.75],
  [1.51, 0.66, 0.79, -0.84],
  [1.67, 0.72, 0.81, -0.96],
  [1.84, 0.77, 0.79, -1.08],
  [2.02, 0.83, 0.77, -1.17],
  [2.23, 0.85, 0.77, -1.19],
  [2.46, 0.865, 0.90, -1.18],
  [2.68, 0.88, 0.93, -1.12],
  [2.91, 0.83, 0.83, -1.01],
  [3.12, 0.71, 0.64, -0.87],
  [3.30, 0.50, 0.39, -0.68],
  [3.41, 0.23, 0.11, -0.43],
  [crown, 0.012, -0.16, -0.19],
];

export function heightRange(surface: AnatomicalSurface): readonly [number, number] {
  return surface === 'head' ? [neckline, crown] : [base, neckline];
}

function interpolate(index: number, field: 1 | 2 | 3, height: number) {
  const previous = sections[Math.max(0, index - 1)];
  const start = sections[index];
  const end = sections[index + 1];
  const next = sections[Math.min(sections.length - 1, index + 2)];
  const interval = end[0] - start[0];
  const t = (height - start[0]) / interval;
  const t2 = t * t;
  const t3 = t2 * t;
  const startSlope = (end[field] - previous[field]) / (end[0] - previous[0]);
  const endSlope = (next[field] - start[field]) / (next[0] - start[0]);
  return (2 * t3 - 3 * t2 + 1) * start[field]
    + (t3 - 2 * t2 + t) * startSlope * interval
    + (-2 * t3 + 3 * t2) * end[field]
    + (t3 - t2) * endSlope * interval;
}

function gaussian(distance: number, spread: number) {
  return Math.exp(-((distance / spread) ** 2));
}

function relief(distanceX: number, distanceY: number, width: number, height: number) {
  return gaussian(distanceX, width) * gaussian(distanceY, height);
}

function evaluate(y: number, angle: number): Point {
  const index = sections.findIndex((section, i) => i > 0 && section[0] >= y) - 1;
  const width = interpolate(index, 1, y);
  const anterior = interpolate(index, 2, y);
  const posterior = interpolate(index, 3, y);
  const center = (anterior + posterior) / 2;
  const facing = Math.cos(angle);
  const side = Math.sin(angle);
  const front = Math.max(0, facing);
  const lateral = Math.abs(width * side);
  const flattening = 0.28 + 0.54 * gaussian(y - 2.22, 0.67);
  const sectionCurve = facing + flattening * front * front * (1 - front);
  let z = center + (anterior - center) * sectionCurve;

  // Centerline relief and paired orbital/zygomatic landmarks share the same surface.
  const nasalBridge = 0.276 * relief(lateral, y - 2.15, 0.142, 0.213);
  const nasalTip = 0.172 * relief(lateral, y - 2.068, 0.166, 0.121);
  const noseWing = 0.15 * relief(lateral - 0.115, y - 1.99, 0.072, 0.045);
  const nasalBase = 0.028 * relief(lateral, y - 1.944, 0.070, 0.040);
  const orbit = -0.235 * relief(lateral - 0.345, y - 2.26 + 0.14 * (lateral - 0.345), 0.194, 0.128);
  const ridge = 0.075 * relief(lateral - 0.33, y - 2.42 + 0.19 * (lateral - 0.30), 0.285, 0.072);
  const cheek = 0.169 * relief(lateral - 0.52, y - 2.05 - 0.22 * (lateral - 0.48), 0.205, 0.158);
  const temple = -0.068 * relief(lateral - 0.69, y - 2.42, 0.12, 0.28);
  const upperLip = 0.071 * relief(lateral, y - 1.729, 0.24, 0.054);
  const lowerLip = 0.059 * relief(lateral, y - 1.625, 0.222, 0.047);
  const lipLine = -0.050 * relief(lateral, y - 1.674, 0.212, 0.027);
  const chin = 0.10 * relief(lateral, y - 1.402, 0.29, 0.105);
  const jaw = 0.072 * relief(lateral - 0.40, y - 1.40 - 0.56 * lateral, 0.28, 0.11);
  z += front * (nasalBridge + nasalTip + noseWing + nasalBase + orbit + ridge + cheek + temple
    + upperLip + lowerLip + lipLine + chin + jaw);

  // Subtle paired ears and the sternocleidomastoid define the side view.
  const ear = 0.074 * relief(facing + 0.124 + (y - 2.09) * 0.27, y - 2.08, 0.174, 0.235)
    - 0.033 * relief(facing + 0.080, y - 2.08, 0.075, 0.132);
  const tendon = 0.028 * relief(facing - (0.78 - y * 0.65), y - 0.80, 0.13, 0.61);
  return [side * (width + ear + tendon), y, z];
}

export function sampleAnatomy(surface: AnatomicalSurface, height: number, angle: number): Point {
  const [minimum, maximum] = heightRange(surface);
  return evaluate(Math.min(maximum, Math.max(minimum, height)), angle);
}

export function sampleAnatomyFrame(height: number, angle: number): { position: Point; normal: Point } {
  const y = Math.min(crown, Math.max(base, height));
  const step = 0.001;
  const left = evaluate(y, angle - step);
  const right = evaluate(y, angle + step);
  const higher = evaluate(Math.min(crown, y + step), angle);
  const lower = evaluate(Math.max(base, y - step), angle);
  const acrossX = right[0] - left[0];
  const acrossZ = right[2] - left[2];
  const upX = higher[0] - lower[0];
  const upY = higher[1] - lower[1];
  const upZ = higher[2] - lower[2];
  const crossX = -acrossZ * upY;
  const crossY = acrossZ * upX - acrossX * upZ;
  const crossZ = acrossX * upY;
  const length = Math.hypot(crossX, crossY, crossZ);
  return { position: evaluate(y, angle), normal: [crossX / length, crossY / length, crossZ / length] };
}
