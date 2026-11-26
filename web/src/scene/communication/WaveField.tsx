import { useFrame } from '@react-three/fiber';
import { useRef, useState } from 'react';
import { AdditiveBlending, Color, DynamicDrawUsage, Object3D, Vector3 } from 'three';
import type { BufferGeometry, InstancedMesh } from 'three';
import type { RefObject } from 'react';
import type { AgentId, CommunicationFrame } from './communication';

const packetSamples = 34;
const maxPackets = 12;
const bufferLength = maxPackets * 2 * packetSamples * 6;
const tints = { sender: [0.24, 0.65, 0.82], receiver: [0.82, 0.49, 0.22] } as const;
const arrival = 5 / 6; // Existing target stage starts at 70% of the full event window.

function envelope(fraction: number) {
  return Math.sin(Math.PI * fraction) ** 2;
}

export function WaveField({ frame, ports }: {
  frame: RefObject<CommunicationFrame>;
  ports: RefObject<Record<AgentId, Vector3>>;
}) {
  const geometry = useRef<BufferGeometry>(null);
  const cores = useRef<InstancedMesh>(null);
  const packet = useRef(new Object3D());
  const tintColor = useRef(new Color());
  const direction = useRef(new Vector3());
  const [positions] = useState(() => new Float32Array(bufferLength));
  const [colors] = useState(() => new Float32Array(bufferLength));

  useFrame(() => {
    const buffer = geometry.current;
    const core = cores.current;
    if (!buffer || !core) return;
    let cursor = 0;
    let coreCount = 0;
    const { channels } = frame.current;
    for (let index = 0; index < Math.min(channels.length, maxPackets); index += 1) {
      const sample = channels[index];
      const start = ports.current[sample.sourceAgentId];
      const end = ports.current[sample.targetAgentId];
      const delta = direction.current.subVectors(end, start);
      const distance = delta.length();
      const arc = (sample.sourceAgentId === 'sender' ? 0.38 : -0.32) * Math.min(1, distance / 2.8);
      const length = 0.43;
      const { amplitude, wavelength, frequency, phase, attenuation, noise } = sample.visual;
      const tint = tints[sample.sourceAgentId];
      const head = sample.progress / arrival;
      const u = Math.min(1, head);
      const lift = 4 * u * (1 - u);
      if (head < 1) {
        const dot = packet.current;
        dot.position.copy(start).addScaledVector(delta, u);
        dot.position.y += arc * lift;
        dot.position.z += .12 * lift;
        dot.scale.setScalar(.012 + .027 * Math.sqrt(sample.opacity));
        dot.updateMatrix();
        core.setMatrixAt(coreCount, dot.matrix);
        core.setColorAt(coreCount++, tintColor.current.setRGB(tint[0], tint[1], tint[2])
          .multiplyScalar(Math.min(1.5, sample.opacity * 1.8)));
      }
      for (let filament = 0; filament < 2; filament += 1) {
        for (let segment = 0; segment < packetSamples; segment += 1) {
          const startFraction = segment / packetSamples;
          const endFraction = (segment + 1) / packetSamples;
          const from = head - length * (1 - startFraction);
          const to = head - length * (1 - endFraction);
          if (to < 0 || from > 1) continue;
          for (let endpoint = 0; endpoint < 2; endpoint += 1) {
            const fraction = endpoint === 0 ? startFraction : endFraction;
            const u = Math.max(0, Math.min(1, endpoint === 0 ? from : to));
            const pulse = envelope(fraction);
            const lift = 4 * u * (1 - u);
            const oscillation = (u * distance / wavelength - sample.elapsed * frequency) * Math.PI * 2 + phase;
            const perturbation = Math.sin(oscillation * 1.67 + 0.8) * noise * 0.28;
            const offset = amplitude * pulse * (Math.sin(oscillation + filament * 0.39) + perturbation);
            positions[cursor] = start.x + delta.x * u;
            positions[cursor + 1] = start.y + delta.y * u + arc * lift + offset + filament * 0.024 * pulse;
            positions[cursor + 2] = start.z + delta.z * u + .12 * lift + filament * offset * 0.44;
            const luma = sample.opacity * pulse * (1 - attenuation * u) * (filament === 0 ? 1 : 0.52);
            colors[cursor] = tint[0] * luma;
            colors[cursor + 1] = tint[1] * luma;
            colors[cursor + 2] = tint[2] * luma;
            cursor += 3;
          }
        }
      }
    }
    buffer.setDrawRange(0, cursor / 3);
    core.count = coreCount;
    core.visible = coreCount > 0;
    if (coreCount) {
      core.instanceMatrix.needsUpdate = true;
      if (core.instanceColor) core.instanceColor.needsUpdate = true;
    }
    if (cursor > 0) {
      buffer.attributes.position.needsUpdate = true;
      buffer.attributes.color.needsUpdate = true;
    }
  });

  return <>
    <lineSegments frustumCulled={false}>
      <bufferGeometry ref={geometry}>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} usage={DynamicDrawUsage} />
        <bufferAttribute attach="attributes-color" args={[colors, 3]} usage={DynamicDrawUsage} />
      </bufferGeometry>
      <lineBasicMaterial vertexColors transparent opacity={0.9} depthWrite={false} blending={AdditiveBlending} />
    </lineSegments>
    <instancedMesh ref={(mesh) => {
      cores.current = mesh;
      mesh?.instanceMatrix.setUsage(DynamicDrawUsage);
    }} args={[undefined, undefined, maxPackets]} count={0} frustumCulled={false} visible={false}>
      <icosahedronGeometry args={[1, 0]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  </>;
}
