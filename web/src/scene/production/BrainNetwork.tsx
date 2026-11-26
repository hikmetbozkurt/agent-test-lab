import { useFrame, useThree } from '@react-three/fiber';
import { useRef, useState } from 'react';
import type { RefObject } from 'react';
import { Color, DynamicDrawUsage, Object3D } from 'three';
import type { BufferAttribute, InstancedMesh } from 'three';
import type { AgentId, CommunicationFrame } from '../communication/communication';
import { brainLinePositions, brainNetwork, createBrainSignal, isBrainHub, sampleBrainSignal } from './brainSignal';

const palette = {
  sender: { line: new Color('#2c6878'), node: new Color('#438998'), active: new Color('#a5faff') },
  receiver: { line: new Color('#775432'), node: new Color('#a7764c'), active: new Color('#ffda95') },
};

export const brainBufferBytes = 2 * (
  2 * brainLinePositions.byteLength + brainNetwork.nodes.length * (16 + 3) * Float32Array.BYTES_PER_ELEMENT
);

export function BrainNetwork({ slot, frame, visible, inspect }: {
  slot: AgentId;
  frame: RefObject<CommunicationFrame>;
  visible: boolean;
  inspect: boolean;
}) {
  const lines = useRef<BufferAttribute>(null);
  const nodes = useRef<InstancedMesh>(null);
  const [storage] = useState(() => ({
    signal: createBrainSignal(), colors: new Float32Array(brainLinePositions.length),
    color: new Color(), matrix: new Object3D(), previous: null as CommunicationFrame | null,
  }));
  const { gl } = useThree();

  useFrame(() => {
    const mesh = nodes.current;
    if (!visible || !mesh || !lines.current || storage.previous === frame.current) return;
    storage.previous = frame.current;
    const { signal, matrix, colors, color } = storage;
    const style = palette[slot];
    sampleBrainSignal(frame.current.activations, slot, signal, inspect);
    let lit = 0;
    for (let i = 0; i < signal.traces.length; i++) {
      const strength = Math.min(1, signal.traces[i] * 2.45);
      color.copy(style.line).lerp(style.active, strength);
      color.toArray(colors, i * 3);
      if (signal.traces[i] > 0) lit++;
    }
    for (let i = 0; i < signal.nodes.length; i++) {
      const strength = Math.min(1, signal.nodes[i] * 2.45);
      matrix.position.fromArray(brainNetwork.nodes[i]);
      matrix.scale.setScalar((isBrainHub(i) ? .00225 : .00145) * (1 + .35 * strength));
      matrix.updateMatrix();
      mesh.setMatrixAt(i, matrix.matrix);
      mesh.setColorAt(i, color.copy(style.node).lerp(style.active, strength));
    }
    lines.current.needsUpdate = true;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    if (inspect) {
      const name = slot === 'sender' ? 'agent01' : 'agent02';
      gl.domElement.dataset[name + 'BrainPattern'] = signal.pattern;
      gl.domElement.dataset[name + 'BrainLit'] = String(lit);
    }
  }, -1);

  return <group visible={visible}>
    <lineSegments>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[brainLinePositions, 3]} />
        <bufferAttribute ref={lines} attach="attributes-color" args={[storage.colors, 3]} usage={DynamicDrawUsage} />
      </bufferGeometry>
      <lineBasicMaterial vertexColors toneMapped={false} />
    </lineSegments>
    <instancedMesh ref={(mesh) => {
      nodes.current = mesh;
      mesh?.instanceMatrix.setUsage(DynamicDrawUsage);
    }} args={[undefined, undefined, brainNetwork.nodes.length]} frustumCulled={false}>
      <icosahedronGeometry args={[1, 0]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  </group>;
}
