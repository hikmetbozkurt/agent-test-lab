import { useFrame, useThree } from '@react-three/fiber';
import { useEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';
import { Color, DynamicDrawUsage, InstancedMesh, Object3D } from 'three';
import type { Group, Vector3 } from 'three';
import type { AgentId, CommunicationFrame } from '../communication/communication';
import { acquireBrainAsset, acquireProductionAsset, instantiateBrain } from './asset';
import type { ProductionAsset, AssetTiming } from './asset';
import { nodeHighlights } from './activation';
import { BrainNetwork } from './BrainNetwork';

const display = {
  sender: { scale: 11, dataKey: 'agent01', accent: '#91dce6',
    source: new Color('#5ce9ff'), target: new Color('#bfffce') },
  receiver: { scale: 10.65, dataKey: 'agent02', accent: '#f6bc77',
    source: new Color('#ff9b42'), target: new Color('#ffdfa1') },
};
const labels = { idle: 'Idle', source: 'Sending', target: 'Receiving', both: 'Sending and receiving' };

export function AgentFigure({ slot, position, yaw, selected, frame, port, inspect, showBrainNetwork, onSelect, onActivation, onLoad }: {
  slot: AgentId;
  position: number;
  yaw: number;
  selected: boolean;
  frame: RefObject<CommunicationFrame>;
  port: Vector3;
  inspect: boolean;
  showBrainNetwork: boolean;
  onSelect: () => void;
  onActivation?: (slot: AgentId, text: string) => void;
  onLoad: (slot: AgentId, asset: AssetTiming | 'error', bytes: number) => void;
}) {
  const style = display[slot];
  const [model, setModel] = useState<{
    asset: ProductionAsset; scene: Object3D; anchor: Object3D; brainAnchors: number;
    setNetworkVisible: (visible: boolean) => void;
  }>();
  const figure = useRef<Group>(null);
  const halo = useRef<InstancedMesh>(null);
  const previousActivation = useRef('Idle');
  const hover = useRef(false);
  const transform = useRef(new Object3D());
  const tint = useRef(new Color());
  const { gl, invalidate } = useThree();

  useEffect(() => {
    const lease = acquireProductionAsset(slot);
    const brainLease = acquireBrainAsset();
    let mounted = true;
    let instance: Object3D | undefined;
    let releaseBrain: (() => void) | undefined;
    void Promise.all([lease.promise, brainLease.promise]).then(([asset, brain]) => {
      if (!mounted) return;
      instance = asset.scene.clone(true);
      const anchor = instance.getObjectByName(asset.graph.anchor.name)!;
      const core = instantiateBrain(brain.scene, slot);
      instance.add(core.instance);
      releaseBrain = core.release;
      setModel({ asset, scene: instance, anchor, brainAnchors: brain.anchorCount, setNetworkVisible: core.setNetworkVisible });
      onLoad(slot, asset.timing, asset.geometryBytes + (slot === 'sender' ? brain.geometryBytes : 0));
      invalidate();
    }).catch(() => {
      if (mounted) onLoad(slot, 'error', 0);
    });
    return () => {
      mounted = false;
      instance?.traverse((object) => { if (object instanceof InstancedMesh) object.dispose(); });
      releaseBrain?.();
      brainLease.release();
      lease.release();
      gl.domElement.style.cursor = '';
    };
  }, [gl, invalidate, onLoad, slot]);

  useEffect(() => {
    model?.setNetworkVisible(showBrainNetwork);
    invalidate();
  }, [invalidate, model, showBrainNetwork]);

  useFrame(() => {
    if (!figure.current) return;
    figure.current.rotation.y = yaw;
    if (inspect) {
      gl.domElement.dataset[style.dataKey + 'X'] = position.toFixed(3);
      gl.domElement.dataset[style.dataKey + 'Yaw'] = yaw.toFixed(3);
      gl.domElement.dataset[style.dataKey + 'BrainAnchors'] = String(model?.brainAnchors ?? 0);
      gl.domElement.dataset[style.dataKey + 'BrainVisible'] = String(showBrainNetwork);
    }
    if (!model || !halo.current) return;
    model.anchor.getWorldPosition(port);
    const highlights = nodeHighlights(frame.current.activations, model.asset.graph, slot);
    const mesh = halo.current;
    const matrix = transform.current;
    const source = highlights.some((item) => item.stage === 'source');
    const target = highlights.some((item) => item.stage === 'target');
    const text = labels[source && target ? 'both' : source ? 'source' : target ? 'target' : 'idle'];
    if (previousActivation.current !== text) {
      previousActivation.current = text;
      onActivation?.(slot, text);
    }
    if (inspect) gl.domElement.dataset[style.dataKey + 'Highlights'] = String(highlights.length);
    for (const [i, sample] of highlights.entries()) {
      const [, x, y, z] = model.asset.graph.nodes[sample.index];
      matrix.position.set(x, y, z);
      matrix.scale.setScalar(0.0010 + 0.0019 * sample.strength);
      matrix.updateMatrix();
      mesh.setMatrixAt(i, matrix.matrix);
      mesh.setColorAt(i, tint.current.copy(style[sample.stage]).multiplyScalar(0.6 + 0.75 * sample.strength));
    }
    mesh.count = highlights.length;
    mesh.visible = mesh.count > 0;
    if (mesh.count) {
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }, -1);

  return (
    <group position-x={position}>
      <group ref={figure} rotation-y={yaw}>
        <group scale={style.scale}>
          {model && <primitive object={model.scene} dispose={null} />}
          {model && <BrainNetwork slot={slot} frame={frame} visible={showBrainNetwork} inspect={inspect} />}
          <instancedMesh ref={(mesh) => {
            halo.current = mesh;
            mesh?.instanceMatrix.setUsage(DynamicDrawUsage);
          }} args={[undefined, undefined, 6]} count={0} frustumCulled={false} visible={false}>
            <icosahedronGeometry args={[1, 0]} />
            <meshBasicMaterial toneMapped={false} />
          </instancedMesh>
        </group>
        {model && <mesh position={[0, 1.95, 0.25]} scale={[0.94, 1.37, 1.12]}
          onPointerOver={(event) => {
            event.stopPropagation();
            hover.current = true;
            gl.domElement.style.cursor = 'pointer';
            if (inspect) gl.domElement.dataset[style.dataKey + 'Hover'] = 'true';
            invalidate();
          }}
          onPointerOut={() => {
            if (!hover.current) return;
            hover.current = false;
            gl.domElement.style.cursor = '';
            if (inspect) gl.domElement.dataset[style.dataKey + 'Hover'] = 'false';
            invalidate();
          }}
          onClick={(event) => { event.stopPropagation(); onSelect(); }}>
          <sphereGeometry args={[1, 12, 8]} />
          <meshBasicMaterial visible={false} />
        </mesh>}
      </group>
      {selected && <mesh position={[0, 0.015, 0.55]} rotation-z={Math.PI / 4}>
        <planeGeometry args={[0.06, 0.06]} />
        <meshBasicMaterial color={style.accent} />
      </mesh>}
    </group>
  );
}
