import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { useEffect, useRef, useState } from 'react';
import { Box3, MathUtils, Vector3, WebGLRenderer } from 'three';
import type { Group, Object3D, WebGLRendererParameters } from 'three';
import type { AgentRole } from '../agents';
import { acquireProductionAsset } from '../scene/production/asset';
import { boardSize, cellKey } from './scenarios';
import type { Cell, ScenarioBoard, ScenarioFrame } from './scenarios';

const colors = { sender: '#9cdce7', receiver: '#efbb88' };
const cells = Array.from({ length: boardSize ** 2 }, (_, i): Cell => [Math.floor(i / boardSize), i % boardSize]);
const center = (boardSize - 1) / 2;

function world([row, column]: Cell, height = 0): [number, number, number] {
  return [column - center, height, row - center];
}

function Actor({ role, cell, snap, visualRole = role }: { role: AgentRole; cell: Cell; snap: boolean; visualRole?: AgentRole }) {
  const group = useRef<Group>(null);
  const [visual, setVisual] = useState<{ model: Object3D; offset: Vector3; scale: number }>();
  const { gl, invalidate } = useThree();
  const [row, column] = cell;
  const firstPosition = useRef(world(cell));

  useEffect(() => {
    const asset = acquireProductionAsset(visualRole);
    let active = true;
    void asset.promise.then(({ scene }) => {
      if (!active) return;
      const bounds = new Box3().setFromObject(scene);
      const mid = bounds.getCenter(new Vector3());
      const scale = 0.82 / bounds.getSize(new Vector3()).y;
      setVisual({ model: scene, scale, offset: new Vector3(-mid.x, -bounds.min.y, -mid.z).multiplyScalar(scale) });
    }).catch(() => {
      // Keep the color-matched arena marker visible if the sculpture cannot be loaded.
    });
    return () => { active = false; asset.release(); };
  }, [visualRole]);

  useEffect(() => {
    if (snap) group.current?.position.set(...world([row, column]));
    invalidate();
  }, [row, column, snap, invalidate]);

  useFrame((_, delta) => {
    const object = group.current;
    if (!object) return;
    const [x, , z] = world([row, column]);
    if (snap || Math.abs(object.position.x - x) + Math.abs(object.position.z - z) < 0.003) {
      object.position.set(x, 0, z);
    } else {
      object.position.x = MathUtils.damp(object.position.x, x, 14, delta);
      object.position.z = MathUtils.damp(object.position.z, z, 14, delta);
      invalidate();
    }
    const coordinates = `${(object.position.z + center).toFixed(3)},${(object.position.x + center).toFixed(3)}`;
    if (gl.domElement.dataset[role] !== coordinates) gl.domElement.dataset[role] = coordinates;
  });
  useEffect(() => () => { delete gl.domElement.dataset[role]; }, [gl, role]);

  return (
    <group ref={group} position={firstPosition.current}>
      <mesh position-y={0.018}>
        <cylinderGeometry args={[0.26, 0.26, 0.035, 28]} />
        <meshStandardMaterial color={colors[visualRole]} />
      </mesh>
      {visual ? (
        <group position={visual.offset} scale={visual.scale}>
          <primitive object={visual.model} dispose={null} />
        </group>
      ) : (
        <mesh position-y={0.23}>
          <capsuleGeometry args={[0.12, 0.19, 4, 10]} />
          <meshStandardMaterial color={colors[visualRole]} />
        </mesh>
      )}
    </group>
  );
}

function Arena({ board, frame, snap, onFallback, soloSecond, reversed }: {
  board: ScenarioBoard;
  frame: ScenarioFrame;
  snap: boolean;
  onFallback: () => void;
  soloSecond: boolean;
  reversed: boolean;
}) {
  const { camera, gl } = useThree();
  useFrame(() => { gl.domElement.dataset.renderedSequence = String(frame.sequence); });
  useEffect(() => {
    camera.lookAt(0, 0, 0);
    const canvas = gl.domElement;
    canvas.addEventListener('webglcontextlost', onFallback);
    return () => canvas.removeEventListener('webglcontextlost', onFallback);
  }, [camera, gl, onFallback]);

  const walls = new Set(board.walls.map(cellKey));
  const markers = [...board.markers, ...(frame.predictions ?? [])];
  const token = frame.token;
  const sender = frame.actors.sender;
  const receiver = frame.actors.receiver;

  return (
    <>
      <color attach="background" args={['#111920']} />
      <hemisphereLight args={['#d9e3f2', '#343137', 1.65]} />
      <directionalLight position={[-2, 6, 3]} intensity={3.0} />
      {cells.map((cell) => {
        const blocked = walls.has(cellKey(cell));
        return (
          <mesh key={cellKey(cell)} position={world(cell, blocked ? 0.24 : -0.07)}>
            <boxGeometry args={[0.94, blocked ? 0.55 : 0.13, 0.94]} />
            <meshStandardMaterial color={blocked ? '#71808c' : (cell[0] + cell[1]) % 2 ? '#253642' : '#293c49'} />
          </mesh>
        );
      })}
      {markers.map(({ cell, label, kind }) => (
        <mesh key={label} position={world(cell, 0.005)} rotation-x={-Math.PI / 2}>
          <ringGeometry args={[kind === 'prediction' ? 0.30 : 0.34, 0.43, kind === 'prediction' ? 4 : 24]} />
          <meshBasicMaterial color={kind === 'goal' ? '#9acbac' : kind === 'prediction' ? '#efbb88' : '#9cdce7'} />
        </mesh>
      ))}
      {sender && <Actor role="sender" cell={sender} snap={snap} visualRole={soloSecond || reversed ? "receiver" : "sender"} />}
      {receiver && <Actor role="receiver" cell={receiver} snap={snap} visualRole={reversed ? "sender" : "receiver"} />}
      {token && sender && receiver && (
        <mesh position={world([(sender[0] + receiver[0]) / 2, (sender[1] + receiver[1]) / 2], 0.36)}>
          <octahedronGeometry args={[0.2]} />
          <meshBasicMaterial color={colors[token.from]} />
        </mesh>
      )}
    </>
  );
}

export default function ScenarioScene(props: Parameters<typeof Arena>[0]) {
  function renderer(options: WebGLRendererParameters) {
    return new WebGLRenderer({ ...options, powerPreference: 'high-performance' });
  }

  return (
    <Canvas camera={{ position: [0, 8.3, 5.6], fov: 38 }} dpr={[1, 1.5]} gl={renderer}
      frameloop="demand" aria-hidden="true">
      <Arena {...props} />
    </Canvas>
  );
}
