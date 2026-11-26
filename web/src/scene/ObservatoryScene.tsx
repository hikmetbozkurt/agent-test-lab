import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { useCallback, useEffect, useRef, useState } from 'react';
import { MathUtils, MOUSE, TOUCH, Vector3, WebGLRenderer } from 'three';
import type { WebGLRendererParameters } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { AgentRole } from '../agents';
import { sampleCommunication } from './communication/communication';
import type { CommunicationEvent, CommunicationFrame } from './communication/communication';
import { advancePreview, previewClock } from './communication/previewState';
import type { PreviewRun } from './communication/previewState';
import { WaveField } from './communication/WaveField';
import { FrameDiagnostics } from './FrameDiagnostics';
import type { FrameReport } from './FrameDiagnostics';
import { AgentFigure } from './production/AgentFigure';
import { brainBufferBytes } from './production/BrainNetwork';
import type { AssetTiming } from './production/asset';

export type SculptureView = 'paired' | 'front' | 'side';
export type AssetStatus = 'loading' | 'ready' | 'error';

interface SceneProps {
  angles: Record<AgentRole, number>;
  offsets: Record<AgentRole, number>;
  viewRevision: number;
  zoom: number;
  view: SculptureView;
  selected: AgentRole | null;
  still: boolean;
  showBrainNetwork: boolean;
  communication?: { events: readonly CommunicationEvent[]; timeSeconds: number };
  preview?: PreviewRun;
  onReport?: (report: FrameReport) => void;
  onAssetStatus: (slot: AgentRole, status: AssetStatus) => void;
  onActivation?: (slot: AgentRole, text: string) => void;
  onSelect: (role: AgentRole) => void;
  onContextLost: () => void;
  onUnavailable: () => void;
}

const slots = ['sender', 'receiver'] as const;
const signs = { sender: 1, receiver: -1 };
const orientations = { paired: 0.96, front: 0, side: Math.PI / 2 };
const idleFrame: CommunicationFrame = { channels: [], activations: [] };

function SceneContent({
  angles, offsets, viewRevision, selected, still, showBrainNetwork, view, zoom, communication, preview,
  onReport, onSelect, onContextLost, onAssetStatus, onActivation,
}: Omit<SceneProps, 'onUnavailable'>) {
  const { gl, camera, size, invalidate } = useThree();
  const aspect = size.width / Math.max(size.height, 1);
  const compact = size.width < 540;
  const separation = aspect < 1.13 ? 1.72 : 2.14;
  const ports = useRef({ sender: new Vector3(), receiver: new Vector3() });
  const metrics = useRef({ sender: 0, receiver: 0 });
  const frame = useRef<CommunicationFrame>(idleFrame);
  const playback = useRef(previewClock());
  const orbit = useRef<OrbitControls | null>(null);
  const [assets, setAssets] = useState<Record<AgentRole, AssetTiming | 'error' | null>>({ sender: null, receiver: null });
  const ready = assets.sender && assets.sender !== 'error' && assets.receiver && assets.receiver !== 'error'
    ? { sender: assets.sender, receiver: assets.receiver } : null;
  const load = useCallback((slot: AgentRole, timing: AssetTiming | 'error', bytes: number) => {
    metrics.current[slot] = bytes;
    setAssets((previous) => ({ ...previous, [slot]: timing }));
    onAssetStatus(slot, timing === 'error' ? 'error' : 'ready');
  }, [onAssetStatus]);

  useFrame((_, delta) => {
    if (communication) frame.current = sampleCommunication(communication.events, communication.timeSeconds);
    else if (preview) frame.current = advancePreview(playback.current, preview, still ? 0 : Math.min(delta, 1));
    else frame.current = idleFrame;
    if (onReport) gl.domElement.dataset.activeChannels = String(ready ? frame.current.channels.length : 0);
  }, -2);

  useEffect(() => {
    const onLost = (event: Event) => { event.preventDefault(); onContextLost(); };
    gl.domElement.addEventListener('webglcontextlost', onLost);
    return () => gl.domElement.removeEventListener('webglcontextlost', onLost);
  }, [gl, onContextLost]);

  useEffect(() => {
    const controls = new OrbitControls(camera, gl.domElement);
    controls.enablePan = false;
    controls.mouseButtons = { LEFT: null, MIDDLE: MOUSE.DOLLY, RIGHT: MOUSE.ROTATE };
    controls.touches = { ONE: null, TWO: TOUCH.DOLLY_PAN };
    controls.minDistance = 2.8;
    controls.maxDistance = 25;
    controls.minPolarAngle = Math.PI * 0.20;
    controls.maxPolarAngle = Math.PI * 0.67;
    const onChange = () => {
      if (onReport) gl.domElement.dataset.cameraPosition = camera.position.toArray().map((value) => value.toFixed(3)).join(',');
      invalidate();
    };
    controls.addEventListener('change', onChange);
    orbit.current = controls;
    return () => {
      controls.removeEventListener('change', onChange);
      controls.dispose();
      orbit.current = null;
    };
  }, [camera, gl, invalidate, onReport]);

  const selectedX = selected ? -signs[selected] * separation + offsets[selected] : 0;
  const targetY = 1.74 + zoom * 0.24;
  const targetX = selectedX * Math.min(1, zoom * 1.8);
  const overview = Math.max(6.25, (separation + 1.24) / (0.323 * Math.max(aspect, 0.1)));
  const distance = MathUtils.lerp(overview, selected ? 3.3 : overview * 0.64, zoom);
  const paired = view === 'paired';
  useEffect(() => {
    camera.position.set(targetX, targetY + (paired ? distance * 0.14 : 0), distance);
    orbit.current?.target.set(targetX, targetY, 0);
    orbit.current?.update();
    if (onReport) gl.domElement.dataset.cameraPosition = camera.position.toArray().map((value) => value.toFixed(3)).join(',');
    invalidate();
  }, [camera, gl, invalidate, paired, selected, targetX, targetY, distance, viewRevision, onReport]);

  return (
    <>
      <hemisphereLight args={['#d9e3f2', '#343137', 1.04]} />
      <directionalLight position={[-3, 6, 3]} intensity={3.0} color="#e9eef8" />
      <directionalLight position={[4, 3, -3]} intensity={2.2} color="#f1dfcf" />
      <directionalLight position={[1, 1, 5]} intensity={0.55} color="#c8d4e3" />
      {slots.map((slot) => {
        const position = -signs[slot] * separation + offsets[slot];
        // Explicit inspection presets compensate for the two figures being off the camera axis.
        const facing = paired ? 0 : Math.atan2(targetX - position, distance);
        return <AgentFigure key={slot} slot={slot} position={position}
          yaw={facing + signs[slot] * orientations[view] + angles[slot]} selected={selected === slot} frame={frame}
          port={ports.current[slot]} inspect={Boolean(onReport)} onSelect={() => onSelect(slot)} onLoad={load}
          onActivation={onActivation} showBrainNetwork={showBrainNetwork} />;
      })}
      {ready && (preview || communication) && <WaveField frame={frame} ports={ports} />}
      {onReport && !still && (
        <FrameDiagnostics key={compact ? 'compact' : 'full'} onReport={onReport} assets={ready}
          bufferBytes={() => metrics.current.sender + metrics.current.receiver + brainBufferBytes} />
      )}
    </>
  );
}

export default function ObservatoryScene({ onUnavailable, ...props }: SceneProps) {
  const createRenderer = useCallback((options: WebGLRendererParameters) => {
    try {
      return Promise.resolve(new WebGLRenderer({ ...options, powerPreference: 'high-performance' }));
    } catch {
      onUnavailable();
      return new Promise<never>(() => {});
    }
  }, [onUnavailable]);

  return (
    <Canvas camera={{ fov: 40, near: 0.1, far: 50 }} dpr={[1, 1.35]}
      frameloop={props.still ? 'demand' : 'always'} gl={createRenderer} aria-hidden="true">
      <SceneContent {...props} />
    </Canvas>
  );
}
