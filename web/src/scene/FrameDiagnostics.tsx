import { useFrame, useThree } from '@react-three/fiber';
import { useEffect, useRef } from 'react';
import type { AssetTiming } from './production/asset';

export interface FrameReport {
  samples: number;
  medianMs: number;
  p95Ms: number;
  fps: number;
  cpuFrameMs: number;
  cpuSubmitMs: number;
  gpuMs: number | null;
  gpuSamples: number;
  draws: number;
  triangles: number;
  lines: number;
  geometryBuffers: number;
  textures: number;
  bufferBytes: number;
  resolution: string;
  renderer: string;
  visibility: DocumentVisibilityState;
  assetReady: boolean;
  assets: { sender: AssetTiming; receiver: AssetTiming };
}

interface TimerExtension {
  TIME_ELAPSED_EXT: number;
  GPU_DISJOINT_EXT: number;
}

function percentile(values: readonly number[], fraction: number) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * fraction))];
}

export function FrameDiagnostics({ onReport, bufferBytes, assets }: {
  onReport: (report: FrameReport) => void;
  bufferBytes: () => number;
  assets: FrameReport['assets'] | null;
}) {
  const { gl } = useThree();
  const context = gl.getContext() as WebGL2RenderingContext;
  const queue = useRef<WebGLQuery[]>([]);
  const timer = useRef<TimerExtension | null>(null);
  const gpu = useRef<number[]>([]);
  const sample = useRef({ warm: 0, interval: [] as number[], cpu: [] as number[], submit: [] as number[] });
  const frameStart = useRef(0);
  useEffect(() => {
    timer.current = context.getExtension('EXT_disjoint_timer_query_webgl2');
    const pending = queue.current;
    return () => { pending.forEach((query) => context.deleteQuery(query)); pending.length = 0; };
  }, [context]);
  useFrame(() => { frameStart.current = performance.now(); }, -3);

  // Positive priority takes ownership of the single render only while diagnostics are active.
  useFrame(({ scene, camera }, delta) => {
    const timings = sample.current;
    const ext = timer.current;
    if (ext && queue.current.length) {
      if (context.getParameter(ext.GPU_DISJOINT_EXT)) {
        queue.current.forEach((query) => context.deleteQuery(query));
        queue.current.length = 0;
        gpu.current.length = 0;
      } else {
        const query = queue.current[0];
        if (context.getQueryParameter(query, context.QUERY_RESULT_AVAILABLE)) {
          gpu.current.push(Number(context.getQueryParameter(query, context.QUERY_RESULT)) / 1e6);
          context.deleteQuery(query);
          queue.current.shift();
        }
      }
    }
    const query = ext && assets && timings.warm > 30 && timings.interval.length % 4 === 0 &&
      queue.current.length < 6 ? context.createQuery() : null;
    if (query && ext) context.beginQuery(ext.TIME_ELAPSED_EXT, query);
    const submitStart = performance.now();
    gl.render(scene, camera);
    const submitted = performance.now();
    if (query && ext) {
      context.endQuery(ext.TIME_ELAPSED_EXT);
      queue.current.push(query);
    }
    if (!assets || timings.warm++ < 30) return;
    timings.interval.push(delta * 1000);
    timings.cpu.push(submitted - frameStart.current);
    timings.submit.push(submitted - submitStart);
    if (timings.interval.length < 120) return;
    const debug = context.getExtension('WEBGL_debug_renderer_info');
    const median = percentile(timings.interval, 0.5);
    onReport({
      samples: timings.interval.length, medianMs: median, p95Ms: percentile(timings.interval, 0.95),
      fps: median > 0 ? 1000 / median : 0, cpuFrameMs: percentile(timings.cpu, 0.5),
      cpuSubmitMs: percentile(timings.submit, 0.5), gpuSamples: gpu.current.length,
      gpuMs: gpu.current.length ? percentile(gpu.current, 0.5) : null,
      draws: gl.info.render.calls, triangles: gl.info.render.triangles, lines: gl.info.render.lines,
      geometryBuffers: gl.info.memory.geometries, textures: gl.info.memory.textures,
      bufferBytes: bufferBytes(), resolution: context.drawingBufferWidth + '×' + context.drawingBufferHeight,
      renderer: String(context.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? context.RENDERER)),
      visibility: document.visibilityState, assetReady: true, assets,
    });
    timings.interval.length = timings.cpu.length = timings.submit.length = gpu.current.length = 0;
  }, 1);
  return null;
}
