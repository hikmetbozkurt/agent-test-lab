import { BufferAttribute, FrontSide, InstancedMesh, Mesh, MeshStandardMaterial, Vector3 } from 'three';
import type { BufferGeometry, Material, Object3D } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import type { ProductionGraph } from './activation';
import type { AgentId } from '../communication/communication';
import { brainNetwork } from './brainSignal.ts';

// These keys are legacy event addresses. Identity and stage are independent.
const assets = {
  sender: { file: 'agent_01', folder: 'agent_01', version: 'v3d.1', id: 'agent-1' },
  receiver: { file: 'agent_02', folder: 'agent_02_v3', version: 'a02.3', id: 'agent-2' },
} as const;

export interface AssetTiming {
  glbBytes: number;
  graphBytes: number;
  glbFetchMs: number;
  graphFetchMs: number;
  manifestFetchMs: number;
  transferBytes: number;
  parseMs: number;
  readyMs: number;
}

export interface ProductionAsset {
  scene: Object3D;
  graph: ProductionGraph;
  timing: AssetTiming;
  geometryBytes: number;
}

interface AssetManifest {
  version: string;
  agentId: string;
  files: Record<string, { bytes: number }>;
}

async function fetchBytes(url: string) {
  const start = performance.now();
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Agent asset ${url} returned ${response.status}`);
  const data = await response.arrayBuffer();
  const resource = performance.getEntriesByName(response.url).at(-1) as PerformanceResourceTiming | undefined;
  return { data, ms: performance.now() - start, transfer: resource?.transferSize ?? 0 };
}

function disposeAsset(root: Object3D) {
  const geometries = new Set<BufferGeometry>();
  const materials = new Set<Material>();
  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;
    geometries.add(obj.geometry);
    (Array.isArray(obj.material) ? obj.material : [obj.material]).forEach((mat) => materials.add(mat));
    if (obj instanceof InstancedMesh) obj.dispose();
  });
  geometries.forEach((geometry) => geometry.dispose());
  materials.forEach((material) => material.dispose());
}

function bufferBytes(root: Object3D) {
  const buffers = new Set<ArrayBufferLike>();
  root.traverse((obj) => {
    if (!(obj instanceof Mesh)) return;
    const geometry: BufferGeometry = obj.geometry;
    for (const attribute of Object.values(geometry.attributes)) {
      buffers.add((attribute instanceof BufferAttribute ? attribute.array : attribute.data.array).buffer);
    }
    if (geometry.index) buffers.add(geometry.index.array.buffer);
    if (obj instanceof InstancedMesh) buffers.add(obj.instanceMatrix.array.buffer);
  });
  return [...buffers].reduce((total, buffer) => total + buffer.byteLength, 0);
}

async function load(slot: AgentId): Promise<ProductionAsset> {
  const { file, folder, version, id } = assets[slot];
  const base = import.meta.env.BASE_URL + `assets/${folder}/`;
  const url = (suffix: string) => base + file + suffix + '?v=' + version;
  const start = performance.now();
  const [mesh, network, meta] = await Promise.all([
    fetchBytes(url('.glb')), fetchBytes(url('.graph.json')), fetchBytes(url('.manifest.json')),
  ]);
  const decoder = new TextDecoder();
  const graph = JSON.parse(decoder.decode(network.data)) as ProductionGraph;
  const manifest = JSON.parse(decoder.decode(meta.data)) as AssetManifest;
  if (graph.schema !== 'eco.agent-production-graph.v1' || graph.version !== version ||
      graph.agentId !== id || manifest.version !== version || manifest.agentId !== id ||
      manifest.files[file + '.glb']?.bytes !== mesh.data.byteLength ||
      manifest.files[file + '.graph.json']?.bytes !== network.data.byteLength) {
    throw new Error(`${id} asset identity, version or payload size does not match its manifest.`);
  }
  const startParse = performance.now();
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(mesh.data, base);
  const anchor = gltf.scene.getObjectByName(graph.anchor.name);
  if (!anchor || anchor.getWorldPosition(new Vector3()).distanceTo(new Vector3(...graph.anchor.position)) > 0.000002) {
    disposeAsset(gltf.scene);
    throw new Error(`${id} communication anchor is missing or misaligned.`);
  }
  return {
    scene: gltf.scene, graph, geometryBytes: bufferBytes(gltf.scene),
    timing: { glbBytes: mesh.data.byteLength, graphBytes: network.data.byteLength, glbFetchMs: mesh.ms,
      graphFetchMs: network.ms, manifestFetchMs: meta.ms, transferBytes: mesh.transfer + network.transfer + meta.transfer,
      parseMs: performance.now() - startParse, readyMs: performance.now() - start },
  };
}

interface CacheEntry<T> {
  promise: Promise<T>;
  owners: number;
  eviction?: ReturnType<typeof setTimeout>;
}

/** Share transfers across mounts, and dispose the decoded GPU resources when the last scene leaves. */
function assetCache<Key, Asset extends { scene: Object3D }>(loadAsset: (key: Key) => Promise<Asset>) {
  const cache = new Map<Key, CacheEntry<Asset>>();
  return (key: Key) => {
    let entry = cache.get(key);
    if (!entry) {
      const promise = loadAsset(key);
      entry = { promise, owners: 0 };
      cache.set(key, entry);
      void promise.catch(() => { if (cache.get(key)?.promise === promise) cache.delete(key); });
    }
    const lease = entry;
    if (lease.eviction !== undefined) clearTimeout(lease.eviction);
    lease.owners++;
    let released = false;
    return {
      promise: lease.promise,
      release() {
        if (released) return;
        released = true;
        if (--lease.owners !== 0) return;
        lease.eviction = setTimeout(() => {
          if (lease.owners || cache.get(key) !== lease) return;
          cache.delete(key);
          void lease.promise.then((asset) => disposeAsset(asset.scene), () => {});
        }, 750);
      },
    };
  };
}

export const acquireProductionAsset = assetCache(load);

const acquireSharedBrain = assetCache(async (_key: 'brain') => {
  const base = import.meta.env.BASE_URL + 'assets/brain/';
  const model = await fetchBytes(base + 'brain.glb?v=1');
  const gltf = await new GLTFLoader().parseAsync(model.data, base);
  const regions = new Set<string>();
  const anchors = new Map<string, Object3D>();
  gltf.scene.traverse((part) => {
    if (part instanceof Mesh && part.material instanceof MeshStandardMaterial
        && typeof part.userData.anatomical_id === 'string') regions.add(part.userData.anatomical_id);
    if (typeof part.userData.brain_region === 'string') anchors.set(part.userData.brain_region, part);
  });
  if (regions.size !== 5 || regions.size !== anchors.size || [...regions].some((region) => !anchors.has(region))) {
    disposeAsset(gltf.scene);
    throw new Error('Shared brain geometry and anatomical anchor regions do not match.');
  }
  const actual = new Vector3();
  const expected = new Vector3();
  for (const { node, region } of brainNetwork.hubs) {
    const anchor = anchors.get(region);
    if (!anchor || anchor.getWorldPosition(actual).distanceTo(expected.fromArray(brainNetwork.nodes[node])) > 0.000002) {
      disposeAsset(gltf.scene);
      throw new Error('The brain network hubs do not match the production GLB anchors.');
    }
  }
  return { scene: gltf.scene, geometryBytes: bufferBytes(gltf.scene), anchorCount: anchors.size };
});

export function acquireBrainAsset() {
  return acquireSharedBrain('brain');
}

export function instantiateBrain(source: Object3D, slot: AgentId) {
  const instance = source.clone(true);
  const materials: MeshStandardMaterial[] = [];
  const sides: MeshStandardMaterial['side'][] = [];
  instance.name = assets[slot].id + ':brain';
  instance.traverse((part) => {
    if (part instanceof Mesh && part.material instanceof MeshStandardMaterial) {
      const material = part.material.clone();
      // glTF folds Blender's standby strength into its emissive factor.
      const restStrength = material.userData.rest_strength;
      material.emissive.multiplyScalar(1 / restStrength);
      if (slot === 'receiver') material.emissive.setRGB(0.53, 0.182, 0.034);
      material.emissiveIntensity = restStrength;
      part.material = material;
      part.name = instance.name + ':region:' + part.userData.anatomical_id;
      materials.push(material);
      sides.push(material.side);
    }
    if (typeof part.userData.brain_region === 'string') {
      part.name = instance.name + ':anchor:' + part.userData.brain_region;
    }
  });
  return {
    instance,
    setNetworkVisible(visible: boolean) {
      materials.forEach((material, index) => {
        material.transparent = visible;
        material.depthWrite = !visible;
        material.opacity = visible ? 0.38 : 1;
        material.side = visible ? FrontSide : sides[index];
        material.needsUpdate = true;
      });
    },
    release: () => materials.forEach((material) => material.dispose()),
  };
}
