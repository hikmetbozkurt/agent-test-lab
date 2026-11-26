import {
  BufferGeometry, Color, CylinderGeometry, DoubleSide, Float32BufferAttribute, Group, InstancedMesh,
  LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, MeshStandardMaterial, Object3D,
  ShaderChunk, SphereGeometry, Vector3, Vector4,
} from 'three';
import type { Material } from 'three';
import type { buildHeadGraph, HeadProfile } from './headGraph.ts';

type Graph = ReturnType<typeof buildHeadGraph>;
type Edge = {
  from: Vector3;
  to: Vector3;
  light: number;
  fromNormal?: Vector3;
  toNormal?: Vector3;
};
type OwnedObject = Mesh<BufferGeometry, Material> | LineSegments<BufferGeometry, Material>;

export interface SculptureUniforms {
  seconds: { value: number };
  phase: { value: number };
  presence: { value: number };
  accent: { value: Color };
  outgoing: { value: Vector4 };
  incoming: { value: Vector4 };
}

const deformation = `
  uniform float ecoTime;
  uniform float ecoPhase;
  uniform vec4 ecoOutgoing;
  uniform vec4 ecoIncoming;
  varying float vEcoActivation;
  varying float vEcoHeight;
  float ecoField(vec3 point, vec4 region) {
    vec3 delta = point - region.xyz;
    return region.w * exp(-dot(delta, delta) * 13.0);
  }
  vec3 ecoMotion(vec3 point, float activation) {
    vec3 wave = vec3( point.y * 2.1 + point.z * 1.6,
                      point.x * 2.6 - point.z * 2.3,
                      point.y * 2.6 + point.x * 1.7 ) + ecoPhase;
    vec3 flow = sin(wave + ecoTime * vec3(0.39, 0.32, 0.44)) - sin(wave);
    vec3 fieldDirection = normalize(point + vec3(0.001, -1.8, 0.001));
    return flow * vec3(0.006, 0.004, 0.006) + fieldDirection * activation * 0.015;
  }
`;

function sculptMaterial(material: Material, uniforms: SculptureUniforms, kind: 'metal' | 'wire' | 'facet') {
  material.customProgramCacheKey = () => 'eco-sculpture-' + kind;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.ecoTime = uniforms.seconds;
    shader.uniforms.ecoPhase = uniforms.phase;
    shader.uniforms.ecoPresence = uniforms.presence;
    shader.uniforms.ecoAccent = uniforms.accent;
    shader.uniforms.ecoOutgoing = uniforms.outgoing;
    shader.uniforms.ecoIncoming = uniforms.incoming;

    shader.vertexShader = deformation + shader.vertexShader.replace(
      '#include <project_vertex>',
      ShaderChunk.project_vertex.replace('mvPosition = modelViewMatrix * mvPosition;', `
        vEcoActivation = ecoField(mvPosition.xyz, ecoOutgoing) + ecoField(mvPosition.xyz, ecoIncoming);
        vEcoHeight = mvPosition.y;
        mvPosition.xyz += ecoMotion(mvPosition.xyz, vEcoActivation);
        mvPosition = modelViewMatrix * mvPosition;
      `),
    );
    shader.fragmentShader = `
      uniform vec3 ecoAccent;
      uniform float ecoPresence;
      varying float vEcoActivation;
      varying float vEcoHeight;
    ` + shader.fragmentShader.replace('#include <opaque_fragment>', `
      outgoingLight += ecoAccent * vEcoActivation * 0.36;
      outgoingLight *= smoothstep(0.01, 0.52, vEcoHeight) * (1.0 + ecoPresence * 0.14);
      #include <opaque_fragment>
    `);

    if (kind === 'wire') {
      shader.vertexShader = 'varying float vEcoDepth;\n' + shader.vertexShader.replace('#include <color_vertex>', `
        #include <color_vertex>
        vec3 ecoNormal = normalize(normalMatrix * normal);
        vec3 ecoEye = normalize(-(modelViewMatrix * vec4(position, 1.0)).xyz);
        float facing = dot(ecoNormal, ecoEye);
        float key = max(0.0, dot(ecoNormal, normalize(vec3(-0.45, 0.83, 0.54))));
        float rim = 1.0 - smoothstep(0.05, 0.50, abs(facing));
        vEcoDepth = mix(0.22, 1.0, smoothstep(-0.18, 0.70, facing));
        vColor.rgb *= 0.28 + key * 0.48 + rim * 0.24 + max(0.0, facing) * 0.22;
      `);
      shader.fragmentShader = 'varying float vEcoDepth;\n' + shader.fragmentShader.replace(
        '#include <opaque_fragment>',
        'diffuseColor.a *= min(1.0, vEcoDepth + vEcoActivation * 0.28);\n#include <opaque_fragment>',
      );
    }
    if (kind === 'facet') {
      shader.vertexShader = 'attribute vec3 fragmentCenter;\n' + shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec3 localFacet = transformed - fragmentCenter;
        float twist = 0.14 * (sin(fragmentCenter.y * 2.4 + ecoTime * 0.43) - sin(fragmentCenter.y * 2.4));
        transformed += vec3(localFacet.z, 0.0, -localFacet.x) * twist;`,
      );
    }
  };
  return material;
}

function linework(name: string, edges: readonly Edge[], opacity: number, color: string, uniforms: SculptureUniforms) {
  const geometry = new BufferGeometry();
  const positions = new Float32Array(edges.length * 6);
  const colors = new Float32Array(positions.length);
  const normals = new Float32Array(positions.length);
  const baseColor = new Color(color);
  const shade = new Color();
  const normal = new Vector3();
  edges.forEach(({ from, to, light, fromNormal, toNormal }, index) => {
    shade.copy(baseColor).multiplyScalar(light);
    for (const [vertex, point, guide] of [[0, from, fromNormal], [1, to, toNormal]] as const) {
      const offset = index * 6 + vertex * 3;
      point.toArray(positions, offset);
      shade.toArray(colors, offset);
      (guide ?? normal.set(point.x, (point.y - 2.1) * 0.65, point.z + 0.11).normalize()).toArray(normals, offset);
    }
  });
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(normals, 3));
  const material = new LineBasicMaterial({ vertexColors: true, transparent: true, opacity, depthWrite: false });
  sculptMaterial(material, uniforms, 'wire');
  const object = new LineSegments(geometry, material);
  object.name = name;
  return object;
}

function contourRods(segments: readonly Edge[], uniforms: SculptureUniforms) {
  const geometry = new CylinderGeometry(1, 1, 1, 5, 1);
  const material = new MeshStandardMaterial({
    color: '#a8adb8', roughness: 0.43, metalness: 0.58, emissive: '#565960', emissiveIntensity: 0.33,
  });
  sculptMaterial(material, uniforms, 'metal');
  const rods = new InstancedMesh(geometry, material, segments.length);
  const pivot = new Object3D();
  const direction = new Vector3();
  const yAxis = new Vector3(0, 1, 0);
  const tint = new Color();
  segments.forEach(({ from, to, light }, index) => {
    direction.subVectors(to, from);
    const length = direction.length();
    const radius = 0.0042 + 0.0026 * light;
    pivot.position.copy(from).lerp(to, 0.5);
    pivot.quaternion.setFromUnitVectors(yAxis, direction.normalize());
    pivot.scale.set(radius, length, radius);
    pivot.updateMatrix();
    rods.setMatrixAt(index, pivot.matrix);
    tint.setScalar(0.60 + light * 0.4);
    rods.setColorAt(index, tint);
  });
  rods.name = 'anatomical-skeleton';
  return rods;
}

function connectionNodes(nodes: Graph['nodes'], profile: HeadProfile, uniforms: SculptureUniforms) {
  const pivot = new Object3D();
  const sphere = new SphereGeometry(1, 6, 4);
  const muted = nodes.filter((node) => !node.emissive);
  const lit = nodes.filter((node) => node.emissive);
  const neutralMaterial = new MeshStandardMaterial({ color: '#757c86', roughness: 0.52, metalness: 0.45 });
  const accentMaterial = new MeshBasicMaterial({
    color: profile.accent, transparent: true, opacity: 0.69, depthWrite: false, toneMapped: false,
  });
  sculptMaterial(neutralMaterial, uniforms, 'metal');
  sculptMaterial(accentMaterial, uniforms, 'metal');
  const neutral = new InstancedMesh(sphere, neutralMaterial, muted.length);
  const accent = new InstancedMesh(sphere, accentMaterial, lit.length);
  const populate = (batch: InstancedMesh, points: typeof muted, multiplier: number) => {
    points.forEach(({ position, size }, index) => {
      pivot.position.copy(position);
      pivot.scale.setScalar(size * multiplier);
      pivot.updateMatrix();
      batch.setMatrixAt(index, pivot.matrix);
    });
  };
  populate(neutral, muted, 1);
  populate(accent, lit, 1.45);
  neutral.name = 'connection-nodes';
  accent.name = 'emissive-nodes';
  return [neutral, accent] as const;
}

function fragments(facets: Graph['facets'], uniforms: SculptureUniforms) {
  const positions: number[] = [];
  const centers: number[] = [];
  const center = new Vector3();
  const normal = new Vector3();
  const delta = new Vector3();
  for (const { points: [a, b, c], thickness } of facets) {
    center.copy(a).add(b).add(c).divideScalar(3);
    normal.subVectors(b, a).cross(delta.subVectors(c, a)).normalize().multiplyScalar(thickness);
    const aBack = a.clone().sub(normal);
    const bBack = b.clone().sub(normal);
    const cBack = c.clone().sub(normal);
    for (const v of [a, b, c, cBack, bBack, aBack,
      a, aBack, b, b, aBack, bBack, b, bBack, c, c, bBack, cBack, c, cBack, a, a, cBack, aBack]) {
      positions.push(v.x, v.y, v.z);
      centers.push(center.x, center.y, center.z);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('fragmentCenter', new Float32BufferAttribute(centers, 3));
  geometry.computeVertexNormals();
  const material = new MeshStandardMaterial({
    color: '#808590', roughness: 0.46, metalness: 0.60, side: DoubleSide,
    transparent: true, opacity: 0.78, depthWrite: true, forceSinglePass: true,
  });
  sculptMaterial(material, uniforms, 'facet');
  const mesh = new Mesh(geometry, material);
  mesh.name = 'floating-facets';
  return mesh;
}

export function createHeadLayers(graph: Graph, profile: HeadProfile, compact: boolean, uniforms: SculptureUniforms) {
  const root = new Group();
  const detail = compact ? graph.filaments.filter((_, index) => index % 3 === 0) : graph.filaments;
  const objects = [
    contourRods(graph.primary, uniforms),
    linework('anatomical-lattice', graph.edges, 0.66, '#cad0d9', uniforms),
    linework('internal-filaments', detail, 0.37, '#878e9e', uniforms),
    fragments(graph.facets, uniforms),
    ...connectionNodes(graph.nodes, profile, uniforms),
  ];
  root.add(...objects);

  const geometries = new Set(objects.map(object => object.geometry));
  let bufferBytes = 0;
  for (const geometry of geometries) {
    for (const attribute of Object.values(geometry.attributes)) bufferBytes += attribute.array.byteLength;
    bufferBytes += geometry.index?.array.byteLength ?? 0;
  }
  for (const object of objects) {
    if (!(object instanceof InstancedMesh)) continue;
    bufferBytes += object.instanceMatrix.array.byteLength + (object.instanceColor?.array.byteLength ?? 0);
  }
  const disposeObject = (object: OwnedObject) => {
    object.material.dispose();
    if (object instanceof InstancedMesh) object.dispose();
  };
  return {
    root, bufferBytes,
    dispose() {
      geometries.forEach((geometry) => geometry.dispose());
      objects.forEach(disposeObject);
      root.clear();
    },
  };
}
