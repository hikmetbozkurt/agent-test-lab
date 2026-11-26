import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Mesh, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { instantiateBrain } from '../src/scene/production/asset.ts';

const read = (path) => readFileSync(new URL(path, import.meta.url));
const production = read('../public/assets/brain/brain.glb');
const original = read('../../assets/source/brain/brain.glb');

test('the versioned input is the exact CC0 source and the production GLB keeps all five regions', () => {
  assert.equal(createHash('sha256').update(original).digest('hex'),
    '03b3eb5393d88feaedd6113197b8d96aefced8e08893575a05a26590205f709b');
  const json = (glb) => {
    assert.equal(glb.subarray(0, 4).toString(), 'glTF');
    assert.equal(glb.readUInt32LE(4), 2);
    assert.equal(glb.readUInt32LE(8), glb.length);
    return JSON.parse(glb.subarray(20, 20 + glb.readUInt32LE(12)));
  };
  const source = json(original);
  const exported = json(production);
  assert.equal(source.nodes.find(({name}) => name === 'Brain').extras.license, 'CC0-1.0');
  const regionSizes = (doc) => Object.fromEntries(doc.nodes.filter((node) => node.mesh !== undefined).map((node) => {
    const geometry = doc.meshes[node.mesh].primitives[0];
    return [node.extras.anatomical_id, doc.accessors[geometry.attributes.POSITION].count];
  }));
  assert.equal(Object.keys(regionSizes(exported)).length, 5);
  assert.deepEqual(regionSizes(exported), regionSizes(source));
});

test('both agents share geometry with independently addressable materials and matching local anchors', async () => {
  const decoded = await new GLTFLoader().parseAsync(Uint8Array.from(production).buffer, '');
  const a = instantiateBrain(decoded.scene, 'sender');
  const b = instantiateBrain(decoded.scene, 'receiver');
  const parts = {};
  a.instance.traverse((node) => {
    if (node instanceof Mesh) parts[node.userData.anatomical_id] = node;
    const region = node.userData.brain_region;
    if (region) {
      const counterpart = b.instance.getObjectByName(`agent-2:brain:anchor:${region}`);
      assert.equal(node.name, `agent-1:brain:anchor:${region}`);
      assert.deepEqual(node.getWorldPosition(new Vector3()), counterpart.getWorldPosition(new Vector3()));
    }
  });
  const materials = new Set();
  for (const [region, part] of Object.entries(parts)) {
    const counterpart = b.instance.getObjectByName(`agent-2:brain:region:${region}`);
    assert.equal(part.geometry, counterpart.geometry);
    assert.notEqual(part.material, counterpart.material);
    assert.notEqual(part.material.emissive.getHex(), counterpart.material.emissive.getHex());
    assert.equal(part.material.emissiveIntensity, 0.15);
    assert.equal(counterpart.material.emissiveIntensity, 0.15);
    materials.add(part.material);
  }
  assert.equal(materials.size, 5);
  a.instance.position.x = -0.23;
  assert.equal(b.instance.position.x, 0);
  a.release();
  b.release();
});
