import { Color, Vector4 } from 'three';
import { buildHeadGraph } from './headGraph.ts';
import type { HeadProfile } from './headGraph.ts';
import { createHeadLayers } from './headLayers.ts';
import type { SculptureUniforms } from './headLayers.ts';

export class HeadSculpture {
  readonly root;
  readonly bufferBytes;
  private readonly layers;
  private readonly uniforms: SculptureUniforms;
  private disposed = false;

  constructor(profile: HeadProfile, compact = false) {
    this.uniforms = {
      seconds: { value: 0 },
      phase: { value: (profile.seed % 29) / 5 },
      presence: { value: 0 },
      accent: { value: new Color(profile.accent) },
      outgoing: { value: new Vector4() },
      incoming: { value: new Vector4() },
    };
    this.layers = createHeadLayers(buildHeadGraph(profile), profile, compact, this.uniforms);
    this.root = this.layers.root;
    this.bufferBytes = this.layers.bufferBytes;
  }

  animate(seconds: number, still: boolean, presence = 0) {
    this.uniforms.seconds.value = still ? 0 : seconds;
    this.uniforms.presence.value = presence;
  }

  setActivation(stage: 'source' | 'target', x: number, y: number, z: number, strength: number) {
    const region = stage === 'source' ? this.uniforms.outgoing : this.uniforms.incoming;
    region.value.set(x, y, z, strength);
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.layers.dispose();
  }
}
