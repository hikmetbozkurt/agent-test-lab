# 3D Agent Sculptures and Communication

## Geometry and rendering

Both agents sample one continuous head and neck surface. The anatomical sections and local relief fields form the forehead, orbital depressions, nose, cheek, jaw, and back of the skull. The generator uses finite-difference surface normals for the directional shading and offset layers. Sender follows longer directional paths. Receiver uses locally subdivided and triangulated cells with different spacing and regional density.

| Agent | Primary rods | Secondary edges | Micro-filaments | Nodes | Facet triangles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sender | 323 | 8,314 | 1,202 | 200 | 18 |
| Receiver | 410 | 14,117 | 2,029 | 261 | 38 |

Primary paths use instanced cylinders. Secondary and internal lines have separate batched geometry and material responses. Small fragments sit around anatomical structures and use thin extruded faces. Directional vertex lighting and lower opacity on rear-facing lines improve depth without a solid hull. The shader uses a bounded deformation field shared across visible geometry. Resting motion and local event activation leave each sculpture's transform fixed.

## Communication integration

`CommunicationEvent` uses absolute playback seconds, source and target role IDs, raw token IDs, and a display sequence duration. Optional source and target regions select a landmark path. `sampleCommunication(events, time)` returns overlapping source activation, channel travel, and receiver activation. An interruption holds the last propagation position and fades over 300 ms. Sampling at a fixed time reproduces the same event frame.

A future PyTorch exporter can write the original tokens, provenance, and timing into the experiment record. A browser adapter can validate the artifact and send `communication={{ events, timeSeconds }}` to the scene from the replay clock. When the record contains only discrete steps, the adapter must identify event durations and spacing as playback choices. Keep the original IDs and values accessible in the replay inspector. Frequency, wavelength, amplitude, and attenuation are display parameters unless a future version explicitly documents a measurement mapping. Local illumination follows sampled anatomical routes and does not report measured activation. The wave batch renders up to twelve simultaneous channel packets, and each sculpture shows the strongest activation in each direction at a time.

Use `?signal-preview` with the Vite development server to test forward, reverse, or bidirectional playback, vary amplitude and frequency for the next fixture, and interrupt or seek. Pause before seeking to inspect a frozen frame. The fixture uses synthetic tokens. The default view starts with an idle channel. The replay adapter and PyTorch export remain planned.

## Performance measurement

Measurements taken in local Chrome on the RTX 4080 reported by WebGL, with ANGLE Direct3D 11. The development diagnostics sampled 120 active render intervals after 30 warm-up intervals, with both heads visible, animation running, and the fixture off. The numbers reflect browser frame cadence, including scheduling and presentation. They do not isolate GPU execution.

| Quality | Drawing buffer | Median frame interval | P95 | Draws per frame | Triangles | Lines | Head buffer payload |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Desktop | 1726×918 | 41.4 ms | 41.8 ms | 12 | 31,704 | 25,662 | 1,986,348 B |
| Compact, 390 CSS px viewport | 341×362 | 41.5 ms | 41.9 ms | 12 | 31,704 | 23,509 | 1,831,332 B |

Compact rendering keeps the primary, secondary, node, and fragment layers. It draws 2,153 fewer micro-filaments and reduces the head buffer payload by 155,016 bytes, about 7.8%. The measured frame cadence was effectively unchanged. The device pixel ratio is capped at 1.35. Before that cap, the same desktop bench reported a 1918×1020 buffer and 41.5 ms median over 30 samples. Buffer figures are byte counts of geometry attributes, indices, and instance data. Driver overhead, shader storage, and multisampled framebuffers are outside that estimate. An active communication field adds one draw call and reserves 39,168 bytes for its position and color buffers. Frame rate on physical mobile devices remains unmeasured.

Warm Node.js generation averaged 15.88 ms for Sender and 17.29 ms for Receiver over twenty iterations per profile, following five warm-up iterations. The 3D bundle loads on demand. Vite currently flags its size.

## Verification

- Run `npm test` and `npm run build` from `web/`.
- Use the toolbar to compare front, profile and elevated three-quarter views. Select each agent and zoom in to inspect the rods and facets. Pointer drag, keyboard controls, pause, and reset support independent camera inspection.
- Repeat at 390 CSS px and desktop width. Add `?diagnostics` to collect fresh runtime measurements. Add `?signal-preview` when testing the synthetic channel.
