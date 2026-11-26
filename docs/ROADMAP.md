# Delivery Roadmap

Follow the order below for implementation. Research background reading and review can overlap with the current stage. Later stages build on the listed evidence and interfaces.

| Stage | Deliverable | Exit evidence |
| --- | --- | --- |
| 1 · Browser shell | Responsive React interface with Sender, channel, Receiver, provenance, and inspectors | Local production build and keyboard checks at desktop and mobile sizes |
| 2 · Genesis replay | Versioned illustrative fixture, validation, timeline, playback, and source/error states | A complete fixture trace can be stepped, played, and audited in the browser |
| 3 · 3D scene | Procedural agents and message events driven by the same replay state | DOM and scene agree at each episode. Reduced-motion and WebGL fallback retain full inspection |
| 4 · Language Genesis | Local synthetic game, controls, recorded evaluation, exporter, and first measured replay | A clean run reproduces reported evaluation within a declared tolerance and loads through the same contract |
| 5 · Collision | Independently trained synthetic populations, cross-play matrix, adaptation runs, Collision Chamber | Matched-budget comparisons, directionality, seed-level uncertainty, and adaptation evidence are reproducible |
| 6 · Evolution and Survival | Controlled changes to task distributions and channel noise. Add Atlas, Anatomy, and Sandbox views as evidence supports them | Split and perturbation definitions, exported measurements, and source labels are visible |
| 7 · Visual intelligence | Controlled CLEVR or ShapeWorld pilot followed by a real-image feasibility run | Reproducible splits, baselines, and separate accounting of learned communication and encoder initialization |
| 8 · Open research | Static publication, research report, configs, reproducibility guide, and distributable artifacts | Clean checkout can reproduce an exemplar. Published evidence resolves to released run IDs and artifact hashes |

The [scenario protocol](TEST_PROTOCOL.md) describes the current public lab. The [research protocol](RESEARCH.md) describes the experimental milestones.

## Dependency and risk checkpoints

- Check that a new visitor can explain the sender's knowledge and the receiver's decision after a single episode. Fix unclear labels before increasing scene complexity.
- Encode provenance before accepting an exporter. Test real runs against the same parser used for fixtures.
- Profile scene frame time and static payload size before adding dense geometry. Continue with DOM replay when those costs exceed the target device budget.
- Use balanced splits and message ablations to rule out shortcuts before evaluating cross-community adaptation.
- Measure runtime and model parity before adding ONNX inference. Keep replay as the default publishing path.
