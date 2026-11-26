# Agent Test Lab research roadmap

Proposed sequence for future research. The lab first integrates experiments as DOM replays, then attaches the 3D scene. See the [architecture audit](ARCHITECTURE.md) and the [original roadmap](ROADMAP.md).

## Stage 1 · Research review and problem definition

- **Objective and components.** Freeze a falsifiable channel-use hypothesis, a separate future text-efficiency hypothesis, Split-Key Routing rules, reference serialization, and the role and team no-message bounds. Assign Research and Quality to sign off on leakage analysis and analysis prompts.
- **Dependencies.** Existing HAR report and source, literature, hardware constraints, and original replay contract.
- **Technical and scientific risks.** An implementation detail alters what an agent knows. The efficiency study attributes backbone, decoded length, or transport effects to the protocol.
- **Acceptance and deliverables.** Review the five v2 documents, agree on the primary estimand and hypotheses, name run/config/split identifiers, and freeze the oracle derivation and paired analysis before accessing confirmatory data. Record review dispositions and version the preregistration.
- **Stop/go.** Advance when an engineer can derive the exact no-message bound and implement both observations and transitions solely from the protocol. Resolve inconsistent assumptions before building.

## Stage 2 · Cooperative environment

- **Objective and components.** Implement private/public views, deterministic map generator and manifests, RNG separation, isolated two-barrier evaluator, terminal scoring, canonical BFS route derivation, and serialized trigger fixtures. Research owns the engine and Quality validates independent observations.
- **Dependencies.** Stage 1 rules and current local Python workflow.
- **Technical and scientific risks.** Duplicated maps under symmetries, slot-order bugs, private features in public tensors, and incorrectly treating independent guessing as the optimal team baseline.
- **Acceptance and deliverables.** Freeze manifest digests, pass an exhaustive K² request check on representative permutation/map pairs, confirm exact oracle, correlated no-message ceiling, balanced reset draws, symmetry deduplication and deterministic reproducibility on CPU. Deliver the environment, tests, frozen manifests and inspection traces.
- **Stop/go.** Any leak, invalid state transition, or oracle failure blocks Stage 3. Repeated map rejections or severe class imbalance require generator revision with new manifest IDs.

## Stage 3 · Small neural agent experiments

- **Objective and components.** Implement the MLP pair, categorical hard-forward channel, supervised trainer, no-message/random/shuffled controls, direction interventions, atomically resumable runs and frozen evaluator. Record policy X/Y separately, verify that policy-sharing checks hold for both roles, and document active heads and budgets.
- **Dependencies.** Stage 2 acceptance, pinned PyTorch setup, and role-isolated engine.
- **Technical and scientific risks.** Soft training states leak to inference, random seeds vary jointly with sampler state, confidence estimates overweight episodes, or learned signaling has no causal effect.
- **Acceptance and deliverables.** Establish CPU and available-GPU smoke, frozen byte/decision parity and checkpoint resume, then complete pilot and prespecified seeds. Publish seed, map and episode denominators, raw metrics, effect intervals, exact configs and tests. Apply the H1 usefulness gate from the [experiment design](EXPERIMENT_DESIGN.md).
- **Stop/go.** Advance to comparative claims only if the usefulness gate and isolation checks pass. If benefits remain absent, report the null, check oracle reachability and credit assignment on pilot data, and preregister any changed study on fresh evaluation blocks.

## Stage 4 · Protocol comparison

- **Objective and components.** Add the fixed semantic oracle and matched learned receiver, uniform quantized vectors, bandwidth and noise curves, geometry and factorial holdouts, frozen cross-play and an optional adaptation study. Defer adaptive timing beyond the fixed single-round comparison until its framing is explicit.
- **Dependencies.** Frozen Stage 3 evaluator, working codec parity, and comparable experiment configs.
- **Technical and scientific risks.** Unmetered precision, mismatch in trainable parameters, low sensitivity from oracle saturation, or adaptation treating held-out partner pairs as training targets.
- **Acceptance and deliverables.** Publish the full six-arm table at the common two-bit cap, discrete/vector curves at the three prescribed rates, paired intervals, noise and replacement matrices, bit-vs-byte accounting, and independent split manifests. Open the adaptive extension only when schedule and framing are audited.
- **Stop/go.** Stable null differences or fixed-protocol wins are publishable. Block promotion of results with incompatible observations, budgets, split leakage or unexplained paired-run mismatches. Proceed to public replay only for validated evidence.

## Stage 5 · Lab integration

- **Objective and components.** Implement v2 catalog and replay validator; integrate DOM map, timing, role inspectors, protocol comparison and provenance into the existing shell; then wire events into the 3D pulse adapter. Data and integration owns schema approval with research producer and frontend consumer.
- **Dependencies.** At least one validated recorded study, display-only fixture, release sampling rule, and the lab interface.
- **Technical and scientific risks.** Legacy regression, out-of-order events, deceptively compressed fixture narratives, curated metric confusion, and large files delaying replay.
- **Acceptance and deliverables.** Python and TS agree on positive and negative fixtures. Two matched runs step through the same episode. Verify distinct recorded, illustrative and inference-generated label handling with fixtures. Confirm existing HAR and synthetic routes, no-WebGL access, reduced motion, keyboard and compact playback. Produce static build, manifest, invite-free preview and independent acceptance log.
- **Stop/go.** Release validated traces when accessibility, source coverage, and artifact hashes match. Delay public release if scene timing or replay sampling misrepresents an observation.

## Stage 6 · Small language and hybrid agents

- **Objective and components.** Qualify local text inference and two model families, add same-model and heterogeneous roles, build fixed-cap text and adapter-based channels, and gather matched text-versus-alternative data. Stage 6 can also compare neural/hybrid endpoints on fixed protocols. Use public replay only after separate evidence is validated.
- **Dependencies.** Validated Stages 2–4 fixtures and metrics, a release-capable trace from Stage 5, both local backbones, and a frozen language-feasible task tier.
- **Technical and scientific risks.** Context or VRAM limits, model/tokenizer mismatch, data or adaptation imbalance, no useful overlapping text/latent rate range, and treating a tuned judge or prompt as a learned protocol.
- **Acceptance and deliverables.** Verify role isolation and complete wire bytes for both backbones, profile peak memory and latency, test semantic competence from canonical messages, and qualify a validation baseline. Suggested qualification is at least 90% joint success with human-authored canonical incoming messages and 80% for the optimized text pair at the 128-byte cap, both in validation, with thresholds frozen after the pilot. Publish tokenizer revisions, schedule, format, trainable parameter count, matched frontier, uncertainty and failed variants. Use H4 margins to evaluate superiority.
- **Stop/go.** If memory, text competence or a useful shared budget fails, record feasibility or null results and close the claim for that tier. Continue only after validation evidence and a preregistered matched comparison. A result favoring text is a valid endpoint.

## Stage 7 · Publication and reproducibility

- **Objective and components.** Package a reproducible local run plus a public archive covering protocols, losses, splits, metrics, cross-play, sampled traces and interpretation.
- **Dependencies.** Verified Stages 2–5 and Stage 6 only for conclusions about natural language. Library/license review for any artifacts redistributed publicly.
- **Technical and scientific risks.** Rebuild drift, inaccessible weights, metadata omissions, overclaiming language structure or hiding negative results.
- **Acceptance and deliverables.** An independent reviewer reproduces a small exemplar from a clean checkout with documented dependencies and tolerances, replays it with all digests matching where deterministic, and checks that public figures resolve to run IDs and denominators. Release an experiment card with environment/config, exact commands, tests, task limits, nulls and store locations.
- **Stop/go.** Publish the strongest warranted claim after reproducibility review. Retain uncertainty about natural language or generalization wherever a comparison remains unqualified.

## Verification and handoff

Future commands should be executable after their corresponding stage. Initial sequence is `python -m research.v2.cli doctor`, `python -m research.v2.cli generate`, `python -m pytest -q research/v2/tests`, and `python -m research.v2.cli smoke`. Evaluation, export and validation must consume explicit config and run IDs and reject incomplete artifacts. Integration adds existing HAR tests via `python -m pytest -q research/tests`, then `npm test` and `npm run build` in `web`. Each handoff records its milestone, paths, producer/consumer interface, actual command output, unmatched acceptance criteria and artifact hashes. [Interface and ownership map](ARCHITECTURE.md)
