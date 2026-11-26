# Replay Contract

Version 1 is a proposed JSON interface for fixed-length Language Genesis episodes. The frontend validates it at load time. The research exporter validates the same constraints before publishing. A future version can add populations, receiver-visible corruptions, variable lengths, and richer telemetry once their semantics are defined.

## Document fields

| Field | Type and meaning |
| --- | --- |
| `schemaVersion` | Literal integer `1` |
| `runId` | Stable nonempty string |
| `experiment` | Literal `genesis` |
| `provenance.kind` | `illustrative` or `recorded` |
| `provenance.split`, `provenance.checkpointId` | Nonempty strings required for recorded runs |
| `provenance.seed` | Nonnegative integer required for recorded runs |
| `provenance.artifactDigest` | Recorded source evaluation artifact digest, formatted as `sha256:` followed by 64 lowercase hex digits |
| `config.vocabularySize`, `config.messageLength` | Positive safe integers |
| `episodes` | Nonempty array in playback order |

For illustrative provenance, omit recorded-only fields. Within version 1, consumers can ignore additional fields. Reject missing required fields, invalid values, inconsistent references, empty episode lists, and unsupported versions before starting playback.

## Episode fields

| Field | Type and meaning |
| --- | --- |
| `id` | Nonempty string, unique within run |
| `candidates` | Ordered array of four objects, each with nonempty string `id`, `color`, and `shape`. IDs and color–shape pairs are unique within the episode |
| `targetId` | ID of the object visible to the sender as the target |
| `tokenIds` | Exactly `config.messageLength` zero-based integer token IDs, each less than `config.vocabularySize` |
| `selectedId` | ID of the receiver's choice |
| `reward` | Integer `1` when the selection equals the target, otherwise `0` |

The browser can see both roles for explanation. For research input tensors the sender sees only the target attributes, while the receiver sees the candidates and the message. Candidate IDs serve as display and validation keys. Render a human-readable token ID as `T` followed by the zero-based ID. Preserve the raw ID and keep semantic annotations separate from the token label.

## Fixture and playback conventions

Use four sample episodes with the same candidate order and IDs for `red-cube`, `blue-cube`, `red-sphere`, and `blue-sphere`. Use vocabulary size 8 and length 2. Set run ID to `genesis-demo-v1` and mark it illustrative.

| ID | Target | Token IDs | Selection | Reward |
| --- | --- | --- | --- | --- |
| `e1` | red-cube | 7, 3 | blue-cube | 0 |
| `e2` | blue-sphere | 2, 5 | blue-sphere | 1 |
| `e3` | red-sphere | 7, 5 | red-sphere | 1 |
| `e4` | blue-cube | 2, 3 | red-cube | 0 |

Display an episode's reward directly and label any aggregate as computed over the loaded replay sample. The sample's mean reward is 2/4. Recorded replays may use a curated subset. Aggregates over that subset carry the sample denominator, and any full-split summary belongs in its own versioned analysis artifact. A checkpoint records the parameter state for a replay. Export separate version 1 runs for separate checkpoints.

Future analysis artifacts should state their version, parent run ID, evaluation split, checkpoint, computation method, coverage, and digest. Version 1 assumes a clean channel. Record sent and delivered events separately when adding corruption to the contract.

## Recorded UCI HAR variant

The Phase 6 exporter uses the discriminator `experiment: "har-cross-modal"` with `schemaVersion: 1`. This variant uses four ordered sensor-window references in `candidates`, each with an official-test row ID and activity name. The activity names serve the replay inspector. Every episode includes the held-out participant ID, distractor class, zero-based correct and predicted indices, the predicted class's softmax confidence, and the outcome. `event` is an existing `CommunicationEvent`; its role IDs, symbolic token IDs, and display clock pass directly to the scene. Event times start at zero for each independently inspectable episode. The wave animation and graph-node highlight represent presentation, while tokens and choices come from frozen inference. `anchors` binds the existing role addresses to each production graph's anchor and stable visual node ID.

The recorded provenance includes the checkpoint and evaluation artifact SHA-256 values and the official split. `metrics` describes the full evaluation for the replay's checkpoint pair. The displayed examples are a deterministic subset stratified by direction, difficulty, and outcome. The original illustrative variant and the synthetic signal demo remain separate.
