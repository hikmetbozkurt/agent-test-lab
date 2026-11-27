# Agent Test Lab pilot results

The observations below summarize two local evaluations. The [protocol](TEST_PROTOCOL.md) defines the cases and controls. The [README](../README.md) provides commands to regenerate the checkpoints and detailed trial records.

| Evaluation | Measured result |
| --- | --- |
| Solo navigation | On the same 96 unseen maps, both independently trained agents solved 84 maps and timed out on 12. Mean blocked moves were 1.36 for Agent 1 and 0.96 for Agent 2. Mean excess moves on successful routes were 2.18 and 1.75. |
| Learning replication | Across 10 new seeds and 100 unseen maps, mean success rose from 14.9% at 8,192 transitions to 27.8% at 16,384. Two seeds declined. The paired change was +12.9 percentage points, with a 95% paired bootstrap interval from +2.2 to +24.3 points. |
| Independent assignment | The two agents completed 31 of 40 runs, with duplicate pad choices in 4. Evaluator-assigned pads yielded 35 of 40 successes. The independent nearest-pad rule yielded 20 of 40. |
| Detecting a responsive partner | Both neural observer roles and the timing reference reached 85.9% balanced accuracy. The yoked control drew a false alarm in 28.1% of trials. |
| Predicting movement under an intervention | After the capability change, the history-based model reached 82.2% exact-cell accuracy for self and 34.1% for the partner. The last-position reference reached 93.8% for both on the controlled action schedule. |
| Message transfer | On four new candidate layouts, clean-channel success was 100% in 320 same-training trials and 45% in 1,280 cross-training trials. The communication policies use candidate indices. |

The solo comparison covers two archived policies. The other model results are descriptive pilots with a limited number of independent layouts, schedules and training seeds. Matching a control should be interpreted as comparable measured performance under the stated conditions.
