# Research Protocol

## Questions and hypotheses

| Experiment | Question | Proposed comparison |
| --- | --- | --- |
| Language Genesis | Can two newly initialized agents learn an effective discrete protocol? | Trained self-play against uniform choice, no-message, and shuffled-message controls |
| Language Evolution | How do messages and performance change as the task changes? | Continued training on an expanded feature/task distribution versus a fresh pair on the same new distribution |
| Language Collision | Do independently trained agents coordinate? Which adaptation condition recovers performance with the least shared experience? | Frozen zero-shot cross-play, then matched-budget sender-only, receiver-only, joint, and fresh-pair training |
| Language Survival | What does a noisy channel do to performance, and how much can agents recover? | Frozen degradation curves and matched-budget adaptation for deletion and replacement, evaluated separately |

A proposed Collision hypothesis is that independently trained pairs achieve lower zero-shot cross-play accuracy than self-play, with condition-dependent recovery under adaptation. Report null and negative outcomes. Prior work studies partner coordination and learning translations between protocols. Agent Test Lab's initial contribution is a reproducible benchmark and visual inspection of clearly defined outcomes. [Other-Play](https://proceedings.mlr.press/v119/hu20a.html) · [Learning Translations](https://www.ijcai.org/proceedings/2024/5)

## Genesis pilot

1. Generate balanced synthetic objects from categorical color and shape. Use four candidate objects per episode, uniform target choice, randomized candidate order, and a binary reward for exact selection. Check that greedy candidate-position and message-independent baselines match the expected chance of 25% within sampling uncertainty.
2. Reserve color–shape combinations for a separate held-out-target evaluation. Keep a validation split for model selection and freeze final evaluation episodes before reporting. Start with a strict pilot where reserved objects are absent from both target and distractor roles during training. Check that each individual attribute appears in training and document how distractors are drawn in both evaluations.
3. Train a small MLP target encoder and a discrete sender using an initial vocabulary of 8 and fixed length of 2. Compare receiver candidates by scoring each against the encoded message. Mask target identity, target slot, data split, and example IDs from the receiver. Use the same four-way objective and evaluation protocol across controls.
4. Start with REINFORCE using a documented variance-reduction baseline. Compare Gumbel–Softmax with discrete inference if the first experiment warrants it. Use EGG as the replication reference. Before selecting an exact replication target, record its configuration, evaluation split, and comparison tolerance. Treat the local game as a baseline unless it matches the published setup. [EGG](https://github.com/facebookresearch/EGG)
5. Log initial, intermediate, and final checkpoints. Use a fixed validation rule for checkpoint selection and record all seeds and estimated uncertainty. Start with five independent seed pairs for the pilot. Choose the confirmatory sample size from pilot variability before running confirmatory experiments.

## Collision evaluation

- Train a population of independent sender–receiver pairs. Keep initialization, optimization state, and training histories separate, while matching observation space, channel, architecture, and budget. Record the source checkpoint for each agent.
- Evaluate all ordered sender-to-receiver pairs on the same frozen episodes. The matrix diagonal is self-play. The off-diagonal cells are zero-shot cross-play. Preserve directionality and summarize at the population or seed level. Treat cells sharing agents as dependent.
- Fork each adaptation condition from the same pre-collision checkpoints. Share episode budgets and evaluation intervals across conditions, including the fresh-pair control. Use a separate adaptation experience stream and evaluate on untouched episodes.
- Report recovery as a curve over environment episodes. A prespecified threshold can be 90% of the mean of the two source self-play accuracies on the same evaluation split. Mark pairs that fail to reach the threshold within the budget and report endpoint accuracy along with threshold results.
- Include shuffled-message and no-message measurements to check channel reliance. A symbol permutation that restores zero-shot accuracy is evidence consistent with a vocabulary re-labeling. More complex differences require further controls.

## Measurements

| Metric | Operational definition |
| --- | --- |
| Communication accuracy | Mean binary reward on the named evaluation split, with count |
| Generalization accuracy | Accuracy on prespecified held-out targets, shown alongside in-distribution accuracy |
| Cross-agent accuracy | Mean reward per ordered sender–receiver pairing on common frozen episodes |
| Adaptation speed | Environment episodes to the prespecified threshold, with endpoint score and runs that did not reach the threshold |
| Message entropy | Empirical Shannon entropy in bits over full token sequences, with sample size and observed support |
| Topographic similarity | Spearman correlation between pairwise attribute Hamming distances and fixed-length message Hamming distances, with sampling rule and treatment of constant distances |
| Compositionality | Compare attribute-to-token structure and held-out recombination performance. Define a quantitative probe and shuffled control before making a claim |

Separate structural probes from task success. Instances of good generalization and compositional structure need distinct evidence. [Compositionality and Generalization in Emergent Languages](https://aclanthology.org/2020.acl-main.407/) · [Emergent Communication of Generalizations](https://github.com/jayelm/emergent-generalization) · [Compositional Languages in Multi-entity Referential Games](https://aclanthology.org/2024.emnlp-main.1042/)

## Reproducibility and later data

Log source revision, runtime and dependency versions, configuration, random seeds, dataset or generator identity, exact split IDs, checkpoint identities and digests, evaluation counts, and result tables. Save replay records through the [shared contract](REPLAY-CONTRACT.md). Record sampling and projection parameters for each exported embedding. Begin with synthetic features, then consider ShapeWorld or CLEVR for controlled visual experiments, COCO or Visual Genome for later real images, and ShapeNet for geometry if needed. Confirm dataset access and redistribution terms before using external artifacts. CNNs, ViTs, or frozen DINOv2 and CLIP features are later experiment choices. Document any pretraining when interpreting how communication emerges.
