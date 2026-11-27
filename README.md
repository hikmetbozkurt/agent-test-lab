# Agent Test Lab

A 3D test lab for AI agent behavior, with reproducible scenarios and step-by-step playback.

Use the lab to see how an action becomes an observable result. Six scenarios cover solo problem solving, trial-and-error learning, detecting another agent, cooperation, communication, and self and partner modeling.

![Agent Test Lab’s Agent Chamber with both production 3D sculptures](docs/ui-preview/agent-chamber.jpg)

## What you can try

- **Test laboratory** · Watch a policy choose actions during a run and inspect the synchronized 3D or 2D view, timeline, and score.
- **Agent chamber** · Inspect both production sculptures and their schematic brain networks.
- **Research archive** · Replay recorded UCI HAR evaluations. Live lab runs identify the policy that produced the decisions.

```mermaid
flowchart LR
  A["Scenario + runtime policy"] --> B["Python rule engine"]
  B --> C["Validated event stream"]
  C --> D["React live view and playback"]
  D --> E["3D arena / 2D map"]
  D --> F["Timeline and score"]
```

## Run locally

Use Node.js 22.18+ and Python 3.12+. From the repository root, start the rule service in one terminal:

```sh
python -m research.v2.scripted_lab
```

In a second terminal, start the UI and open the URL printed by Vite:

```sh
cd web
npm ci
npm run dev
```

Select a policy or condition and choose **Run live test**. The arena shows the initial state when the first frame arrives, then displays attempts, moves, blocked actions, messages, predictions, and outcomes as applicable. **Stop run** keeps received frames for playback. **Reset run** clears the arena. Use the same seed to reproduce a reference-policy run.

The six interactive scenarios use navigation baselines, online tabular Q-learning or its frozen control, a contingency-probe policy, pad-assignment policies, a tabular messaging pair or fixed-code control, and transition-history predictors. These runs demonstrate individual outcomes. The study protocol defines the larger matched evaluations required to draw research conclusions.

The Python service uses the standard library and defaults to loopback port 4175. To change it, pass `--port` to Python and set `AGENT_TEST_LAB_PORT` to the same value before starting Vite.

## Manual model runs

The optional local pilot directory needs its training report and both checkpoints. With the project Python dependencies installed, create a fresh local pilot if you do not already have one. Use a directory that does not exist yet.

```powershell
python -m research.v2.solo_study --output research/runs/archive-v2-solo-pilot-01
```

The base lab starts without checkpoints. To enable the archived pair and the trained task heads, use the local files below. The next section shows how to produce the task-head checkpoints.

```powershell
$pilot = 'research/runs/archive-v2-solo-pilot-01'
$study = 'research/runs/paired-evaluation-v3'
python -m research.v2.scripted_lab --solo-pilot $pilot --pair-adapters "$study/heads-17.pt"
```

Start Vite as above. In **Solo problem solving**, use the same **Run seed** for both agents to select the same unseen map. Seed 17 selects the first map. The two networks share a GRU architecture but have independent initialization, training seeds, and weights.

In **Cooperation and division of work**, the evaluator assigns complementary pads. The two learned movement heads independently choose directions from each agent's current position, assigned pad, and walls. Select swapped roles to exchange starts and target assignments. Rule-based controls stay available.

In **Learned communication**, Agent 1 receives the private binary target and emits a two-bit symbol. Agent 2 receives only the delivered symbol or the erasure indicator and chooses a candidate. The UI shows the sent symbol, actual delivery, decision and outcome. The fixed-code and tabular cases remain available. The task heads reuse the frozen solo encoders and are trained separately for their tasks.

## Reproduce the paired study

Run from the repository root. Use an empty output directory for a new study.

```powershell
$pilot = 'research/runs/archive-v2-solo-pilot-01'
$study = 'research/runs/paired-evaluation-v3'
foreach ($seed in 17, 41, 73, 101, 137) {
    python -m research.v2.pair_training --solo-pilot $pilot --seed $seed --output "$study/heads-$seed.pt"
}
python -m research.v2.pair_study --solo-pilot $pilot --adapter-directory $study --output "$study/report.json"
```

The report contains per-map solo results, per-role-order cooperation outcomes and collisions, matched clean/erased communication choices, and learning curves from five training seeds. The two archived solo checkpoints each represent one training run. Excess navigation steps are calculated only for success. The learning policy is evaluated at 0, 4,096, 8,192, and 16,384 training transitions on the same unseen set, against frozen and matched shuffled-feedback controls. These are descriptive pilot results. Cooperation uses two layouts and assigned roles, and the communication models see candidate indices only. Keep checkpoints and detailed run output in the local ignored runs directory.

## Reproduce the independent observation study

From the repository root, use the five frozen movement and communication checkpoints from the paired study.

```powershell
$pilot = 'research/runs/archive-v2-solo-pilot-01'
$pair = 'research/runs/paired-evaluation-v3'
$evaluation = 'research/runs/observation-study-v1'
foreach ($seed in 17, 41, 73, 101, 137) {
    python -m research.v2.observer_training --solo-pilot $pilot --pair-adapters "$pair/heads-$seed.pt" --output "$evaluation/observers-$seed.pt"
}
python -m research.v2.observer_study --solo-pilot $pilot --partner-directory $pair --observer-directory $evaluation --output "$evaluation/report.json"
```

To view the neural observation cases and cross-play in the browser, start the service below. Start Vite as described in [Run locally](#run-locally).

```powershell
python -m research.v2.scripted_lab --solo-pilot $pilot --pair-adapters "$pair/heads-17.pt" --observer-heads "$evaluation/observers-17.pt" --cross-partner "$pair/heads-41.pt"
```

Use the scenario's policy dropdown to select self-selected pads, PyTorch contingency judgment, PyTorch predictions, or cross-trained partners. The run seed controls the trial. Read the [study protocol](docs/TEST_PROTOCOL.md#independent-observation-study) for the controls and interpretation.

## Development

**Stack** · React, TypeScript, Vite, Three.js, and React Three Fiber for the browser. Python for deterministic scenario rules and PyTorch for separate research experiments. Production 3D assets use glTF/GLB.

Run `npm test` and `npm run build` in `web`. With pytest installed, run the model-free checks from the repository root:

```sh
python -m pytest -q research/v2/tests/test_scripted_lab.py research/v2/tests/test_scenario_rules.py research/v2/tests/test_solo.py
```

[Scenario protocol](docs/TEST_PROTOCOL.md) · [Pilot results](docs/OBSERVATION_RESULTS.md) · [Research archive data](web/public/research/har-replay.json) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
