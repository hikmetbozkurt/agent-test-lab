# Agent Test Lab

A 3D test lab for AI agent behavior, with reproducible scenarios and step-by-step playback.

Use the lab to see how an action becomes an observable result. Six scenarios cover solo problem solving, trial-and-error learning, detecting another agent, cooperation, communication, and self and partner modeling.

![Agent Test Lab’s Agent Chamber with both production 3D sculptures](docs/ui-preview/agent-chamber.jpg)

## What you can try

- **Test laboratory** · Run predefined actions through the rules and inspect the synchronized 3D or 2D view, timeline, and score.
- **Agent chamber** · Inspect both production sculptures and their schematic brain networks.
- **Research archive** · Replay recorded UCI HAR evaluations. The lab labels illustrative previews and scripted checks separately. Live policy execution is paused.

```mermaid
flowchart LR
  A["Scenario manifest + scripted actions"] --> B["Python rule engine"]
  B --> C["Validated event stream"]
  C --> D["React playback"]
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

Select a case and choose **Run scripted check**. **Stop check** keeps the frames received so far. **Reset check** returns to the initial preview. The Python service uses the standard library and defaults to loopback port 4175. To change it, pass `--port` to Python and set `AGENT_TEST_LAB_PORT` to the same value before starting Vite.

## Development

**Stack** · React, TypeScript, Vite, Three.js, and React Three Fiber for the browser. Python for deterministic scenario rules and PyTorch for separate research experiments. Production 3D assets use glTF/GLB.

Run `npm test` and `npm run build` in `web`. With pytest installed, run the model-free checks from the repository root:

```sh
python -m pytest -q research/v2/tests/test_scripted_lab.py research/v2/tests/test_scenario_rules.py research/v2/tests/test_solo.py
```

[Scenario protocol](docs/TEST_PROTOCOL.md) · [Research archive data](web/public/research/har-replay.json) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
