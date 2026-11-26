import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { Box, FastForward, Pause, Play, RotateCcw, StepBack, StepForward } from 'lucide-react';
import { agents } from '../agents';
import type { AgentRole } from '../agents';
import { SceneBoundary } from '../scene/SceneBoundary';
import { useReducedMotion } from '../scene/useReducedMotion';
import { boardSize, cellKey, scenarios } from './scenarios';
import type { Cell, ScenarioBoard, ScenarioFrame } from './scenarios';
import { ruleRunActive } from './scriptedLifecycle';
import type { ScriptedFrame } from './scriptedStream';
import { useScriptedRun } from './useScriptedRun';

const ScenarioScene = lazy(() => import('./ScenarioScene'));
const roles = ['sender', 'receiver'] as const;
const cells = Array.from({ length: boardSize ** 2 }, (_, i): Cell => [Math.floor(i / boardSize), i % boardSize]);

function BoardPlan({ board, frame }: { board: ScenarioBoard; frame: ScenarioFrame }) {
  const walls = new Set(board.walls.map(cellKey));
  const markers = [...board.markers, ...(frame.predictions ?? [])];
  return (
    <div className="lab-grid-map" aria-hidden="true">
      {cells.map((cell) => {
        const key = cellKey(cell);
        const marker = markers.find((item) => cellKey(item.cell) === key);
        const role = roles.find((item) => frame.actors[item] && cellKey(frame.actors[item]) === key);
        return <span key={key} className="lab-tile" data-wall={walls.has(key)} data-marker={marker?.kind}>
          {role ? <b data-agent={role}>{role === 'sender' ? '1' : '2'}</b> : marker && <i />}
        </span>;
      })}
    </div>
  );
}

function AgentPosition({ role, cell }: { role: AgentRole; cell: Cell }) {
  return <div data-agent={role}>
    <dt>{agents[role].name}</dt>
    <dd>Row {cell[0] + 1}, column {cell[1] + 1}</dd>
  </div>;
}

async function waitForRenderedFrame(arena: HTMLDivElement | null, frame: ScriptedFrame, signal: AbortSignal) {
  const deadline = performance.now() + 1600;
  while (arena?.isConnected && !signal.aborted && performance.now() < deadline) {
    const canvas = arena.querySelector('canvas');
    if (!canvas) {
      if (arena.querySelector('.lab-grid-map')) return;
    } else if (canvas.dataset.renderedSequence === String(frame.sequence) &&
      roles.every(role => {
        const cell = frame.actors[role];
        return !cell || canvas.dataset[role] === cell.map(value => value.toFixed(3)).join(',');
      })) return;
    await new Promise(resolve => window.setTimeout(resolve, 25));
  }
}

function ScenarioPlayback({ scenario }: { scenario: typeof scenarios[number] }) {
  const arena = useRef<HTMLDivElement>(null);
  const [{ index, jump }, setPlayhead] = useState({ index: 0, jump: false });
  const [playing, setPlaying] = useState(false);
  const [plan, setPlan] = useState(false);
  const [failed, setFailed] = useState(false);
  const reduceMotion = useReducedMotion();
  const fallback = useCallback(() => setFailed(true), []);
  const scriptedRun = useScriptedRun(scenario.id, async (next, signal) => {
    setPlayhead({ index: next.sequence, jump: next.sequence === 0 || next.reset === true });
    await waitForRenderedFrame(arena.current, next, signal);
  });
  const { run, cases, selected } = scriptedRun;
  const scripted = Boolean(run.header && run.frames.length);
  const frames = scripted ? run.frames : scenario.preview.frames;
  const board = scripted && run.header ? run.header.board : scenario.board;
  const last = frames.length - 1;
  const frame = frames[Math.min(index, last)];
  const scored = 'score' in frame ? frame as ScriptedFrame : undefined;
  const flatView = failed || plan;
  const receiving = ruleRunActive(run);
  const active = playing && index < last && !receiving;
  const notice = {
    idle: '',
    connecting: 'Connecting to local rule engine…',
    running: 'Receiving rule events…',
    complete: 'Rule check complete.',
    stopped: scripted ? 'Rule check stopped. You can inspect the frames received so far.' : 'Rule check stopped.',
    'timed-out': 'Connection timed out. The local rule engine did not respond. You can retry.',
    error: run.error ?? 'The rule check failed.',
  }[run.phase];
  const hasError = run.phase === 'timed-out' || run.phase === 'error';

  useEffect(() => {
    if (!active) return;
    const timer = window.setTimeout(() => setPlayhead({ index: index + 1, jump: false }), 1000);
    return () => window.clearTimeout(timer);
  }, [active, index]);

  function seek(next: number) {
    setPlaying(false);
    setPlayhead({ index: next, jump: next === 0 || Math.abs(next - index) > 1 || frame.reset === true });
  }

  function play() {
    if (active) setPlaying(false);
    else {
      if (index === last) setPlayhead({ index: 0, jump: true });
      setPlaying(true);
    }
  }

  function resetPlayhead() {
    setPlaying(false);
    setPlayhead({ index: 0, jump: true });
  }

  return (
    <section className="lab-scenario" aria-labelledby="scenario-title">
      <div className="lab-scenario-heading">
        <div>
          <h2 id="scenario-title">{scenario.title}</h2>
          <p>{scenario.objective}</p>
        </div>
        <span className="provenance"><span aria-hidden="true" />{scripted ? 'Scripted rule check' : 'Illustrative preview'}</span>
      </div>

      <div ref={arena} className="lab-visual" data-frame={frame.sequence}>
        {flatView ? <BoardPlan board={board} frame={frame} /> : (
          <SceneBoundary onFailure={fallback}>
            <Suspense fallback={<BoardPlan board={board} frame={frame} />}>
              <ScenarioScene board={board} frame={frame} snap={reduceMotion || jump || frame.reset === true}
                onFallback={fallback} />
            </Suspense>
          </SceneBoundary>
        )}
        <div className="lab-visual-tools">
          <span><Box size={15} aria-hidden="true" />{failed ? '2D fallback' : plan ? '2D map' : '3D arena'}</span>
          {!failed && <button type="button" aria-pressed={plan} onClick={() => setPlan(!plan)}>2D view</button>}
        </div>
        {frame.token && <div className="lab-token">Agent {frame.token.from === 'sender' ? '1 → 2' : '2 → 1'} <strong>{frame.token.text}</strong></div>}
      </div>

      <div className="lab-playback">
        <div className="lab-controls lab-script-controls" role="group" aria-label="Rule checks" data-phase={run.phase}>
          {cases.length > 0 && <select aria-label="Rule check case" disabled={receiving} value={selected}
            onChange={event => { scriptedRun.choose(event.currentTarget.value); resetPlayhead(); }}>
            {cases.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>}
          <button type="button" disabled={receiving} onClick={() => { resetPlayhead(); void scriptedRun.start(); }}>
            {hasError ? 'Retry rule check' : 'Run scripted check'}
          </button>
          <button type="button" disabled={!receiving} onClick={scriptedRun.stop}>Stop check</button>
          <button type="button" disabled={run.phase === 'idle'}
            onClick={() => { scriptedRun.reset(); resetPlayhead(); }}>Reset check</button>
          {notice && <span role={hasError ? 'alert' : 'status'}>{notice}</span>}
        </div>
        <div className="lab-controls" role="group" aria-label="Playback controls">
          <button type="button" onClick={play} disabled={receiving} className="lab-primary">
            {active ? <Pause size={16} aria-hidden="true" /> : index === last ? <RotateCcw size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
            {active ? 'Pause playback' : scripted ? 'Play rule frames' : index === last ? 'Replay preview' : 'Play preview'}
          </button>
          <button type="button" aria-label="Previous frame" onClick={() => seek(index - 1)} disabled={index === 0 || receiving}>
            <StepBack size={17} aria-hidden="true" />
          </button>
          <button type="button" aria-label="Next frame" onClick={() => seek(index + 1)} disabled={index === last || receiving}>
            <StepForward size={17} aria-hidden="true" />
          </button>
          <button type="button" aria-label="Reset playback" onClick={() => seek(0)} disabled={(index === 0 && !active) || receiving}>
            <RotateCcw size={17} aria-hidden="true" />
          </button>
        </div>
        <label className="lab-scrub">
          <span><FastForward size={15} aria-hidden="true" />
            {receiving ? (scripted ? `Frame ${index + 1} · receiving` : 'Waiting for first frame') : `Frame ${index + 1} of ${frames.length}`}
          </span>
          <input type="range" aria-label="Playback frame" aria-valuetext={frame.label}
            min={0} max={last} value={index} disabled={receiving} onChange={(event) => seek(Number(event.currentTarget.value))} />
        </label>
      </div>

      <div className="lab-inspection">
        <div className="lab-current" role="status" aria-live="polite">
          <h3>{frame.label}</h3>
          <p>{frame.detail}</p>
          {scored && <p data-score={scored.score.value} data-outcome={scored.status}>
            Score <strong>{scored.score.value}</strong> · {scored.score.unit} · {scored.status === 'timeout' ? 'Scenario timed out' : scored.status}
          </p>}
          <dl className="lab-positions">
            {roles.map((role) => {
              const cell = frame.actors[role];
              return cell && <AgentPosition key={role} role={role} cell={cell} />;
            })}
          </dl>
        </div>
        <dl className="lab-design">
          <div><dt>Comparison</dt><dd>{scenario.control}</dd></div>
          <div><dt>What we measure</dt><dd>{scenario.measure}</dd></div>
        </dl>
      </div>
    </section>
  );
}

export function ScenarioLab() {
  const [selected, setSelected] = useState(scenarios[0].id);
  const scenario = scenarios.find(({ id }) => id === selected) ?? scenarios[0];

  return (
    <main id="main-content" className="page lab-page" tabIndex={-1}>
      <div className="intro lab-intro">
        <div>
          <h1>Test laboratory</h1>
          <p>Select a scenario to inspect its protocol and step through an illustrative example.</p>
        </div>
        <p className="lab-lock" role="status">Agent execution paused</p>
      </div>
      <div className="lab-layout">
        <section className="lab-menu" aria-labelledby="scenario-list-title">
          <h2 id="scenario-list-title">Test scenarios</h2>
          {scenarios.map(({ id, title }) => (
            <button type="button" key={id} aria-pressed={scenario.id === id} onClick={() => setSelected(id)}>
              {title}
            </button>
          ))}
        </section>
        <ScenarioPlayback key={scenario.id} scenario={scenario} />
      </div>
    </main>
  );
}
