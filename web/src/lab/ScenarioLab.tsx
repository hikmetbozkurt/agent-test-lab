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

function BoardPlan({ board, frame, soloSecond, reversed }: { board: ScenarioBoard; frame: ScenarioFrame; soloSecond: boolean; reversed: boolean }) {
  const walls = new Set(board.walls.map(cellKey));
  const markers = [...board.markers, ...(frame.predictions ?? [])];
  return (
    <div className="lab-grid-map" data-rendered-sequence={frame.sequence} aria-hidden="true">
      {cells.map((cell) => {
        const key = cellKey(cell);
        const matching = markers.filter((item) => cellKey(item.cell) === key);
        const marker = matching.find(item => item.kind === 'prediction') ?? matching[0];
        const role = roles.find((item) => frame.actors[item] && cellKey(frame.actors[item]) === key);
        const visibleRole = role && (reversed ? (role === 'sender' ? 'receiver' : 'sender') : soloSecond ? 'receiver' : role);
        return <span key={key} className="lab-tile" data-wall={walls.has(key)} data-marker={marker?.kind}>
          {visibleRole && <b data-agent={visibleRole}>{visibleRole === 'sender' ? '1' : '2'}</b>}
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
      if (arena.querySelector('.lab-grid-map')?.getAttribute('data-rendered-sequence') === String(frame.sequence)) return;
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
  const [seed, setSeed] = useState('17');
  const [plan, setPlan] = useState(false);
  const [failed, setFailed] = useState(false);
  const reduceMotion = useReducedMotion();
  const fallback = useCallback(() => setFailed(true), []);
  const scriptedRun = useScriptedRun(scenario.id, async (next, signal) => {
    setPlayhead({ index: next.sequence, jump: next.sequence === 0 || next.reset === true });
    await waitForRenderedFrame(arena.current, next, signal);
  });
  const { run, cases, selected } = scriptedRun;
  const { frames, header } = run;
  const hasFrames = frames.length > 0;
  const modelRun = header?.source === 'inference-generated';
  const soloSecond = header?.agentId === 2;
  const reversed = header?.roleOrderReversed === true;
  const soloSelected = selected === 'agent-1-live' ? 'Agent 1' : selected === 'agent-2-live' ? 'Agent 2' : undefined;
  const invalidSeed = !/^\d+$/.test(seed) || Number(seed) > 2147483647;
  const last = frames.length - 1;
  const frame = frames[Math.min(index, last)];
  const board = header?.board;
  const flatView = failed || plan;
  const receiving = ruleRunActive(run);
  const active = playing && index < last && !receiving;
  const notice = {
    idle: '',
    connecting: 'Connecting to the local lab service…',
    running: 'Showing policy decisions as they arrive…',
    complete: 'Run complete.',
    stopped: hasFrames ? 'Run stopped. You can inspect the frames received so far.' : 'Run stopped.',
    'timed-out': 'Connection timed out. The local lab service did not respond. You can retry.',
    error: run.error ?? 'The live run failed.',
  }[run.phase];
  const hasError = run.phase === 'timed-out' || run.phase === 'error';

  useEffect(() => {
    if (!active) return;
    const timer = window.setTimeout(() => setPlayhead({ index: index + 1, jump: false }), 1000);
    return () => window.clearTimeout(timer);
  }, [active, index]);

  function seek(next: number) {
    setPlaying(false);
    setPlayhead({ index: next, jump: next === 0 || Math.abs(next - index) > 1 || frame?.reset === true });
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
        {header && <span className="provenance"><span aria-hidden="true" />
          {modelRun ? 'Inference-generated · ' : ''}{header.policy}
        </span>}
      </div>

      <div className="lab-controls lab-script-controls" role="group" aria-label="Live run" data-phase={run.phase}>
        {cases.length > 0 && <select aria-label="Run policy or condition" disabled={receiving} value={selected}
          onChange={event => { scriptedRun.choose(event.currentTarget.value); resetPlayhead(); }}>
          {cases.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
        </select>}
        <label className="lab-seed">
          Seed
          <input aria-label="Run seed" type="number" min="0" max="2147483647" step="1" value={seed}
            disabled={receiving} onChange={event => setSeed(event.currentTarget.value)} />
        </label>
        <button className="lab-primary" type="button" disabled={receiving || invalidSeed}
          onClick={() => { resetPlayhead(); void scriptedRun.start(seed); }}>
          {soloSelected ? (hasError ? 'Retry ' : 'Run ') + soloSelected : (hasError ? 'Retry live run' : 'Run live test')}
        </button>
        <button type="button" disabled={!receiving} onClick={scriptedRun.stop}>Stop run</button>
        <button type="button" disabled={run.phase === 'idle'}
          onClick={() => { scriptedRun.reset(); resetPlayhead(); }}>Reset run</button>
        {notice && <span role={hasError ? 'alert' : 'status'}>{notice}</span>}
      </div>

      <div ref={arena} className="lab-visual" data-frame={frame?.sequence}>
        {board && frame ? <>
          {flatView ? <BoardPlan board={board} frame={frame} soloSecond={soloSecond} reversed={reversed} /> : (
            <SceneBoundary onFailure={fallback}>
              <Suspense fallback={<BoardPlan board={board} frame={frame} soloSecond={soloSecond} reversed={reversed} />}>
                <ScenarioScene board={board} frame={frame} snap={reduceMotion || jump || frame.reset === true}
                  onFallback={fallback} soloSecond={soloSecond} reversed={reversed} />
              </Suspense>
            </SceneBoundary>
          )}
          <div className="lab-visual-tools">
            <span><Box size={15} aria-hidden="true" />{failed ? '2D fallback' : plan ? '2D map' : '3D arena'}</span>
            {!failed && <button type="button" aria-pressed={plan} onClick={() => setPlan(!plan)}>2D view</button>}
          </div>
          {frame.token && <div className="lab-token">Agent {frame.token.from === 'sender' ? '1 → 2' : '2 → 1'} <strong>{frame.token.text}</strong></div>}
        </> : <p className="lab-arena-empty">{receiving ? 'Waiting for the first live frame…' : 'Start a run to see the arena and agent decisions.'}</p>}
      </div>

      {frame && <div className="lab-playback">
        <div className="lab-controls" role="group" aria-label="Playback controls">
          <button type="button" onClick={play} disabled={receiving} className="lab-primary">
            {active ? <Pause size={16} aria-hidden="true" /> : index === last ? <RotateCcw size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
            {active ? 'Pause playback' : 'Play run frames'}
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
            {receiving ? (hasFrames ? `Frame ${index + 1} · receiving` : 'Waiting for first frame') : `Frame ${index + 1} of ${frames.length}`}
          </span>
          <input type="range" aria-label="Playback frame" aria-valuetext={frame.label}
            min={0} max={last} value={index} disabled={receiving} onChange={(event) => seek(Number(event.currentTarget.value))} />
        </label>
      </div>}

      <div className="lab-inspection">
        {frame && <div className="lab-current" role="status" aria-live="polite">
          <h3>{frame.label}</h3>
          <p>{frame.detail}</p>
          <p data-score={frame.score.value} data-outcome={frame.status}>
            Score <strong>{frame.score.value}</strong> · {frame.score.unit} · {frame.status === 'timeout' ? 'Scenario timed out' : frame.status}
          </p>
          {frame.navigation && <p>
            Moves {frame.navigation.moves} · blocked {frame.navigation.blockedMoves} · shortest route {frame.navigation.shortestPath}
            {frame.status === 'success' && ' · excess moves ' + (frame.navigation.moves - frame.navigation.shortestPath)}
          </p>}
          <p>Run seed {header?.seed}{header?.map && ' · held-out map ' + header.map}
            {header?.trainingSeed !== undefined && ' · head training seed ' + header.trainingSeed}
            {header?.checkpoint && ' · checkpoint ' + header.checkpoint.slice(0, 12)}
            {header?.partnerSeed !== undefined && ' · receiver training seed ' + header.partnerSeed}
            {header?.observationProtocol && ' · protocol ' + header.observationProtocol.slice(0, 12)}
          </p>
          {frame.predictions && <ul className="lab-predictions">
            {frame.predictions.map(({ label, cell }) => (
              <li key={label}>{label}: row {cell[0] + 1}, column {cell[1] + 1}</li>
            ))}
          </ul>}
          <dl className="lab-positions">
            {roles.map((role) => {
              const cell = frame.actors[role];
              return cell && <AgentPosition key={role} role={reversed ? (role === 'sender' ? 'receiver' : 'sender') : soloSecond ? 'receiver' : role} cell={cell} />;
            })}
          </dl>
        </div>}
        <dl className="lab-design">
          <div><dt>Study comparison</dt><dd>{scenario.control}</dd></div>
          <div><dt>Study measures</dt><dd>{scenario.measure}</dd></div>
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
          <p>Select a scenario and start a live run to see each decision and its outcome.</p>
        </div>
        <p className="lab-lock" role="status">Agent runs require a manual start</p>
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
