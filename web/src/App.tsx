import { lazy, Suspense, useCallback, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import {
  ArrowLeft, ArrowRight, Archive, Box, ChevronDown, FlaskConical, Minus, Orbit, Pause, Plus, RotateCcw, RotateCw,
} from 'lucide-react';
import { agents } from './agents';
import type { AgentRole } from './agents';
import { SceneBoundary } from './scene/SceneBoundary';
import { useReducedMotion } from './scene/useReducedMotion';
import { SignalPreview } from './scene/communication/SignalPreview';
import { initialPreview } from './scene/communication/previewState';
import type { FrameReport } from './scene/FrameDiagnostics';
import type { AssetStatus, SculptureView } from './scene/ObservatoryScene';
import { ResearchPlayback, useResearchPlayback } from './replay/ResearchPlayback';
import { ScenarioLab } from './lab/ScenarioLab';

const ObservatoryScene = lazy(() => import('./scene/ObservatoryScene'));
const roles = ['sender', 'receiver'] as const;
const turnStep = Math.PI / 6;
const flags = new URLSearchParams(window.location.search);
const researchMode = flags.has('research');
const devPreview = !researchMode && flags.has('signal-preview');
const diagnostics = flags.has('diagnostics');
const currentView = researchMode ? 'research' : devPreview ? 'demo'
  : flags.has('chamber') || diagnostics ? 'chamber' : 'lab';
const destinations = [
  { id: 'lab', href: './', label: 'Test laboratory', icon: FlaskConical },
  { id: 'chamber', href: '?chamber', label: 'Agent chamber', icon: Box },
  { id: 'research', href: '?research', label: 'Research archive', icon: Archive },
] as const;
const resetAngles = { sender: 0, receiver: 0 };
const resetZoom = { ...resetAngles, overview: 0 };
const initialAssets = { sender: 'loading', receiver: 'loading' } as const;
const idleAgents = { sender: 'Idle', receiver: 'Idle' };
const limitOffset = (value: number) => Math.max(-0.75, Math.min(0.75, value));

function SculptureViews() {
  const prefersReducedMotion = useReducedMotion();
  const [paused, setPaused] = useState(false);
  const [showBrainNetwork, setShowBrainNetwork] = useState(true);
  const research = useResearchPlayback(researchMode, paused);
  const [angles, setAngles] = useState(resetAngles);
  const [offsets, setOffsets] = useState(resetAngles);
  const [viewRevision, setViewRevision] = useState(0);
  const [zooms, setZooms] = useState(resetZoom);
  const [view, setView] = useState<SculptureView>('paired');
  const [preview, setPreview] = useState(initialPreview);
  const [report, setReport] = useState<FrameReport>();
  const [activation, setActivation] = useState(idleAgents);
  const [assetStatuses, setAssetStatuses] = useState<Record<AgentRole, AssetStatus>>(initialAssets);
  const drag = useRef<{ id: number; start: number; angles: typeof resetAngles; offset: number;
    role: AgentRole | null; translate: boolean; moved: boolean } | null>(null);
  const suppressClick = useRef(false);
  const [selected, setSelected] = useState<AgentRole | null>(null);
  const [sceneFailure, setSceneFailure] = useState<'unavailable' | 'context-lost' | null>(null);
  const selectAgent = useCallback((role: AgentRole) => setSelected(role), []);
  const updateAsset = useCallback((slot: AgentRole, status: AssetStatus) => {
    setAssetStatuses((previous) => ({ ...previous, [slot]: status }));
  }, []);
  const updateActivation = useCallback((slot: AgentRole, text: string) => {
    setActivation((previous) => ({ ...previous, [slot]: text }));
  }, []);
  const onContextLost = useCallback(() => {
    setReport(undefined);
    setActivation(idleAgents);
    setSceneFailure('context-lost');
  }, []);
  const onUnavailable = useCallback(() => setSceneFailure('unavailable'), []);
  const still = prefersReducedMotion || paused;
  const sceneUnavailable = sceneFailure !== null;
  const focus = selected ?? 'overview';
  const zoom = zooms[focus];
  const unsettled = roles.filter((role) => assetStatuses[role] !== 'ready');
  const agentsReady = unsettled.length === 0 && !sceneUnavailable;

  function changeZoom(amount: number) {
    setZooms((previous) => ({ ...previous, [focus]: Math.min(1, Math.max(0, previous[focus] + amount)) }));
  }

  function position(role: AgentRole, value: number) {
    setOffsets((previous) => ({ ...previous, [role]: limitOffset(value) }));
  }

  function changeView(next: SculptureView) {
    setView(next);
    setAngles(resetAngles);
    setViewRevision((value) => value + 1);
  }

  function rotate(base: typeof resetAngles, change: number, role: AgentRole | null) {
    return {
      sender: base.sender + (role !== 'receiver' ? change : 0),
      receiver: base.receiver + (role !== 'sender' ? change : 0),
    };
  }

  function startDrag(event: PointerEvent<HTMLDivElement>) {
    suppressClick.current = false;
    if (sceneUnavailable || event.button !== 0 || !(event.target instanceof HTMLCanvasElement)) return;
    drag.current = { id: event.pointerId, start: event.clientX, angles, offset: selected ? offsets[selected] : 0,
      role: selected, translate: event.shiftKey && selected !== null, moved: false };
  }

  function moveDrag(event: PointerEvent<HTMLDivElement>) {
    const current = drag.current;
    if (!current || current.id !== event.pointerId) return;
    const difference = event.clientX - current.start;
    if (!current.moved && Math.abs(difference) < 5) return;
    if (!current.moved) {
      current.moved = true;
      suppressClick.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    if (current.translate && current.role) position(current.role, current.offset + difference * 0.007);
    else setAngles(rotate(current.angles, difference * 0.009, current.role));
  }

  return (
      <main id="main-content" className="page" tabIndex={-1}>
        <div className="intro">
          <div>
            <h1>{researchMode ? 'Recorded research' : devPreview ? 'Synthetic demo' : 'Agent chamber'}</h1>
            <p>{researchMode ? 'Follow messages from agents evaluated on held-out UCI HAR participants.'
              : devPreview ? 'Send a test message in either direction and inspect the exchange.'
                : 'Inspect the two agent sculptures and their schematic brain networks.'}</p>
          </div>
          <div className="intro-meta">
            <span className="provenance"><span aria-hidden="true" />
              {researchMode ? 'Recorded evaluation' : devPreview ? 'Synthetic events' : 'Illustrative view'}
            </span>
            {researchMode && <a href="#research-playback">Go to replay <span aria-hidden="true">↓</span></a>}
            {devPreview && <a href="#signal-preview">Go to demo controls <span aria-hidden="true">↓</span></a>}
          </div>
        </div>

        <section className="observer" aria-label="Agent sculpture viewer">
          <div className="chamber-heading">
            <h2><Box size={17} aria-hidden="true" />3D sculptures</h2>
            {agentsReady && <span className="viewer-ready"><span aria-hidden="true" />2 sculptures loaded</span>}
          </div>
          <div className="stage">
            <div className="viewport" onPointerDown={startDrag} onPointerMove={moveDrag}
              onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}
              onPointerLeave={() => { if (!drag.current?.moved) drag.current = null; }}
              onClickCapture={(event) => {
                if (suppressClick.current) { suppressClick.current = false; event.stopPropagation(); }
              }}>
              <div className="canvas">
                {sceneFailure ? (
                  <div className="scene-message">
                    <p role="status">{sceneFailure === 'context-lost'
                      ? 'The connection to the 3D viewer was lost.'
                      : 'The 3D viewer is unavailable. Agent profiles are available below.'}</p>
                    {sceneFailure === 'context-lost' ? (
                      <button type="button" onClick={() => { setAssetStatuses(initialAssets); setSceneFailure(null); }}>Reload viewer</button>
                    ) : (
                      <button type="button" onClick={() => window.location.reload()}>Reload page</button>
                    )}
                  </div>
                ) : (
                  <SceneBoundary onFailure={onUnavailable}>
                    <Suspense fallback={<p className="scene-message" role="status">Loading 3D viewer…</p>}>
                      <ObservatoryScene angles={angles} offsets={offsets} viewRevision={viewRevision}
                        selected={selected} still={still} view={view} zoom={zoom} showBrainNetwork={showBrainNetwork}
                        communication={research.communication} preview={devPreview ? preview : undefined}
                        onReport={diagnostics ? setReport : undefined} onSelect={selectAgent}
                        onAssetStatus={updateAsset} onActivation={devPreview ? updateActivation : undefined}
                        onContextLost={onContextLost} onUnavailable={onUnavailable} />
                    </Suspense>
                  </SceneBoundary>
                )}
                {!sceneFailure && unsettled.length > 0 && <div className="asset-status" role="status">
                  {unsettled.map((role) => <div key={role}>{assetStatuses[role] === 'loading'
                    ? `Loading ${agents[role].name}…` : `${agents[role].name} could not load.`}</div>)}
                  {unsettled.some((role) => assetStatuses[role] === 'error') &&
                    <button type="button" onClick={() => window.location.reload()}>Reload page</button>}
                </div>}
              </div>
              <div className="scene-legend" aria-hidden="true">
                {roles.map((role) => <span key={role} data-agent={role}>{agents[role].callSign}</span>)}
              </div>
            </div>
            <div className="scene-caption">
              <p>3D visualization <span aria-hidden="true">·</span> Illustrative pathways</p>
              <p>Drag to rotate <span aria-hidden="true">·</span>
                <span className="desktop-gesture">Right-drag to orbit</span>
                <span className="touch-gesture">Pinch to zoom</span>
              </p>
            </div>
          </div>
          <aside className="inspector" aria-label="Agent inspection and view controls">
            <section className="profiles" id="agent-profiles" aria-labelledby="profiles-heading">
              <h3 id="profiles-heading">Inspect agents</h3>
              <div className="agent-records">
                {roles.map((role) => {
                  const agent = agents[role];
                  const open = selected === role;
                  const detailId = role + '-details';
                  return (
                    <article key={role} className="agent-record" data-agent={role}>
                      <h4>
                        <button type="button" aria-expanded={open} aria-controls={detailId}
                          onClick={() => setSelected(open ? null : role)}>
                          <span className="agent-code">{agent.callSign}</span>
                          <span className="agent-heading"><strong>{agent.name}</strong>
                            <span>{role === 'sender' ? 'Cyan network' : 'Amber network'}</span></span>
                          <ChevronDown className="expand-mark" aria-hidden="true" />
                        </button>
                      </h4>
                      <p id={detailId} hidden={!open}>{agent.description}</p>
                    </article>
                  );
                })}
              </div>
            </section>
            <section className="scene-toolbar" aria-labelledby="view-heading">
              <div className="section-heading">
                <h3 id="view-heading">View controls</h3>
                <button className="text-button" type="button" disabled={sceneUnavailable}
                  onClick={() => { changeView('paired'); setZooms(resetZoom); setOffsets(resetAngles); }}>Reset view</button>
              </div>
              <div className="view-controls inspector-controls" aria-label="3D view controls" role="group">
                <div className="control-set camera-presets" aria-label="Viewing angle" role="group">
                  {([['paired', 'Paired'], ['front', 'Front'], ['side', 'Profile']] as const).map(([preset, label]) => (
                    <button key={preset} type="button" aria-pressed={view === preset} disabled={sceneUnavailable}
                      onClick={() => changeView(preset)}>{label}</button>
                  ))}
                </div>
                <div className="transform-controls">
                  <div className="control-field">
                    <span>Rotate</span>
                    <div className="control-set" aria-label="Rotate" role="group">
                      <button type="button" className="icon-button" aria-label="Rotate left" title="Rotate left"
                        disabled={sceneUnavailable} onClick={() => setAngles((previous) => rotate(previous, -turnStep, selected))}>
                        <RotateCcw aria-hidden="true" />
                      </button>
                      <button type="button" className="icon-button" aria-label="Rotate right" title="Rotate right"
                        disabled={sceneUnavailable} onClick={() => setAngles((previous) => rotate(previous, turnStep, selected))}>
                        <RotateCw aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                  <div className="control-field">
                    <span>Zoom</span>
                    <div className="control-set" aria-label="Zoom" role="group">
                      <button type="button" className="icon-button" aria-label="Zoom out" title="Zoom out"
                        disabled={sceneUnavailable || zoom <= 0} onClick={() => changeZoom(-0.25)}><Minus aria-hidden="true" /></button>
                      <button type="button" className="icon-button" aria-label="Zoom in" title="Zoom in"
                        disabled={sceneUnavailable || zoom >= 1} onClick={() => changeZoom(0.25)}><Plus aria-hidden="true" /></button>
                    </div>
                  </div>
                </div>
                {selected && <div className="control-field position-field">
                  <span>Position {agents[selected].name}</span>
                  <div className="control-set" aria-label={`Position ${agents[selected].name}`} role="group">
                    <button type="button" className="icon-button" aria-label={`Move ${agents[selected].name} left`} title="Move selected agent left"
                      disabled={sceneUnavailable || offsets[selected] <= -0.75}
                      onClick={() => position(selected, offsets[selected] - 0.25)}><ArrowLeft aria-hidden="true" /></button>
                    <button type="button" className="icon-button" aria-label={`Move ${agents[selected].name} right`} title="Move selected agent right"
                      disabled={sceneUnavailable || offsets[selected] >= 0.75}
                      onClick={() => position(selected, offsets[selected] + 0.25)}><ArrowRight aria-hidden="true" /></button>
                  </div>
                </div>}
                <div className="scene-options">
                  <button type="button" className="toggle-button" aria-pressed={showBrainNetwork} disabled={sceneUnavailable}
                    onClick={() => setShowBrainNetwork((previous) => !previous)}>
                    Brain network<span className="toggle-track" aria-hidden="true" />
                  </button>
                  <button type="button" className="toggle-button" aria-pressed={still} disabled={prefersReducedMotion || sceneUnavailable}
                    onClick={() => setPaused((previous) => !previous)}>
                    <span><Pause aria-hidden="true" />Pause motion</span><span className="toggle-track" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </section>
          </aside>
        </section>

        {researchMode && <ResearchPlayback replay={research} resumeMotion={() => setPaused(false)} />}
        {devPreview && <SignalPreview run={preview} onChange={setPreview} activation={activation} />}
        {diagnostics && (
          <section className="dev-panel" aria-label="Renderer diagnostics">
            <h2>Renderer diagnostics</h2>
            <output>{report ? JSON.stringify(report) : 'Sampling renderer performance…'}</output>
          </section>
        )}
      </main>
  );
}

export function App() {
  return (
    <>
      <a className="skip-link" href="#main-content">Skip to content</a>
      <header className="site-header">
        <div className="header-content">
          <a className="brand" href="./" aria-label="Agent Test Lab home">
            <span className="brand-mark"><Orbit size={22} aria-hidden="true" /></span>
            <span className="wordmark">Agent Test Lab</span>
          </a>
          <nav className="site-nav" aria-label="Lab views">
            {destinations.map(({ id, href, label, icon: Icon }) => (
              <a key={id} href={href} aria-current={currentView === id ? 'page' : undefined}>
                <Icon size={16} aria-hidden="true" /><span>{label}</span>
              </a>
            ))}
          </nav>
        </div>
      </header>
      {currentView === 'lab' ? <ScenarioLab /> : <SculptureViews />}
    </>
  );
}
