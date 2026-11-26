import { useState } from 'react';
import { createSyntheticEvents, initialPreview } from './previewState';
import type { PreviewRun } from './previewState';
import type { AgentId } from './communication';

export function SignalPreview({ onChange, run, activation }: {
  run: PreviewRun;
  onChange: (next: PreviewRun) => void;
  activation: Record<AgentId, string>;
}) {
  const [amplitude, setAmplitude] = useState(0.16);
  const [frequency, setFrequency] = useState(1.55);

  function play(mode: 'forward' | 'reverse' | 'both') {
    onChange({ ...run, revision: run.revision + 1, seek: { revision: run.seek.revision + 1, seconds: 0 },
      events: createSyntheticEvents(mode, amplitude, frequency) });
  }

  return (
    <section className="dev-panel" id="signal-preview" aria-label="Development signal fixture">
      <h2>Synthetic communication demo</h2>
      <p>Synthetic tokens for integration testing. In bidirectional mode, pause and seek to 2.5 s for both packets in flight or 4.2 s for overlapping activation.</p>
      <div className="activation-list">
        <p data-agent="sender">Agent 1 <output aria-label="Agent 1 activation">{activation.sender}</output></p>
        <p data-agent="receiver">Agent 2 <output aria-label="Agent 2 activation">{activation.receiver}</output></p>
      </div>
      <div className="view-controls">
        <button type="button" onClick={() => play('forward')}>Agent 1 → Agent 2</button>
        <button type="button" onClick={() => play('reverse')}>Agent 2 → Agent 1</button>
        <button type="button" onClick={() => play('both')}>Bidirectional</button>
        <button type="button" disabled={!run.events.length}
          onClick={() => onChange({ ...run, interruptRevision: run.interruptRevision + 1 })}>Interrupt</button>
        <button type="button" disabled={!run.events.length} onClick={() => onChange({
          ...initialPreview, revision: run.revision + 1,
        })}>Reset signal</button>
      </div>
      <div className="fixture-settings">
        <label>Amplitude <input type="range" min="0.02" max="0.28" step="0.01" value={amplitude}
          onChange={(event) => setAmplitude(event.currentTarget.valueAsNumber)} /><output>{amplitude.toFixed(2)}</output></label>
        <label>Frequency <input type="range" min="0.4" max="4" step="0.05" value={frequency}
          onChange={(event) => setFrequency(event.currentTarget.valueAsNumber)} /><output>{frequency.toFixed(2)}</output></label>
        <label>Seek time (s) <input type="number" min="0" max="9" step="0.1" key={run.revision}
          defaultValue="0" disabled={!run.events.length}
          onChange={(event) => {
            const seconds = event.currentTarget.valueAsNumber;
            if (Number.isFinite(seconds) && seconds >= 0 && seconds <= 9) {
              onChange({ ...run, seek: { revision: run.seek.revision + 1, seconds } });
            }
          }} /></label>
      </div>
    </section>
  );
}
