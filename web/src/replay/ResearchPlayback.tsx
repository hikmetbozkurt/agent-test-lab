import { useEffect, useMemo, useState } from 'react';
import { agents } from '../agents';
import { parseResearchReplay } from './parseReplay';
import type { ResearchReplay } from './parseReplay';

export function useResearchPlayback(enabled: boolean, paused: boolean) {
  const [document, setDocument] = useState<ResearchReplay>();
  const [error, setError] = useState('');
  const [index, setIndex] = useState(0);
  const [seconds, setSeconds] = useState(0);
  const [playing, setPlaying] = useState(false);
  const episode = document?.episodes[index];
  const duration = episode?.event.duration ?? 0;
  const events = useMemo(() => episode ? [episode.event] : [], [episode]);

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    void fetch(import.meta.env.BASE_URL + 'research/har-replay.json', { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error('The recorded research replay could not be loaded.');
        return response.json();
      }).then(parseResearchReplay).then(setDocument).catch((failure: unknown) => {
        if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : 'Research replay failed.');
      });
    return () => controller.abort();
  }, [enabled]);

  useEffect(() => {
    if (!playing || paused || !duration) return;
    let previous = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      const delta = Math.min((now - previous) / 1000, .15);
      previous = now;
      setSeconds((value) => Math.min(duration, value + delta));
    }, 33);
    return () => window.clearInterval(timer);
  }, [duration, paused, playing]);

  useEffect(() => {
    if (seconds >= duration && playing) setPlaying(false);
  }, [duration, playing, seconds]);

  return {
    document, error, episode, index, seconds, duration, playing: playing && !paused,
    communication: enabled && episode ? { events, timeSeconds: seconds } : undefined,
    select(next: number) { setPlaying(false); setSeconds(0); setIndex(next); },
    seek(next: number) { setSeconds(Math.max(0, Math.min(next, duration))); },
    reset() { setPlaying(false); setSeconds(0); },
    toggle() {
      if (!playing || paused) {
        if (seconds >= duration) setSeconds(0);
        setPlaying(true);
      } else setPlaying(false);
    },
  };
}

export function ResearchPlayback({ replay, resumeMotion }: {
  replay: ReturnType<typeof useResearchPlayback>;
  resumeMotion: () => void;
}) {
  const { document, episode, error } = replay;
  if (!document || !episode) {
    return <section className="dev-panel" id="research-playback" aria-label="Recorded research"><p role="status">{error || 'Loading recorded evaluation…'}</p></section>;
  }
  const { event } = episode;
  const pct = (value: number) => (100 * value).toFixed(1) + '%';
  return <section className="dev-panel" id="research-playback" aria-label="Recorded research">
    <div>
      <h2>UCI HAR replay</h2>
      <p>Official held-out participants · seed {document.provenance.seed} · {document.runId}</p>
    </div>
    <div className="fixture-settings">
      <label>Episode <select value={replay.index} onChange={(event) => replay.select(Number(event.currentTarget.value))}>
        {document.episodes.map((row, i) => <option key={row.id} value={i}>
          {i+1}. {agents[row.event.sourceAgentId].name} → {agents[row.event.targetAgentId].name} · {row.difficulty} · {row.outcome}
        </option>)}
      </select></label>
      <label>Playback time <input type="range" min="0" max={replay.duration} step=".01" value={replay.seconds}
        onChange={(event) => replay.seek(event.currentTarget.valueAsNumber)} />
      <output>{replay.seconds.toFixed(2)} s</output></label>
    </div>
    <div className="view-controls">
      <button type="button" onClick={() => { resumeMotion(); replay.toggle(); }}>{replay.playing ? 'Pause replay' : 'Play replay'}</button>
      <button type="button" onClick={replay.reset}>Reset replay</button>
    </div>
    <div className="research-panels">
      <div className="replay-summary">
        <h3>{agents[event.sourceAgentId].name} sends · {agents[event.targetAgentId].name} receives</h3>
        <p><span className="token-label">Recorded tokens</span>
          <output aria-label="Recorded tokens">{event.tokenIds.map((token) => `T${token}`).join(' · ')}</output>
        </p>
        <p>Episode {episode.id} · Participant {episode.participant} · {episode.difficulty} distractors</p>
        <p><strong>{episode.outcome === 'success' ? 'Correct' : 'Incorrect'}</strong> · Model confidence {pct(episode.confidence)}</p>
      </div>
      <div className="replay-results">
        <div>
          <h3>Candidate activities</h3>
          <ol className="research-candidates">
            {episode.candidates.map((candidate, i) => <li key={candidate.id}>
              <strong>{candidate.activity}</strong>
              <span>{candidate.id}
                {i === episode.correctIndex ? ' · Correct match' : ''}
                {i === episode.predictedIndex ? ' · Model choice' : ''}
              </span>
            </li>)}
          </ol>
        </div>
        <div>
          <h3>Held-out accuracy</h3>
          <p>{document.metrics.episodes.toLocaleString()} turns for this checkpoint pair.</p>
        </div>
        <dl className="research-metrics">
          {([
            ['Learned', document.metrics.learned],
            ['No message', document.metrics.noMessage],
            ['Random', document.metrics.random],
            ['Shuffled', document.metrics.shuffled],
          ] as const).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{pct(value)}</dd></div>)}
        </dl>
      </div>
    </div>
    <p className="disclosure">The tokens and choices are recorded. Brain pathways, signal movement, and playback timing are schematic.</p>
  </section>;
}
