import { useEffect, useReducer, useRef, useState } from 'react';
import { initialRuleRun, ruleRunReducer } from './scriptedLifecycle';
import { checkpointCase, readRuleCases, readScriptedRun, RuleDataTimeout, waitForRuleData } from './scriptedStream';
import type { RuleCase, ScriptedFrame } from './scriptedStream';

function labUrl(path: 'run' | 'cases', scenario: string, caseId?: string, seed?: string): string {
  const query = new URLSearchParams({ scenario, mode: 'live' });
  if (caseId) query.set('case', caseId);
  if (seed !== undefined) query.set('seed', seed);
  return import.meta.env.BASE_URL + 'api/lab/' + path + '?' + query;
}

export function useScriptedRun(
  scenario: string,
  showFrame: (frame: ScriptedFrame, signal: AbortSignal) => Promise<void>,
) {
  const controller = useRef<AbortController | null>(null);
  const nextRequest = useRef(0);
  const [run, dispatch] = useReducer(ruleRunReducer, initialRuleRun);
  const [catalog, setCatalog] = useState<RuleCase[]>([]);
  const [caseId, setCaseId] = useState('');
  const cases = run.header?.cases ?? catalog;
  const selected = cases.some(item => item.id === caseId) ? caseId : cases[0]?.id;

  useEffect(() => {
    const lookup = new AbortController();
    const { signal } = lookup;
    void (async () => {
      try {
        const response = await waitForRuleData(fetch(labUrl('cases', scenario), { signal }), { signal });
        if (!response.ok || !response.headers.get('Content-Type')?.includes('application/json')) return;
        const items = readRuleCases(await waitForRuleData(response.json(), { signal }), scenario);
        if (!signal.aborted) setCatalog(items);
      } catch {
        // Starting a run reports connection errors and can refresh the catalog.
      } finally {
        lookup.abort();
      }
    })();
    return () => {
      lookup.abort();
      controller.current?.abort();
    };
  }, [scenario]);

  async function start(seed: string) {
    controller.current?.abort();
    const connection = new AbortController();
    controller.current = connection;
    const { signal } = connection;
    const request = ++nextRequest.current;
    dispatch({ type: 'start', request });
    try {
      const wait = checkpointCase(selected) ? { signal, timeoutMs: 20000 } : { signal };
      const response = await waitForRuleData(fetch(labUrl('run', scenario, selected, seed), { signal }), wait);
      let lastShown = Number.NEGATIVE_INFINITY;
      await readScriptedRun(response, scenario, selected, async (event) => {
        if (signal.aborted) return;
        if (event.type === 'start') {
          setCatalog(event.cases);
          dispatch({ type: 'header', request, header: event });
        } else if (event.type === 'frame') {
          const remaining = 450 - (performance.now() - lastShown);
          if (remaining > 0) await new Promise(resolve => window.setTimeout(resolve, remaining));
          if (signal.aborted) return;
          dispatch({ type: 'frame', request, frame: event.frame });
          await showFrame(event.frame, signal);
          lastShown = performance.now();
        } else dispatch({ type: 'end', request });
      }, wait, true);
    } catch (error) {
      if (!signal.aborted) {
        if (error instanceof RuleDataTimeout) dispatch({ type: 'timeout', request });
        else dispatch({
          type: 'error', request,
          message: error instanceof Error ? error.message : 'The rule check failed.',
        });
      }
    } finally {
      connection.abort();
      if (controller.current === connection) controller.current = null;
    }
  }

  function stop() {
    controller.current?.abort();
    dispatch({ type: 'stop' });
  }

  function reset() {
    controller.current?.abort();
    dispatch({ type: 'reset' });
  }

  function choose(id: string) {
    reset();
    setCaseId(id);
  }

  return { run, cases, selected, start, stop, reset, choose };
}
