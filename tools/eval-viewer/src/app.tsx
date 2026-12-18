import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';

type Case = {
  name: string;
  failures: string[];
  checks: unknown[];
  judge: unknown;
  trajectory: {
    task: string;
    answer: string | null;
    execution_error: string | null;
    finish_reason: unknown;
    usage: unknown;
    usage_complete: boolean;
  };
};
type Snapshot = { dataset: { name: string }; report: { runs: { cases: Case[] }[] } };
type Run = { id: number; suite: string; completed: number; total: number; status: 'running' | 'cancelling' | 'completed' | 'failed' | 'cancelled'; snapshot: string | null; error: string | null };
type SnapshotView = { snapshot: Snapshot; passed: boolean[][] };

async function get(path: string) {
  const response = await fetch(path);
  if (!response.ok) throw new Error((await response.text()) || `Request failed (${response.status})`);
  return response.json();
}

function App() {
  const [names, setNames] = useState<string[] | null>(null);
  const [selected, setSelected] = useState('');
  const [candidate, setCandidate] = useState('');
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [passes, setPasses] = useState<boolean[][]>([]);
  const [comparison, setComparison] = useState<unknown>(null);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  const [snapshotRevision, setSnapshotRevision] = useState(0);
  const [pollError, setPollError] = useState('');
  const [suites, setSuites] = useState<string[]>([]);
  const [suite, setSuite] = useState('');
  const [run, setRun] = useState<Run | null>(null);
  const [starting, setStarting] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const compareRequest = useRef(0);
  const runRequest = useRef(0);

  useEffect(() => {
    const request = ++runRequest.current;
    let active = true;
    get('/api/suites').then(value => { if (active) setSuites(value); }).catch((e: Error) => { if (active) setError(e.message); });
    get('/api/run').then(value => { if (active && request === runRequest.current) setRun(value); }).catch((e: Error) => { if (active && request === runRequest.current) setError(e.message); });
    return () => { active = false; };
  }, [revision]);
  useEffect(() => {
    if (!run || run.status !== 'running' && run.status !== 'cancelling') return;
    let active = true;
    const timer = window.setTimeout(() => {
      get('/api/run').then((next: Run | null) => {
        if (!active) return;
        setRun(next);
        setPollError('');
        if (next && next.status !== 'running' && next.status !== 'cancelling') {
          setSnapshotRevision(value => value + 1);
          if (next.snapshot) setSelected(value => value || next.snapshot || '');
        }
      }).catch((e: Error) => { if (active) { setPollError(e.message); setRun(value => value && {...value}); } });
    }, 1000);
    return () => { active = false; window.clearTimeout(timer); };
  }, [run]);
  useEffect(() => {
    let active = true;
    get('/api/snapshots').then(value => { if (active) setNames(value); }).catch((e: Error) => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [revision, snapshotRevision]);
  useEffect(() => {
    setSnapshot(null);
    setShowAll(false);
    setComparison(null);
    compareRequest.current++;
    if (!selected) return;
    let active = true;
    get(`/api/snapshots/${encodeURIComponent(selected)}`)
      .then((result: SnapshotView) => {
        if (active) { setSnapshot(result.snapshot); setPasses(result.passed); }
      })
      .catch((e: Error) => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [selected, revision]);

  async function start() {
    ++runRequest.current;
    setStarting(true); setError('');
    try {
      const response = await fetch(`/api/suites/${encodeURIComponent(suite)}/run`, {method: 'POST'});
      if (!response.ok) throw new Error((await response.text()) || `Request failed (${response.status})`);
      setRun(await response.json());
    } catch (e) { setError((e as Error).message); }
    finally { setStarting(false); }
  }
  async function cancel() {
    try {
      const response = await fetch(`/api/run/${run?.id}/cancel`, {method: 'POST'});
      if (!response.ok) throw new Error((await response.text()) || `Request failed (${response.status})`);
    } catch (e) { setError((e as Error).message); }
  }
  async function compare() {
    const id = ++compareRequest.current;
    setComparison(null);
    try {
      setError('');
      const result = await get(`/api/compare/${encodeURIComponent(selected)}/${encodeURIComponent(candidate)}`);
      if (id === compareRequest.current) setComparison(result);
    } catch (e) {
      if (id === compareRequest.current) setError((e as Error).message);
    }
  }
  const cases = snapshot?.report.runs.flatMap(run => run.cases) ?? [];
  const passed = passes.flat().filter(Boolean).length;
  return <>
    <header><h1>Tati evaluations</h1><p className="muted">Explore saved evaluation snapshots and compare runs.</p></header>
    {pollError && <p className="error" role="alert">{pollError}</p>}
    {error && <p className="error" role="alert">{error} <button onClick={() => { setError(''); setRevision(value => value + 1); }}>Retry</button></p>}
    {suites.length > 0 && <section>
      <h2>Run an evaluation</h2>
      <label>Suite <select value={suite} onChange={e => setSuite(e.target.value)}>
        <option value="">Select a suite</option>
        {suites.map(name => <option key={name}>{name}</option>)}
      </select></label>
      <button onClick={start} disabled={!suite || starting || (run?.status === 'running' || run?.status === 'cancelling')}>Start evaluation</button>
      {run?.status === 'running' && <button onClick={cancel}>Cancel evaluation</button>}
      {run && <p role="status">{run.suite}: {run.status} · {run.completed} / {run.total} attempts{run.error && ` · ${run.error}`}</p>}
      {run?.status !== 'running' && run?.status !== 'cancelling' && run?.snapshot && <button onClick={() => setSelected(run.snapshot ?? '')}>View run snapshot</button>}
    </section>}
    <label>Snapshot <select value={selected} onChange={e => {
      compareRequest.current++; setSnapshot(null); setComparison(null); setShowAll(false); setError(''); setSelected(e.target.value);
    }}>
      <option value="">Select a snapshot</option>
      {(names ?? []).map(name => <option key={name}>{name}</option>)}
    </select></label>
    {names === null && !error && <p>Loading snapshots…</p>}
    {names?.length === 0 && !error && <p>No snapshots found in the configured store.</p>}
    {snapshot && <>
      <h2>{snapshot.dataset.name}</h2>
      <div className="stats">
        <div className="stat"><strong>{cases.length}</strong>attempts</div>
        <div className="stat"><strong>{passed}</strong>passed</div>
        <div className="stat"><strong>{cases.length ? `${(100 * passed / cases.length).toFixed(1)}%` : '—'}</strong>pass rate</div>
      </div>
      <section>
        <label>Compare with <select value={candidate} onChange={e => {
          compareRequest.current++; setComparison(null); setCandidate(e.target.value);
        }}>
          <option value="">Select a snapshot</option>
          {(names ?? []).map(name => <option key={name}>{name}</option>)}
        </select></label>
        <button disabled={!candidate} onClick={compare}>Compare</button>
        {comparison != null && <pre>{JSON.stringify(comparison, null, 2)}</pre>}
      </section>
      {!showAll && cases.length > 50 && <p>Showing the first 50 attempts. <button onClick={() => setShowAll(true)}>Show all</button></p>}
      {snapshot.report.runs.map((run, ri) => <section key={`${selected}-${ri}`}>
        <h3>Repeat {ri + 1}</h3>
        {run.cases.slice(0, showAll ? undefined : Math.max(0, 50 - snapshot.report.runs.slice(0, ri).reduce((sum, prior) => sum + prior.cases.length, 0))).map((c, i) => <details key={i}>
          <summary className={passes[ri]?.[i] ? 'pass' : 'fail'}>{passes[ri]?.[i] ? 'PASS' : 'FAIL'} · {c.name} · case {i + 1}</summary>
          <h4>Task</h4><pre>{c.trajectory.task}</pre>
          <h4>Answer</h4><pre>{c.trajectory.answer ?? 'No answer'}</pre>
          <h4>Finish reason and execution error</h4><pre>{JSON.stringify({ finish_reason: c.trajectory.finish_reason, execution_error: c.trajectory.execution_error }, null, 2)}</pre>
          <h4>Failures</h4><pre>{JSON.stringify(c.failures, null, 2)}</pre>
          <h4>Checks and judge</h4><pre>{JSON.stringify({ checks: c.checks, judge: c.judge }, null, 2)}</pre>
          <h4>Token usage</h4><pre>{JSON.stringify({ usage: c.trajectory.usage, complete: c.trajectory.usage_complete }, null, 2)}</pre>
          <h4>Trajectory</h4><pre>{JSON.stringify(c.trajectory, null, 2)}</pre>
        </details>)}
      </section>)}
    </>}
  </>;
}
createRoot(document.getElementById('root')!).render(<App />);
