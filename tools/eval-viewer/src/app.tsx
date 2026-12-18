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
  const compareRequest = useRef(0);

  useEffect(() => {
    get('/api/snapshots').then(setNames).catch((e: Error) => setError(e.message));
  }, [revision]);
  useEffect(() => {
    setSnapshot(null);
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
    {error && <p className="error" role="alert">{error} <button onClick={() => { setError(''); setRevision(value => value + 1); }}>Retry</button></p>}
    <label>Snapshot <select value={selected} onChange={e => {
      compareRequest.current++; setSnapshot(null); setComparison(null); setError(''); setSelected(e.target.value);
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
      {snapshot.report.runs.map((run, ri) => <section key={ri}>
        <h3>Repeat {ri + 1}</h3>
        {run.cases.map((c, i) => <details key={i}>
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
