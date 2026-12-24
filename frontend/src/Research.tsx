import { useState } from 'react';
import { Experiment, Metric, percent, setSessionToken, useLoad } from './client';
import { Chart, Notice, Panel, Tiles } from './ui';

function MetricCards({ metric }: { metric?: Metric }) {
  return <Tiles data={[
    ['Average precision', percent(metric?.ap)], ['ROC-AUC', percent(metric?.roc_auc)],
    ['Illicit F1', percent(metric?.f1)], ['False positive rate', percent(metric?.fpr)],
  ]} />;
}

type Benchmark = {
  fixture: boolean; final: boolean; protocol: string;
  models: Record<string, { summary: Record<string, { mean: number | null; std: number | null; n: number }> }>;
};

function Benchmarks({ run, retrospective = false }: { run: Benchmark; retrospective?: boolean }) {
  return <Panel title={retrospective ? 'Retrospective model comparison' : 'Recorded model comparison'}>
    <p className="muted">{run.fixture ? 'Synthetic fixture' : 'Elliptic'} · {run.protocol} ·
      {run.final ? ' held-out test' : ' validation'}{retrospective ? ' · original release features' : ''}</p>
    <table><thead><tr><th>Model</th><th>Mean AP</th><th>AP standard deviation</th><th>Mean F1</th><th>Runs</th></tr></thead>
      <tbody>{Object.entries(run.models).map(([name, entry]) => <tr key={name}>
        <td>{name.replaceAll('_', ' ')}</td><td>{percent(entry.summary.ap.mean)}</td>
        <td>{percent(entry.summary.ap.std)}</td><td>{percent(entry.summary.f1.mean)}</td><td>{entry.summary.ap.n}</td>
      </tr>)}</tbody></table>
  </Panel>;
}

const externalTasks = {
  'ibm-hi-small-phase2': 'IBM AML HI-Small ? simulated transaction scoring ? chronological holdout',
  'tfinance-phase2': 'T-Finance ? static account anomaly classification ? stratified holdout',
  'tsocial-phase2': 'T-Social ? static social graph anomaly classification ? stratified holdout',
  'elliptic-plus-observed': 'Elliptic++ ? wallet risk ? chronological held-out snapshots',
};

type ExternalBenchmark = Record<string, {
  model: string; ap_mean: number; ap_sd: number | null; prevalence: number; roc_auc: number;
  f1: number; runs: number; train_seconds_mean: number;
}[]>;

function ExternalBenchmarks() {
  const { data, error } = useLoad<ExternalBenchmark>('/benchmarks/phase2');
  return <><Notice message={error} />
    {Object.entries(externalTasks).filter(([key]) => data?.[key]?.length).map(([key, title]) =>
      <Panel title={title} key={key}>
        <p className="muted">Held-out positive prevalence {percent(data![key][0].prevalence)}.</p>
        <div className="scroll"><table><thead><tr><th>Model</th><th>Mean AP</th><th>AP SD</th>
          <th>ROC-AUC</th><th>F1</th><th>Runs</th><th>Mean training time</th></tr></thead>
          <tbody>{data![key].map((row) => <tr key={row.model}><td>{row.model}</td>
            <td>{row.ap_mean.toFixed(5)}</td><td>{row.ap_sd == null ? '?' : row.ap_sd.toFixed(5)}</td>
            <td>{row.roc_auc.toFixed(3)}</td><td>{row.f1.toFixed(3)}</td><td>{row.runs}</td>
            <td>{row.train_seconds_mean.toFixed(1)} s</td></tr>)}</tbody></table></div>
      </Panel>)}
  </>;
}

export function ModelLab() {
  const { data, error } = useLoad<Experiment[]>('/experiments');
  const { data: benchmark } = useLoad<Benchmark | null>('/benchmarks');
  const { data: retrospective } = useLoad<Benchmark | null>('/benchmarks/retrospective');
  const run = data?.[0];
  const metrics = run?.metrics.test ?? run?.metrics.validation;
  return <><Notice message={error} /><Panel title="Experiment">
    {run ? <dl><dt>Model</dt><dd>{run.model.model}</dd><dt>Version</dt><dd className="mono">{run.model.run_id}</dd>
      <dt>Training snapshots</dt><dd>{run.splits.train.join('–')}</dd>
      <dt>Validation snapshots</dt><dd>{run.splits.validation?.join('–') ?? '—'}</dd>
      <dt>Held-out snapshots</dt><dd>{run.splits.test?.join('–') ?? '—'}</dd>
      <dt>Training time</dt><dd>{run.resources.training_seconds.toFixed(3)} s · {run.resources.device}</dd>
      <dt>Snapshot inference p95</dt><dd>{(1000 * run.resources.snapshot_inference_seconds['95']).toFixed(2)} ms</dd></dl> :
      <p className="muted">Load a completed run to inspect its artifacts.</p>}
    </Panel><MetricCards metric={metrics} />
    {run && <><Panel title="Average precision by snapshot"><Chart
      data={Object.entries(run.metrics.by_snapshot).map(([x, metric]) => ({ x: +x, ap: metric.ap }))}
      keys={[[ 'ap', 'Average precision' ]]} /></Panel>
      {metrics?.curves && <div className="split">
        <Panel title="Precision–recall"><Chart fraction data={metrics.curves.pr} keys={[[ 'y', 'Precision' ]]} /></Panel>
        <Panel title="ROC"><Chart fraction data={metrics.curves.roc} keys={[[ 'y', 'True positive rate' ]]} /></Panel>
      </div>}
      {metrics && <Panel title="Confusion matrix"><table><thead><tr><th>Actual</th><th>Predicted licit</th><th>Predicted illicit</th></tr></thead>
        <tbody>{metrics.confusion_matrix.map((row, i) => <tr key={i}><th>{i ? 'Illicit' : 'Licit'}</th><td>{row[0]}</td><td>{row[1]}</td></tr>)}</tbody>
      </table></Panel>}</>}
    {benchmark && <Benchmarks run={benchmark} />}
    {retrospective && <Benchmarks run={retrospective} retrospective />}
    <ExternalBenchmarks />
  </>;
}

type Drift = { policy: string; step: number; prediction_ks: number; feature_ks: number; indegree_ks: number; alert: boolean };
type Decision = { policy: string; step: number; incumbent?: string; candidate?: string; decision: string };

export function DriftMonitor() {
  const { data, error } = useLoad<Drift[]>('/drift/events');
  const { data: decisions } = useLoad<Decision[]>('/drift/decisions');
  const [policy, setPolicy] = useState('frozen');
  const choices = Array.from(new Set(data?.map((event) => event.policy)));
  const series = data?.filter((event) => event.policy === policy) ?? [];
  return <><Panel title="Distribution monitoring"><Notice message={error} />
    {choices.length ? <><label>Policy <select value={policy} onChange={(event) => setPolicy(event.target.value)}>
      {choices.map((choice) => <option key={choice}>{choice}</option>)}</select></label>
      <Chart data={series.map((event) => ({ ...event, x: event.step }))}
        keys={[[ 'prediction_ks', 'Prediction KS' ], [ 'indegree_ks', 'In-degree KS' ]]} />
      <table><thead><tr><th>Snapshot</th><th>Prediction KS</th><th>In-degree KS</th><th>Alert</th></tr></thead>
        <tbody>{series.map((event) => <tr key={event.step}><td>{event.step}</td><td>{event.prediction_ks.toFixed(3)}</td>
          <td>{event.indegree_ks.toFixed(3)}</td><td>{event.alert ? 'Distribution shift' : '—'}</td></tr>)}</tbody></table></> :
      <p className="muted">No drift artifact is connected to this API.</p>}</Panel>
      {decisions?.length ? <Panel title="Candidate decisions"><table><thead><tr><th>Snapshot</th><th>Incumbent</th><th>Candidate</th><th>Decision</th></tr></thead>
        <tbody>{decisions.filter((item) => item.policy === policy).map((item) => <tr key={item.step}>
          <td>{item.step}</td><td>{item.incumbent ?? '—'}</td><td>{item.candidate ?? '—'}</td><td>{item.decision}</td>
        </tr>)}</tbody></table></Panel> : null}</>;
}

export function System() {
  const [token, setToken] = useState('');
  const [revision, setRevision] = useState(0);
  const { data: health, error } = useLoad<{ status: string; model_loaded: boolean }>('/health');
  const { data, error: systemError } = useLoad<{ python: string; platform: string; torch_cpu: string; torch_cuda: string; nvidia?: string[] }>('/system', revision);
  return <><Panel title="Runtime"><Notice message={error || systemError} /><dl>
    <dt>Backend</dt><dd>{health?.status ?? 'Unknown'}</dd><dt>Model</dt><dd>{health?.model_loaded ? 'Loaded' : 'Unavailable'}</dd>
    <dt>Platform</dt><dd>{data?.platform ?? '—'}</dd><dt>Python</dt><dd>{data?.python ?? '—'}</dd>
    <dt>PyTorch CPU</dt><dd>{data?.torch_cpu ?? '—'}</dd><dt>PyTorch CUDA</dt><dd>{data?.torch_cuda ?? '—'}</dd>
    <dt>NVIDIA</dt><dd>{data?.nvidia?.join(' · ') || 'Unavailable'}</dd></dl></Panel>
    <Panel title="Session access"><form className="controls" onSubmit={(event) => {
      event.preventDefault(); setSessionToken(token); setToken(''); setRevision((value) => value + 1);
    }}><label>API token <input type="password" value={token} autoComplete="off"
      onChange={(event) => setToken(event.target.value)} /></label><button>Apply token</button></form></Panel></>;
}
