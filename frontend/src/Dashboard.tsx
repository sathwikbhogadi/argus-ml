import { useState } from 'react';
import { Area, AreaChart, CartesianGrid, Cell, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Experiment, percent, SnapshotActivity, Summary, useLoad } from './client';
import { Icon, IconName } from './Icon';
import { Notice } from './ui';

const formatCount = new Intl.NumberFormat('en-US');
const count = (value: number) => formatCount.format(value);
const colors = { mint: '#41d7b8', cyan: '#59baf8', violet: '#ab9bff', amber: '#f9b670', blue: '#739cff' };
type Accent = keyof typeof colors;
type QueueItem = { transaction_id: string; step: number; risk_score: number; reviewed: boolean };
type MetricKey = 'analyzed' | 'flagged';

function Spark({ series, accent }: { series: number[]; accent: Accent }) {
  if (series.length < 2) return null;
  const min = Math.min(...series), span = Math.max(...series) - min || 1;
  const points = series.map((value, i) => (i * 87 / (series.length - 1) + 1) + ',' + (27 - 23 * (value - min) / span));
  return <svg className="spark" aria-hidden="true" viewBox="0 0 89 30">
    <path d={'M ' + points.join(' L ')} fill="none" stroke={colors[accent]} strokeWidth="1.45" />
  </svg>;
}

function Kpi({ name, value, detail, icon, accent, series = [] }: {
  name: string; value: string; detail: string; icon: IconName; accent: Accent; series?: number[];
}) {
  return <article className={'overview-kpi accent-' + accent}>
    <div className="kpi-heading"><span className="kpi-icon"><Icon name={icon} size={15} /></span>{name}</div>
    <strong>{value}</strong>
    <div className="kpi-bottom"><span>{detail}</span><Spark series={series} accent={accent} /></div>
  </article>;
}

function Activity({ rows }: { rows: SnapshotActivity[] }) {
  const [metric, setMetric] = useState<MetricKey>('analyzed');
  const color = metric === 'analyzed' ? colors.cyan : colors.mint;
  return <section className="dashboard-panel activity-panel">
    <div className="dashboard-panel-header">
      <div><h2>Transaction activity</h2><p>Recorded predictions by snapshot</p></div>
      <div className="segmented" aria-label="Activity metric">
        <button aria-pressed={metric === 'analyzed'} onClick={() => setMetric('analyzed')}>Analyzed</button>
        <button aria-pressed={metric === 'flagged'} onClick={() => setMetric('flagged')}>Flagged</button>
      </div>
    </div>
    {rows.length ? <div className="activity-chart" role="img" aria-label={metric + ' transaction counts by snapshot'}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={rows} margin={{ top: 9, right: 10, bottom: 0, left: -14 }}>
          <defs><linearGradient id="activity-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.28} />
            <stop offset="100%" stopColor={color} stopOpacity={0.015} />
          </linearGradient></defs>
          <CartesianGrid stroke="#203249" strokeDasharray="3 5" vertical={false} />
          <XAxis dataKey="step" minTickGap={20} tick={{ fill: '#9aacbf', fontSize: 11 }} tickLine={false} axisLine={false} />
          <YAxis allowDecimals={false} width={54} tick={{ fill: '#9aacbf', fontSize: 11 }}
            tickLine={false} axisLine={false} tickFormatter={(value) => value >= 1000 ? value / 1000 + 'k' : String(value)} />
          <Tooltip cursor={{ stroke: '#6385a4', strokeDasharray: '3 4' }}
            labelFormatter={(label) => 'Snapshot ' + label} formatter={(value) => [count(Number(value)), metric === 'analyzed' ? 'Analyzed' : 'Flagged']}
            contentStyle={{ background: '#111f32', border: '1px solid #2a4561', borderRadius: 8 }} />
          <Area type="monotone" dataKey={metric} stroke={color} fill="url(#activity-fill)"
            strokeWidth={2} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div> : <p className="empty-state">No recorded activity in this window.</p>}
  </section>;
}

function Outcomes({ analyzed, pending, reviewed }: { analyzed: number; pending: number; reviewed: number }) {
  const segments = [
    { name: 'Awaiting review', value: pending, color: colors.amber },
    { name: 'Reviewed', value: reviewed, color: colors.mint },
    { name: 'Unflagged', value: Math.max(0, analyzed - pending - reviewed), color: '#337ca4' },
  ];
  return <section className="dashboard-panel outcome-panel">
    <div className="dashboard-panel-header"><div><h2>Screening outcomes</h2><p>Selected snapshot window</p></div></div>
    <div className="donut-frame" role="img" aria-label={percent(analyzed ? (pending + reviewed) / analyzed : null) + ' flagged'}>
      <ResponsiveContainer width="100%" height="100%">
        <PieChart><Pie data={analyzed ? segments : [{ value: 1, color: '#25364c' }]} dataKey="value"
          innerRadius={47} outerRadius={62} startAngle={90} endAngle={-270} stroke="none" isAnimationActive={false}>
          {(analyzed ? segments : [{ color: '#25364c' }]).map((segment) => <Cell key={segment.color} fill={segment.color} />)}
        </Pie></PieChart>
      </ResponsiveContainer>
      <div className="donut-value"><strong>{percent(analyzed ? (pending + reviewed) / analyzed : null)}</strong><span>Flagged</span></div>
    </div>
    <div className="dashboard-legend">{segments.map((segment) => <div key={segment.name}>
      <span><i style={{ background: segment.color }} />{segment.name}</span><b>{count(segment.value)}</b>
    </div>)}</div>
  </section>;
}

function RiskMap({ rows }: { rows: SnapshotActivity[] }) {
  const peak = Math.max(...rows.map((row) => row.mean_score), 0.00001);
  return <section className="dashboard-panel risk-map-panel">
    <div className="dashboard-panel-header"><div><h2>Snapshot risk</h2><p>Mean model score</p></div></div>
    {rows.length ? <>
      <div className="risk-map">{rows.map((row) => <div className="risk-cell" key={row.step}
        tabIndex={0} aria-label={'Snapshot ' + row.step + ', mean model score ' + percent(row.mean_score)}
        style={{ backgroundColor: 'rgba(65, 215, 184, ' + (0.09 + 0.53 * row.mean_score / peak) + ')' }}>
        {row.step}<span className="risk-tooltip">Snapshot {row.step} · {percent(row.mean_score)}</span>
      </div>)}</div>
      <div className="heat-scale"><span>Lower</span><i /><span>Higher</span></div>
    </> : <p className="empty-state">No scores in this window.</p>}
  </section>;
}

function Performance({ run, openLab }: { run?: Experiment; openLab: () => void }) {
  const metric = run?.metrics.test ?? run?.metrics.validation;
  const data: [string, number | null | undefined, Accent][] = [
    ['Average precision', metric?.ap, 'cyan'],
    ['ROC-AUC', metric?.roc_auc, 'mint'],
    ['Illicit F1', metric?.f1, 'violet'],
    ['False positive rate', metric?.fpr, 'amber'],
  ];
  return <section className="dashboard-panel performance-panel">
    <div className="dashboard-panel-header"><div><h2>Model evaluation</h2>
      <p>{run?.metrics.test ? 'Held-out evaluation' : run ? 'Validation evaluation' : 'No scored run available'}</p></div>
      <button className="quiet-button" onClick={openLab}>Model details <Icon name="chevron" size={14} /></button>
    </div>
    <div className="performance-metrics">{data.map(([label, value, accent]) => <div key={label}>
      <div><span>{label}</span><strong>{percent(value)}</strong></div>
      <div className="metric-track" aria-hidden="true"><i style={{ width: (100 * (value ?? 0)) + '%', background: colors[accent] }} /></div>
    </div>)}</div>
  </section>;
}

export function Dashboard({ summary, summaryError, openQueue, openLab, inspect }: {
  summary?: Summary; summaryError?: string; openQueue: () => void; openLab: () => void;
  inspect: (id: string) => void;
}) {
  const { data: experiments } = useLoad<Experiment[]>('/experiments');
  const run = experiments?.[0];
  const [window, setWindow] = useState('all');
  const options = [
    { key: 'all', label: 'All snapshots', range: [1, summary?.cutoff ?? 49] },
    ...(run?.splits.validation ? [{ key: 'validation', label: 'Validation snapshots', range: run.splits.validation }] : []),
    ...(run?.splits.test ? [{ key: 'heldout', label: 'Held-out snapshots', range: run.splits.test }] : []),
  ];
  const scope = options.find((option) => option.key === window) ?? options[0];
  const [first, last] = scope.range;
  const cases = useLoad<QueueItem[]>('/investigations?limit=5&first=' + first + '&last=' + last);
  const rows = (summary?.activity ?? []).filter((row) => row.step >= first && row.step <= last);
  const total = rows.reduce((value, row) => value + row.analyzed, 0);
  const flagged = rows.reduce((value, row) => value + row.flagged, 0);
  const reviewed = rows.reduce((value, row) => value + row.reviewed, 0);
  const mean = total ? rows.reduce((value, row) => value + row.mean_score * row.analyzed, 0) / total : null;
  return <div className="dashboard">
    <div className="dashboard-intro">
      <div><h1>Investigation overview</h1><p>Transaction screening, review activity, and model performance</p></div>
      <div className="dashboard-filters">
        <label className="window-selector"><Icon name="calendar" size={15} /><span className="sr-only">Snapshot window</span>
          <select aria-label="Snapshot window" value={scope.key} onChange={(event) => setWindow(event.target.value)}>
            {options.map((option) => <option value={option.key} key={option.key}>{option.label}</option>)}
          </select>
        </label>
        <button className="primary-button" onClick={openQueue}><Icon name="queue" size={15} /> Review queue</button>
      </div>
    </div>
    <Notice message={summaryError} />
    <div className="dashboard-kpis">
      <Kpi name="Analyzed records" value={summary ? count(total) : '—'} detail="Recorded transactions" icon="layers" accent="cyan" series={rows.map((row) => row.analyzed)} />
      <Kpi name="Flagged cases" value={summary ? count(flagged) : '—'} detail="Above review threshold" icon="warning" accent="amber" series={rows.map((row) => row.flagged)} />
      <Kpi name="Review backlog" value={summary ? count(flagged - reviewed) : '—'} detail="Awaiting review" icon="queue" accent="violet" series={rows.map((row) => row.flagged - row.reviewed)} />
      <Kpi name="Mean model score" value={percent(mean)} detail="Transaction-weighted mean" icon="trend" accent="mint" series={rows.map((row) => row.mean_score)} />
      <Kpi name="Observed through" value={summary ? String(last) : '—'} detail={summary ? 'Snapshot ' + last : 'Run cutoff'} icon="clock" accent="blue" />
    </div>
    <div className="dashboard-middle">
      <Activity rows={rows} />
      <Outcomes analyzed={total} reviewed={reviewed} pending={flagged - reviewed} />
      <RiskMap rows={rows} />
    </div>
    <div className="dashboard-bottom">
      <section className="dashboard-panel priority-panel">
        <div className="dashboard-panel-header"><div><h2>Priority transactions</h2><p>Highest model scores in the selected window</p></div>
          <button className="quiet-button" onClick={openQueue}>View all <Icon name="chevron" size={14} /></button>
        </div>
        <Notice message={cases.error && summary ? cases.error : undefined} />
        {cases.data?.length ? <div className="scroll"><table><thead><tr>
          <th>Transaction ID</th><th>Snapshot</th><th>Model score</th><th>Status</th>
        </tr></thead><tbody>{cases.data.map((entry) => <tr key={entry.transaction_id}>
          <td><button className="transaction-link" onClick={() => inspect(entry.transaction_id)} aria-label={'Inspect transaction ' + entry.transaction_id}>
            <span><Icon name="transaction" size={13} /></span>{entry.transaction_id}</button></td>
          <td>{entry.step}</td><td className="score-text">{percent(entry.risk_score)}</td>
          <td><span className={'case-state' + (entry.reviewed ? ' complete' : '')}>{entry.reviewed ? 'Reviewed' : 'Pending'}</span></td>
        </tr>)}</tbody></table></div> : <p className="empty-state">No prioritized transactions in this window.</p>}
      </section>
      <Performance run={run} openLab={openLab} />
    </div>
    <div className="run-footer">
      <span><Icon name="data" size={14} />{summary?.fixture ? 'Synthetic fixture' : summary?.source === 'elliptic' ? 'Elliptic' : summary?.source ?? 'Dataset unavailable'}</span>
      {run && <span><Icon name="lab" size={14} />{run.model.model.toUpperCase()} · {run.model.protocol}</span>}
      {summary && <span className="mono">{summary.model_version}</span>}
    </div>
  </div>;
}
