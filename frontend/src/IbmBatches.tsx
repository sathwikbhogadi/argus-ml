import { FormEvent, useEffect, useState } from 'react';
import { downloadReport, Neighborhood, percent, query, send, useLoad } from './client';
import { Notice, Panel } from './ui';
import { NetworkGraph } from './Network';

type Dataset = { import_id: string; rows: number; format?: string };
type Model = { id: string; name: string; calibrated: boolean };
type Hit = { row: number; probability: number; uncertainty: number; timestamp_epoch: number;
  contributions: { feature: string; log_odds_contribution: number }[] };
type Job = { id: string; state: string; stage: string; processed: number; rows: number;
  flagged?: number; calibrated?: boolean; review_queue?: Hit[] };

type CaseNetwork = Omit<Neighborhood, 'edges'> & { center: string; edges: (Neighborhood['edges'][number] & {
  row: number; timestamp_epoch: number; case_transaction: boolean;
})[] };

function CaseGraph({ id, row }: { id: string; row: number }) {
  const { data, error } = useLoad<CaseNetwork>('/batch/jobs/' + id + '/graph/' + row);
  const [account, setAccount] = useState('');
  const edges = data?.edges.filter((edge) => !account || account === edge.source || account === edge.target) ?? [];
  return <section>
    <h3>Connected accounts</h3>
    <p className="muted">Account aliases are local to this batch. Edges show this transaction and a bounded set of earlier observed transfers.</p>
    <Notice message={error} />
    {data && <>
      <NetworkGraph graph={data} center={data.center} explanation={null} select={setAccount} unit="account" />
      {account && <button onClick={() => setAccount('')}>Show all accounts</button>}
      {account && <p>Account {account}</p>}
      <div className="scroll"><table><thead><tr><th>Source row</th><th>Sender</th><th>Recipient</th><th>Observation</th></tr></thead>
        <tbody>{edges.map((edge) => <tr key={edge.row}><td>{edge.row}</td><td>{edge.source}</td><td>{edge.target}</td>
          <td>{edge.case_transaction ? 'Selected transaction' :
            new Date(edge.timestamp_epoch * 1000).toISOString().slice(0, 16).replace('T', ' ')}</td></tr>)}</tbody>
      </table></div>
      {data.truncated && <p className="muted">The graph shows the 16 most recent earlier transfers linked to either account.</p>}
    </>}
  </section>;
}

export function IbmBatches({ datasets }: { datasets: Dataset[] }) {
  const models = useLoad<Model[]>('/batch/models');
  const [dataset, setDataset] = useState('');
  const [model, setModel] = useState('');
  const [job, setJob] = useState<Job>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [rowSearch, setRowSearch] = useState('');
  const [minimum, setMinimum] = useState('');
  const [selected, setSelected] = useState<Hit>();
  const [reviewed, setReviewed] = useState('');
  const [note, setNote] = useState('');
  const running = job?.state === 'queued' || job?.state === 'running';
  const id = job?.id;

  useEffect(() => {
    if (!id || !running) return;
    const controller = new AbortController();
    const interval = window.setInterval(() => {
      query<Job>('/batch/jobs/' + id, { signal: controller.signal }).then(setJob).catch((reason: Error) => {
        if (!controller.signal.aborted) setError(reason.message);
      });
    }, 1000);
    return () => { controller.abort(); window.clearInterval(interval); };
  }, [id, running]);

  async function start(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError('');
    setSelected(undefined);
    setReviewed('');
    try { setJob(await send<Job>('/batch/jobs', { dataset_id: dataset, model_id: model })); }
    catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }

  async function review(disposition: string) {
    if (!selected || !id) return;
    try {
      await send('/batch/jobs/' + id + '/reviews', { row: selected.row, disposition, note });
      setReviewed('Review saved for row ' + selected.row);
      setNote('');
    } catch (reason) { setError((reason as Error).message); }
  }

  async function exportFile(format: 'csv' | 'pdf') {
    if (!id) return;
    try {
      const file = format === 'csv' ? 'results.csv' : 'report.pdf';
      const blob = await downloadReport('/batch/jobs/' + id + '/' + file);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'argus-' + id + '.' + format;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) { setError((reason as Error).message); }
  }

  const visible = job?.review_queue?.filter((hit) =>
    String(hit.row).includes(rowSearch.trim()) && hit.probability >= Number(minimum || 0) / 100) ?? [];

  return <Panel title="IBM AML batch investigation">
    <p className="muted">Analyze simulated transaction risk. Reviews record investigation decisions independently of simulator labels.</p>
    <form className="controls" onSubmit={(event) => { void start(event); }}>
      <label>Validated dataset <select value={dataset} onChange={(event) => setDataset(event.target.value)}>
        <option value="">Select an upload</option>
        {datasets.map((item) => <option key={item.import_id} value={item.import_id}>
          {item.import_id.slice(0, 8)} · {item.rows.toLocaleString()} rows · {item.format ?? 'csv'}
        </option>)}
      </select></label>
      <label>Compatible model <select value={model} onChange={(event) => setModel(event.target.value)}>
        <option value="">Select a model</option>
        {models.data?.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
      <button disabled={!dataset || !model || running || busy}>{running || busy ? 'Analysis in progress' : 'Analyze dataset'}</button>
    </form>
    <Notice message={error || models.error} />
    {models.data?.length === 0 && <p className="muted">No IBM AML inference models are configured.</p>}
    {job && <p role="status">{job.stage} · {job.processed.toLocaleString()} / {job.rows.toLocaleString()} rows</p>}
    {running && job && <progress aria-label="Scoring progress" value={job.processed} max={job.rows} />}
    {job?.state === 'completed' && <>
      <p>{job.flagged?.toLocaleString()} review recommendations. The queue shows the top 100.</p>
      <div className="controls">
        <button onClick={() => void exportFile('csv')}>Export results CSV</button>
        <button onClick={() => void exportFile('pdf')}>Export investigation PDF</button>
        <label>Source row <input value={rowSearch} onChange={(event) => setRowSearch(event.target.value)} /></label>
        <label>Minimum probability (%) <input type="number" min={0} max={100} step="any"
          value={minimum} onChange={(event) => setMinimum(event.target.value)} /></label>
      </div>
      {visible.length ? <div className="scroll"><table><thead><tr><th>Source row</th>
        <th>{job.calibrated ? 'Calibrated probability' : 'Probability estimate'}</th><th>Predictive entropy</th></tr></thead>
        <tbody>{visible.map((hit) => <tr key={hit.row}>
          <td><button className="text-button" onClick={() => { setSelected(hit); setNote(''); }}>{hit.row}</button></td>
          <td>{percent(hit.probability)}</td><td>{percent(hit.uncertainty)}</td></tr>)}</tbody></table></div>
        : <p className="muted">No flagged rows match this filter.</p>}
      {selected && id && <section>
        <h3>Source row {selected.row}</h3>
        <p>{new Date(selected.timestamp_epoch * 1000).toISOString().slice(0, 16).replace('T', ' ')} · simulator time</p>
        <p className="muted">Additive linear contributions to model log-odds. These describe model behavior.</p>
        <div className="scroll"><table><thead><tr><th>Feature</th><th>Contribution</th></tr></thead>
          <tbody>{selected.contributions.map((item) => <tr key={item.feature}>
            <td>{item.feature.replaceAll('_', ' ')}</td><td>{item.log_odds_contribution.toFixed(4)}</td>
          </tr>)}</tbody></table></div>
        <CaseGraph key={selected.row} id={id} row={selected.row} />
        <label>Review note <input value={note} maxLength={2000} onChange={(event) => setNote(event.target.value)} /></label>
        <div className="controls">
          <button onClick={() => void review('reviewed')}>Mark reviewed</button>
          <button onClick={() => void review('unconfirmed')}>Record unconfirmed</button>
          <button onClick={() => void review('escalated')}>Escalate</button>
        </div>
        <p role="status">{reviewed}</p>
      </section>}
    </>}
  </Panel>;
}
