import { FormEvent, useEffect, useState } from 'react';
import { Explanation, investigationReport, percent, Prediction, query, send, useLoad } from './client';
import { Notice, Panel, Tiles, TransactionInput } from './ui';
import { downloadFile } from './Workflows';

function Evidence({ data }: { data: Explanation }) {
  return <><p>{data.method} <span className="muted">· {data.limitation}</span></p>
    <table><thead><tr><th>Input or relationship</th><th>Score change on removal</th></tr></thead><tbody>
      {data.features.map((item) => <tr key={item.name}><td>{item.name}</td><td>{item.score_change.toFixed(5)}</td></tr>)}
      {data.edges.map((item) => <tr key={item.source + '-' + item.target}><td>{item.source} → {item.target}</td>
        <td>{item.score_change.toFixed(5)}</td></tr>)}
    </tbody></table></>;
}

type Selection = { id: string; select: (id: string) => void };

export function Analysis({ id, select, explainOnly = false, initialId }: Selection & { explainOnly?: boolean; initialId?: string }) {
  const [prediction, setPrediction] = useState<Prediction>();
  const [explanation, setExplanation] = useState<Explanation>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function load(value: string) {
    if (busy) return;
    select(value);
    setBusy(true);
    setError('');
    setPrediction(undefined);
    setExplanation(undefined);
    try {
      if (!explainOnly) setPrediction(await send<Prediction>('/predict/transaction', { transaction_id: value }));
      setExplanation(await query<Explanation>('/explanations/' + value));
    } catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }
  useEffect(() => { if (initialId) void load(initialId); }, [initialId]);
  return <><Panel title={explainOnly ? 'Model evidence' : 'Transaction screening'}>
    <TransactionInput id={id} run={load} /><Notice message={busy ? 'Computing model output…' : error} />
    {prediction && <><Tiles data={[
      ['Risk score', percent(prediction.risk_score)],
      ['Calibrated probability', percent(prediction.calibrated_probability)],
      ['Predictive entropy', percent(prediction.uncertainty)],
    ]} /><dl><dt>Review recommendation</dt><dd>{prediction.review_recommendation}</dd>
      <dt>Observation</dt><dd>Snapshot {prediction.observation_step}</dd>
      <dt>Score type</dt><dd>{prediction.score_type.replaceAll('_', ' ')}</dd>
      <dt>Predicted</dt><dd>{new Date(prediction.predicted_at).toLocaleString()}</dd>
      <dt>Model</dt><dd className="mono">{prediction.model_version}</dd>
      <dt>Inference latency</dt><dd>{prediction.inference_latency_ms?.toFixed(1)} ms</dd></dl></>}
  </Panel>{explanation && <Panel title="Measured score sensitivity"><Evidence data={explanation} /></Panel>}</>;
}

type Case = { transaction_id: string; step: number; risk_score: number; reviewed: boolean };
type Review = { disposition: string; note: string; reviewed_at: string };
type Detail = { prediction: Prediction; reviews: Review[] };

export function Queue({ id, select }: Selection) {
  const [refresh, setRefresh] = useState(0);
  const [offset, setOffset] = useState(0);
  const { data, error } = useLoad<Case[]>('/investigations?offset=' + offset, refresh);
  const [open, setOpen] = useState(false);
  const { data: detail, error: detailError } = useLoad<Detail>(
    open && id ? '/investigations/' + id : '/investigations/0', refresh);
  const [note, setNote] = useState('');
  const [disposition, setDisposition] = useState('reviewed');
  const [saveError, setSaveError] = useState('');
  const [exporting, setExporting] = useState(false);
  function show(value: string) {
    select(value); setNote(''); setOpen(true); setSaveError('');
  }
  async function review(event: FormEvent) {
    event.preventDefault();
    setSaveError('');
    try {
      await send('/feedback/review', { transaction_id: id, disposition, note });
      setRefresh((value) => value + 1);
      setNote('');
    } catch (reason) { setSaveError((reason as Error).message); }
  }
  async function exportReport() {
    setSaveError('');
    setExporting(true);
    try {
      downloadFile('argus-investigation-' + id + '.json', await investigationReport(id));
    } catch (reason) { setSaveError((reason as Error).message); }
    finally { setExporting(false); }
  }
  return <div className="split"><Panel title="Prioritized cases"><Notice message={error} />
    {data?.length ? <table><thead><tr><th>Transaction</th><th>Snapshot</th><th>Score</th><th>Review</th></tr></thead><tbody>
      {data.map((item) => <tr key={item.transaction_id}><td><button className="text-button" onClick={() => show(item.transaction_id)}>
        {item.transaction_id}</button></td><td>{item.step}</td><td>{percent(item.risk_score)}</td>
        <td>{item.reviewed ? 'Reviewed' : 'Open'}</td></tr>)}
    </tbody></table> : <p className="muted">No prioritized cases to display.</p>}
    <div className="toolbar"><button disabled={!offset} onClick={() => setOffset(offset - 25)}>Previous</button>
      <button disabled={data?.length !== 25} onClick={() => setOffset(offset + 25)}>Next</button></div></Panel>
    <Panel title={open ? 'Review transaction ' + id : 'Case detail'}>
      <Notice message={saveError || (open ? detailError : '')} />
      {open && detail?.prediction.transaction_id === id ? <><dl><dt>Risk score</dt><dd>{percent(detail.prediction.risk_score)}</dd>
        <dt>Observation</dt><dd>Snapshot {detail.prediction.observation_step}</dd></dl>
        <form className="review-form" onSubmit={review}>
          <label>Disposition<select value={disposition} onChange={(event) => setDisposition(event.target.value)}>
            <option value="reviewed">Reviewed</option><option value="unconfirmed">Unconfirmed</option>
            <option value="escalated">Escalated for review</option>
          </select></label>
          <label>Review note<textarea maxLength={2000} value={note} onChange={(event) => setNote(event.target.value)} /></label>
          <button>Save review</button></form>
        <div className="toolbar"><button type="button" disabled={exporting} onClick={exportReport}>
          {exporting ? 'Preparing report…' : 'Export investigation JSON'}</button></div>
        <h3>Review history</h3>
        {detail.reviews.length ? detail.reviews.map((item, i) => <div key={item.reviewed_at + i} className="review">
          <strong>{item.disposition}</strong><p>{item.note}</p>
          <time>{new Date(item.reviewed_at).toLocaleString()}</time></div>) : <p className="muted">No reviews recorded.</p>}</> :
        <p className="muted">Select a transaction from the queue.</p>}</Panel></div>;
}
