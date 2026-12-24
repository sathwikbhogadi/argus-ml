import { useState } from 'react';
import { percent, Prediction, query, useLoad } from './client';
import { Notice, Panel } from './ui';
import { IbmBatches } from './IbmBatches';

type Imported = { import_id: string; rows: number; positives: number; version: string; uploaded_at: string; format?: string };
type Batch = { predictions: Prediction[]; rejected: { row: number; transaction_id: string; status: string }[] };

export function downloadFile(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function batchCsv(result: Batch) {
  const data: string[][] = [['transaction_id', 'status', 'risk_score', 'uncertainty', 'model_version']];
  result.predictions.forEach((row) => data.push([
    row.transaction_id, 'scored', String(row.risk_score),
    row.uncertainty == null ? '' : String(row.uncertainty), row.model_version,
  ]));
  result.rejected.forEach((row) => data.push([row.transaction_id, row.status, '', '', '']));
  const body = data.map((row) => row.map((value) => '"' + value.replaceAll('"', '""') + '"').join(',')).join('\r\n');
  downloadFile('argus-batch.csv', new Blob([body], { type: 'text/csv;charset=utf-8' }));
}

export function Workflows({ investigate }: { investigate: (id: string) => void }) {
  const [batchFile, setBatchFile] = useState<File>();
  const [uploadFile, setUploadFile] = useState<File>();
  const [batch, setBatch] = useState<Batch>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const [revision, setRevision] = useState(0);
  const imports = useLoad<Imported[]>('/datasets/imports', revision);

  async function submit(kind: 'batch' | 'upload') {
    const file = kind === 'batch' ? batchFile : uploadFile;
    if (!file) return;
    const max = kind === 'batch' ? 16_384 : 512 * 1024 * 1024;
    if (file.size > max) {
      setError(kind === 'batch' ? 'The batch file must be 16 KiB or smaller.' : 'The release file exceeds 512 MiB.');
      return;
    }
    setBusy(kind);
    setError('');
    if (kind === 'batch') setBatch(undefined);
    try {
      const contentType = kind === 'upload' && file.name.toLowerCase().endsWith('.parquet')
        ? 'application/vnd.apache.parquet' : 'text/csv';
      const options = { method: 'POST', headers: { 'Content-Type': contentType }, body: file };
      if (kind === 'batch') setBatch(await query<Batch>('/predict/batch/csv', options));
      else {
        await query<Imported>('/datasets/imports', options);
        setRevision((value) => value + 1);
      }
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy('');
    }
  }
  return <>
    <Notice message={error} />
    <Panel title="Batch inference">
      <p className="muted">Choose a UTF-8 CSV with a <code>transaction_id</code> column and up to 500 IDs from the active Elliptic run.</p>
      <form className="controls" onSubmit={(event) => { event.preventDefault(); void submit('batch'); }}>
        <label>Transaction ID list <input type="file" accept=".csv,text/csv"
          onChange={(event) => setBatchFile(event.target.files?.[0])} /></label>
        <button disabled={!batchFile || Boolean(busy)}>{busy === 'batch' ? 'Scoring…' : 'Score batch'}</button>
      </form>
      {batch && <>
        <p role="status">{batch.predictions.length} scored · {batch.rejected.length} unavailable</p>
        <button onClick={() => batchCsv(batch)}>Download batch CSV</button>
        {batch.predictions.length > 0 && <div className="scroll"><table><thead><tr><th>Transaction</th><th>Risk score</th><th>Uncertainty</th></tr></thead>
          <tbody>{batch.predictions.map((item, index) => <tr key={index}>
            <td><button className="text-button" onClick={() => investigate(item.transaction_id)}>{item.transaction_id}</button></td>
            <td>{percent(item.risk_score)}</td><td>{percent(item.uncertainty)}</td></tr>)}</tbody></table></div>}
        {batch.rejected.length > 0 && <p className="muted">Unavailable CSV rows: {batch.rejected.map((item) => item.row).join(', ')}</p>}
      </>}
    </Panel>
    <Panel title="IBM AML dataset upload">
      <p className="muted">Upload an IBM AML transaction CSV or canonical Parquet file for local validation.</p>
      <form className="controls" onSubmit={(event) => { event.preventDefault(); void submit('upload'); }}>
        <label>IBM AML data file <input type="file" accept=".csv,.parquet,text/csv,application/vnd.apache.parquet"
          onChange={(event) => setUploadFile(event.target.files?.[0])} /></label>
        <button disabled={!uploadFile || Boolean(busy)}>{busy === 'upload' ? 'Validating…' : 'Validate and stage'}</button>
      </form>
      <Notice message={imports.error} />
      {imports.data?.length ? <div className="scroll"><table><thead><tr><th>Import</th><th>Rows</th><th>Positive tags</th><th>Uploaded</th></tr></thead>
        <tbody>{imports.data.map((item) => <tr key={item.import_id}>
          <td className="mono">{item.import_id}</td><td>{item.rows.toLocaleString()}</td>
          <td>{item.positives.toLocaleString()}</td><td>{new Date(item.uploaded_at).toLocaleString()}</td>
        </tr>)}</tbody></table></div> : <p className="muted">No staged IBM AML releases.</p>}
    </Panel>
    <IbmBatches datasets={imports.data ?? []} />
  </>;
}
