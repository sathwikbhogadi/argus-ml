import { FormEvent, useState } from 'react';
import { percent, query, useLoad } from './client';
import { Notice, Panel, Tiles } from './ui';

type WalletModel = { id: string; kind: string; calibrated: boolean; ap: number };
type Observation = { address: string; model: string; snapshot: number; risk: number;
  uncertainty: number; calibrated: boolean; review: boolean;
  evidence: { transaction_id: string; snapshot: number; relation: string }[] };

export function WalletAnalysis() {
  const models = useLoad<WalletModel[]>('/wallet-models');
  const [address, setAddress] = useState('');
  const [selected, setSelected] = useState('');
  const [result, setResult] = useState<Observation>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const model = selected || models.data?.find((item) => item.kind === 'temporal-sage')?.id || models.data?.[0]?.id;
  async function inspect(event: FormEvent) {
    event.preventDefault();
    if (!model) return;
    setResult(undefined);
    setBusy(true);
    setError('');
    try { setResult(await query<Observation>('/wallets/' + encodeURIComponent(address.trim()) + '?model=' + model)); }
    catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }
  return <>
    <Panel title="Elliptic++ wallet analysis">
      <p className="muted">Look up a recorded held-out wallet observation. Published wallet labels have no arrival timestamps.</p>
      <Notice message={models.error || error} />
      {models.data?.length === 0 && <p className="muted">No trained Elliptic++ wallet artifacts are loaded.</p>}
      <form className="controls" onSubmit={(event) => { void inspect(event); }}>
        <label>Wallet address <input autoComplete="off" value={address}
          onChange={(event) => setAddress(event.target.value)} pattern="[A-Za-z0-9]{15,96}" required /></label>
        <label>Wallet model <select value={model ?? ''} onChange={(event) => setSelected(event.target.value)}>
          {(models.data ?? []).map((item) => <option value={item.id} key={item.id}>{item.kind}</option>)}
        </select></label>
        <button disabled={!model || busy}>{busy ? 'Loading observation…' : 'Inspect wallet'}</button>
      </form>
    </Panel>
    {result && <>
      <Tiles data={[[result.calibrated ? 'Calibrated probability' : 'Probability estimate', percent(result.risk)],
        ['Predictive entropy', percent(result.uncertainty)], ['Observed through snapshot', result.snapshot],
        ['Review recommendation', result.review ? 'Review' : 'Routine']]}/>
      <Panel title="Observed transaction relationships">
        <p className="mono">{result.address}</p>
        <p className="muted">Model {result.model}. The bounded list shows input relationships available by the recorded snapshot.</p>
        <div className="scroll"><table><thead><tr><th>Transaction</th><th>Wallet relationship</th><th>Snapshot</th></tr></thead>
          <tbody>{result.evidence.map((edge, index) => <tr key={index}>
            <td className="mono">{edge.transaction_id}</td><td>{edge.relation}</td><td>{edge.snapshot}</td>
          </tr>)}</tbody></table></div>
      </Panel>
    </>}
  </>;
}
