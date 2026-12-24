import { ReactNode, useEffect, useState } from 'react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

export function Panel({ title, children }: { title: string; children: ReactNode }) {
  return <section className="panel"><h2>{title}</h2>{children}</section>;
}

export function Notice({ message }: { message?: string }) {
  return message ? <p className="notice" role="status">{message}</p> : null;
}

export function Tiles({ data }: { data: [string, ReactNode][] }) {
  return <div className="tiles">{data.map(([name, value]) => <div className="tile" key={name}>
    <span>{name}</span><strong>{value}</strong></div>)}</div>;
}

export function TransactionInput({ id, run, children }: {
  id: string; run: (id: string) => void; children?: ReactNode;
}) {
  const [value, setValue] = useState(id);
  useEffect(() => setValue(id), [id]);
  return <form className="controls" onSubmit={(event) => { event.preventDefault(); run(value); }}>
    <label>Transaction ID <input value={value} onChange={(event) => setValue(event.target.value)}
      inputMode="numeric" pattern="[0-9]{1,19}" required placeholder="Enter a dataset ID" /></label>
    {children}<button type="submit">Load transaction</button>
  </form>;
}

export function Chart({ data, keys, fraction = false }: {
  data: object[]; keys: [string, string][]; fraction?: boolean;
}) {
  if (!data.length) return <p className="muted">No observations available.</p>;
  return <ResponsiveContainer width="100%" height={245}>
    <LineChart data={data}>
      <CartesianGrid stroke="#26333e" strokeDasharray="3 5" vertical={false} />
      <XAxis dataKey="x" type="number" domain={fraction ? [0, 1] : ['dataMin', 'dataMax']} stroke="#8595a5" />
      <YAxis stroke="#8595a5" domain={[0, 1]} />
      <Tooltip contentStyle={{ background: '#17232d', borderColor: '#344754', color: '#f1f6fa' }} />
      {keys.map(([key, name], index) => <Line key={key} dataKey={key} name={name}
        stroke={index === 0 ? '#76edce' : '#e6b987'} strokeWidth={2} isAnimationActive={false} dot={false} />)}
    </LineChart>
  </ResponsiveContainer>;
}
