import { useEffect, useRef, useState } from 'react';
import { Neighborhood, Explanation, percent, query } from './client';
import { Notice, Panel, TransactionInput } from './ui';

export function NetworkGraph({ graph, center, explanation, select, unit = 'transaction' }: {
  graph: Neighborhood; center: string; explanation: Explanation | null; select: (id: string) => void;
  unit?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const others = graph.nodes.filter((node) => node.id !== center);
  const { width, height } = size;
  const radius = Math.min(width * 0.37, height * 0.37);
  const points = new Map(graph.nodes.map(({ id }) => {
    const i = others.findIndex((node) => node.id === id);
    const angle = -Math.PI / 2 + 2 * Math.PI * i / Math.max(1, others.length);
    const ring = others.length > 16 && i % 2 ? radius * 0.68 : radius;
    return [id, id === center ? [width / 2, height / 2] :
      [width / 2 + ring * Math.cos(angle), height / 2 + ring * Math.sin(angle)]];
  }));
  useEffect(() => {
    if (!frame.current) return;
    const observer = new ResizeObserver(([entry]) => setSize({
      width: entry.contentRect.width, height: entry.contentRect.height,
    }));
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const el = canvas.current;
    const context = el?.getContext('2d');
    if (!el || !context || !width || !height) return;
    const scale = window.devicePixelRatio;
    el.width = width * scale;
    el.height = height * scale;
    context.scale(scale, scale);
    for (const edge of graph.edges) {
      const start = points.get(edge.source);
      const end = points.get(edge.target);
      if (!start || !end) continue;
      const important = explanation?.edges.some((item) => item.source === edge.source && item.target === edge.target);
      context.strokeStyle = important ? '#e6b987' : '#46667a';
      context.fillStyle = context.strokeStyle;
      context.lineWidth = important ? 2.5 : 1.25;
      const angle = Math.atan2(end[1] - start[1], end[0] - start[0]);
      const x = end[0] - 15 * Math.cos(angle);
      const y = end[1] - 15 * Math.sin(angle);
      context.beginPath();
      context.moveTo(start[0], start[1]);
      context.lineTo(x, y);
      context.stroke();
      context.beginPath();
      context.moveTo(x, y);
      context.lineTo(x - 8 * Math.cos(angle - 0.5), y - 8 * Math.sin(angle - 0.5));
      context.lineTo(x - 8 * Math.cos(angle + 0.5), y - 8 * Math.sin(angle + 0.5));
      context.closePath();
      context.fill();
    }
  });
  return <div ref={frame} className="network">
    <canvas ref={canvas} aria-hidden="true" />
    {width > 0 && graph.nodes.map((node) => <button key={node.id}
      className={'node ' + (node.id === center ? 'center' : '')}
      style={{ left: points.get(node.id)?.[0], top: points.get(node.id)?.[1], backgroundColor:
        node.id === center ? '#76edce' : (node.risk ?? 0) >= 0.5 ? '#e6b987' : '#66a5c9' }}
      aria-label={'Inspect ' + unit + ' ' + node.id + (node.risk == null ? '' : ', score ' + percent(node.risk))}
      title={node.id + ' · ' + percent(node.risk)} onClick={() => select(node.id)} />)}
  </div>;
}

export function Network({ id, select }: { id: string; select: (id: string) => void }) {
  const [graph, setGraph] = useState<Neighborhood>();
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [first, setFirst] = useState(1);
  const [last, setLast] = useState(49);
  const [error, setError] = useState('');
  const [requestIndex, setRequestIndex] = useState(0);
  const [request, setRequest] = useState({ id: '', first: 1, last: 49 });
  useEffect(() => {
    if (!request.id) return;
    const controller = new AbortController();
    setError('');
    setExplanation(null);
    setGraph(undefined);
    query<Neighborhood>('/graph/neighborhood/' + request.id + '?first=' + request.first + '&last=' + request.last,
      { signal: controller.signal }).then(setGraph).catch((reason: Error) => {
      if (!controller.signal.aborted) setError(reason.message);
    });
    return () => controller.abort();
  }, [request, requestIndex]);
  function load(value: string) {
    select(value);
    setRequest({ id: value, first, last });
    setRequestIndex((i) => i + 1);
  }
  return <><Panel title="Bounded payment neighborhood">
    <TransactionInput id={id} run={load}>
      <label>From snapshot <input type="number" min={1} max={49} value={first}
        onChange={(event) => setFirst(+event.target.value)} /></label>
      <label>Through snapshot <input type="number" min={1} max={49} value={last}
        onChange={(event) => setLast(+event.target.value)} /></label>
    </TransactionInput>
    <Notice message={error} />
    {graph && <><NetworkGraph graph={graph} center={request.id} select={load} explanation={explanation} />
      <div className="toolbar"><span>{graph.nodes.length} transactions · {graph.edges.length} payment edges
        {graph.truncated ? ' · limited results' : ''}</span>
        <button onClick={() => query<Explanation>('/explanations/' + request.id).then(setExplanation)
          .catch((reason: Error) => setError(reason.message))}>Show model evidence</button></div>
      {explanation && <p className="muted">{explanation.method} · {explanation.limitation}</p>}</>}
  </Panel>{graph && <Panel title="Observed relationships"><div className="scroll"><table><thead>
    <tr><th>Source</th><th>Destination</th><th>Relationship</th></tr></thead>
    <tbody>{graph.edges.map((edge) => <tr key={edge.source + '-' + edge.target}>
      <td><button className="text-button" onClick={() => load(edge.source)}>{edge.source}</button></td>
      <td><button className="text-button" onClick={() => load(edge.target)}>{edge.target}</button></td><td>{edge.relation}</td>
    </tr>)}</tbody></table></div></Panel>}</>;
}
