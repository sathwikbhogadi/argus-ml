import { useEffect, useState } from 'react';

let sessionToken = '';

export function setSessionToken(value: string) {
  sessionToken = value.trim();
}

function headersFor(input?: HeadersInit) {
  const headers = new Headers(input);
  if (sessionToken) headers.set('Authorization', 'Bearer ' + sessionToken);
  return headers;
}

export async function query<T>(path: string, options?: RequestInit): Promise<T> {
  const headers = headersFor(options?.headers);
  if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  const response = await fetch('/api' + path, {
    ...options, headers,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'Request failed (' + response.status + ')');
  }
  return response.json() as Promise<T>;
}

export function send<T>(path: string, value: unknown): Promise<T> {
  return query<T>(path, { method: 'POST', body: JSON.stringify(value) });
}

export async function downloadReport(path: string): Promise<Blob> {
  const response = await fetch('/api' + path, { headers: headersFor() });
  if (!response.ok) throw new Error('Report export failed (' + response.status + ')');
  return response.blob();
}

export async function investigationReport(id: string): Promise<Blob> {
  const response = await fetch('/api/reports/investigations/' + encodeURIComponent(id), { headers: headersFor() });
  if (!response.ok) throw new Error('Report export failed (' + response.status + ')');
  return response.blob();
}

export function useLoad<T>(path: string, revision = 0) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    setData(undefined);
    setError('');
    query<T>(path, { signal: controller.signal }).then(setData).catch((reason: Error) => {
      if (!controller.signal.aborted) setError(reason.message);
    });
    return () => controller.abort();
  }, [path, revision]);
  return { data, error };
}

export const percent = (value: number | null | undefined) =>
  value == null ? '—' : new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 }).format(value);

export type Prediction = {
  transaction_id: string; risk_score: number; score_type: string; uncertainty: number | null;
  calibrated_probability: number | null; review_recommendation: string; observation_step: number;
  predicted_at: string; model_version: string; fixture: boolean; inference_latency_ms?: number;
};
export type Explanation = {
  method: string; original_score: number; limitation: string;
  features: { name: string; score_change: number }[];
  edges: { source: string; target: string; score_change: number }[];
};
export type Neighborhood = {
  nodes: { id: string; step: number; risk: number | null }[];
  edges: { source: string; target: string; relation: string }[]; truncated: boolean;
};
export type SnapshotActivity = { step: number; analyzed: number; flagged: number; reviewed: number; mean_score: number };
export type Summary = { analyzed_records: number; flagged_cases: number; review_backlog: number;
  model_version: string; source: string; fixture: boolean; cutoff: number; activity: SnapshotActivity[]; };
export type Metric = { ap: number | null; roc_auc: number | null; f1: number; fpr: number | null;
  brier?: number; ece?: number; prevalence: number; confusion_matrix: number[][];
  curves?: { pr: { x: number; y: number }[]; roc: { x: number; y: number }[] }; };
export type Experiment = {
  model: { model: string; run_id: string; fixture: boolean; protocol: string };
  splits: { train: number[]; validation: number[] | null; test: number[] | null };
  metrics: { validation?: Metric; test?: Metric; by_snapshot: Record<string, Metric> };
  resources: { training_seconds: number; device: string; rows_scored: number;
    snapshot_inference_seconds: Record<string, number> };
};
