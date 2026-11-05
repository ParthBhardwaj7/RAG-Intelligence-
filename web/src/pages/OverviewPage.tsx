import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Empty, ErrorNote, Metric, StatusPill, formatUsd } from "../ui";

type Summary = {
  documents: { total: number; ready: number; processing: number; failed: number; by_status: Record<string, number> };
  queries: {
    total: number;
    cache_hit_rate: number;
    avg_latency_ms: number | null;
    p95_latency_ms: number | null;
    input_tokens: number;
    output_tokens: number;
    estimated_cost_usd: number;
    scope: string;
  };
  queue_depth: number | null;
  dependencies: Record<string, boolean>;
  recent_documents: Array<{ document_id: string; filename: string; status: string }>;
  recent_queries: Array<{ query_id: string; query: string; cache_hit: boolean; latency_ms: number }>;
  latency_series: Array<{ latency_ms: number; cache_hit: boolean }>;
};

export function OverviewPage() {
  const [data, setData] = useState<Summary | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<Summary>("/api/v1/studio/summary").then(setData).catch((err) => setError(err instanceof Error ? err.message : "Summary unavailable"));
  }, []);

  if (error) return <ErrorNote message={error} />;
  if (!data) return <div className="text-sm text-slate-500">Loading overview…</div>;
  const maxLatency = Math.max(1, ...data.latency_series.map((point) => point.latency_ms));
  const statusEntries = Object.entries(data.documents.by_status);
  const maxStatus = Math.max(1, ...statusEntries.map(([, count]) => count));

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold">Overview</h1>
        <p className="text-sm text-slate-600">Counts and latency are from your account. Query stats use the latest {data.queries.scope.replace("_", " ")} records.</p>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Documents" value={String(data.documents.total)} />
        <Metric label="Ready" value={String(data.documents.ready)} />
        <Metric label="Processing" value={String(data.documents.processing)} />
        <Metric label="Failed" value={String(data.documents.failed)} />
        <Metric label="Queries" value={String(data.queries.total)} hint="Recent window" />
        <Metric label="Cache hit rate" value={`${Math.round(data.queries.cache_hit_rate * 100)}%`} />
        <Metric label="Avg latency" value={data.queries.avg_latency_ms == null ? "n/a" : `${data.queries.avg_latency_ms.toFixed(0)} ms`} hint={data.queries.p95_latency_ms == null ? undefined : `p95 ${data.queries.p95_latency_ms} ms`} />
        <Metric label="Estimated cost" value={formatUsd(data.queries.estimated_cost_usd)} hint={`${data.queries.input_tokens} in / ${data.queries.output_tokens} out tokens`} />
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Document lifecycle">
          {statusEntries.length === 0 ? <Empty title="No documents" body="Upload a PDF to populate this chart." /> : statusEntries.map(([status, count]) => (
            <Bar key={status} label={status} value={count} max={maxStatus} />
          ))}
        </Panel>
        <Panel title="Recent query latency">
          {data.latency_series.length === 0 ? <Empty title="No queries" body="Latency appears after you ask a question." /> : (
            <div className="flex h-28 items-end gap-1">
              {data.latency_series.map((point, index) => (
                <div key={index} title={`${point.latency_ms} ms`} className={`w-2 rounded-sm ${point.cache_hit ? "bg-emerald-500" : "bg-blue-700"}`} style={{ height: `${Math.max(8, (point.latency_ms / maxLatency) * 100)}%` }} />
              ))}
            </div>
          )}
          <p className="mt-2 text-xs text-slate-500">Blue is a cache miss. Green is a cache hit. Queue depth: {data.queue_depth ?? "unavailable"}.</p>
        </Panel>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Recent documents">
          {data.recent_documents.length === 0 ? <p className="text-sm text-slate-500">None yet.</p> : data.recent_documents.map((doc) => (
            <Link key={doc.document_id} to={`/documents/${doc.document_id}`} className="flex items-center justify-between py-2 text-sm">
              <span>{doc.filename}</span>
              <StatusPill status={doc.status} />
            </Link>
          ))}
        </Panel>
        <Panel title="Dependency health">
          {Object.entries(data.dependencies).map(([name, ok]) => (
            <div key={name} className="flex justify-between py-1 text-sm"><span>{name}</span><span>{ok ? "ready" : "unavailable"}</span></div>
          ))}
        </Panel>
      </div>
    </div>
  );
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return <section className="rounded-lg border border-line bg-white p-4"><h2 className="mb-3 font-semibold">{title}</h2>{children}</section>;
}

function Bar({ label, value, max }: { label: string; value: number; max: number }) {
  return (
    <div className="mb-2">
      <div className="mb-1 flex justify-between text-xs text-slate-600"><span>{label}</span><span>{value}</span></div>
      <div className="h-2 rounded bg-slate-100"><div className="h-2 rounded bg-blue-700" style={{ width: `${(value / max) * 100}%` }} /></div>
    </div>
  );
}
