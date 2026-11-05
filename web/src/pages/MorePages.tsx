import { useEffect, useState } from "react";
import { api, ApiError, type DocumentItem, type SettingsView } from "../api";
import { Button, Empty, ErrorNote, Metric, formatUsd, inputClass } from "../ui";

type ActivityItem = {
  query_id: string;
  query: string;
  created_at: string;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  cache_hit: boolean;
  trace_id: string | null;
  model: string;
  answer?: string;
};

export function ActivityPage() {
  const [items, setItems] = useState<ActivityItem[]>([]);
  const [selected, setSelected] = useState<ActivityItem | null>(null);
  const [settings, setSettings] = useState<SettingsView | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");

  useEffect(() => {
    Promise.all([
      api<{ items: ActivityItem[] }>("/api/v1/activity/queries?limit=100"),
      api<SettingsView>("/api/v1/settings"),
    ]).then(([activity, config]) => {
      setItems(activity.items);
      setSettings(config);
    }).catch((err) => setError(err instanceof Error ? err.message : "Activity unavailable"));
  }, []);

  async function open(item: ActivityItem) {
    const detail = await api<ActivityItem>(`/api/v1/activity/queries/${item.query_id}`);
    setSelected(detail);
  }

  const visible = items.filter((item) => item.query.toLowerCase().includes(filter.toLowerCase()) || (item.trace_id ?? "").includes(filter));
  if (error) return <ErrorNote message={error} />;

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Activity</h1>
      {settings && !settings.langfuse_configured ? (
        <div className="rounded-md border border-line bg-white px-3 py-2 text-sm text-slate-600">External tracing is disabled. Trace IDs appear only when Langfuse credentials are configured.</div>
      ) : null}
      <input className={inputClass} aria-label="Filter activity" placeholder="Filter by question or trace id" value={filter} onChange={(e) => setFilter(e.target.value)} />
      {visible.length === 0 ? <Empty title="No activity" body="Queries you ask are recorded here." /> : (
        <div className="overflow-x-auto rounded-lg border border-line bg-white">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-line text-xs uppercase text-slate-500"><tr><th className="px-3 py-2">When</th><th className="px-3 py-2">Question</th><th className="px-3 py-2">Latency</th><th className="px-3 py-2">Cache</th><th className="px-3 py-2">Cost</th></tr></thead>
            <tbody>
              {visible.map((item) => (
                <tr key={item.query_id} className="cursor-pointer border-b border-line" onClick={() => void open(item)}>
                  <td className="px-3 py-2 whitespace-nowrap">{new Date(item.created_at).toLocaleString()}</td>
                  <td className="px-3 py-2">{item.query}</td>
                  <td className="px-3 py-2">{item.latency_ms} ms</td>
                  <td className="px-3 py-2">{item.cache_hit ? "hit" : "miss"}</td>
                  <td className="px-3 py-2">{formatUsd(item.estimated_cost_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {selected ? (
        <section className="rounded-lg border border-line bg-white p-4 text-sm">
          <h2 className="font-semibold">Trace detail</h2>
          <p className="mt-2 whitespace-pre-wrap">{selected.answer}</p>
          <dl className="mt-3 space-y-1 text-slate-600">
            <div>Query id {selected.query_id}</div>
            <div>Model {selected.model}</div>
            <div>Tokens {selected.input_tokens} in / {selected.output_tokens} out</div>
            <div>Trace {selected.trace_id ?? "none — Langfuse did not return an id"}</div>
          </dl>
        </section>
      ) : null}
    </div>
  );
}

type Usage = {
  query_count: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  average_cost_per_query_usd: number;
  cache_hit_estimated_cost_usd: number;
  cache_miss_estimated_cost_usd: number;
  by_model: Array<{ model: string; query_count: number; estimated_cost_usd: number; input_tokens: number; output_tokens: number }>;
  series: Array<{ date: string; queries: number; estimated_cost_usd: number }>;
  provider_mode: string;
  cost_is_estimate: boolean;
  actual_provider_spend_usd: number | null;
  note: string;
};

export function UsagePage() {
  const [data, setData] = useState<Usage | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api<Usage>("/api/v1/usage").then(setData).catch((err) => setError(err instanceof Error ? err.message : "Usage unavailable"));
  }, []);
  if (error) return <ErrorNote message={error} />;
  if (!data) return <div className="text-sm text-slate-500">Loading usage…</div>;
  const max = Math.max(1, ...data.series.map((point) => point.estimated_cost_usd));
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Usage and cost</h1>
      <p className="text-sm text-slate-600">{data.note}</p>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Queries" value={String(data.query_count)} />
        <Metric label="Input tokens" value={String(data.input_tokens)} />
        <Metric label="Output tokens" value={String(data.output_tokens)} />
        <Metric label="Estimated cost" value={formatUsd(data.estimated_cost_usd)} hint={`avg ${formatUsd(data.average_cost_per_query_usd)}`} />
      </div>
      <div className="rounded-lg border border-line bg-white p-4 text-sm">
        <div>Provider mode: {data.provider_mode}</div>
        <div>Recorded provider spend: {data.actual_provider_spend_usd == null ? "not measured (estimate only)" : formatUsd(data.actual_provider_spend_usd)}</div>
        <div>Cache-hit estimated cost {formatUsd(data.cache_hit_estimated_cost_usd)} · cache-miss {formatUsd(data.cache_miss_estimated_cost_usd)}</div>
      </div>
      <section className="rounded-lg border border-line bg-white p-4">
        <h2 className="font-semibold">Estimated cost by day</h2>
        {data.series.length === 0 ? <p className="mt-2 text-sm text-slate-500">No recorded queries.</p> : data.series.map((point) => (
          <div key={point.date} className="mt-2">
            <div className="flex justify-between text-xs"><span>{point.date}</span><span>{point.queries} queries · {formatUsd(point.estimated_cost_usd)}</span></div>
            <div className="h-2 rounded bg-slate-100"><div className="h-2 rounded bg-blue-700" style={{ width: `${(point.estimated_cost_usd / max) * 100}%` }} /></div>
          </div>
        ))}
      </section>
      <section className="rounded-lg border border-line bg-white p-4">
        <h2 className="font-semibold">By model</h2>
        {data.by_model.map((row) => (
          <div key={row.model} className="flex justify-between border-b border-line py-2 text-sm last:border-b-0">
            <span>{row.model}</span>
            <span>{row.query_count} · {row.input_tokens}/{row.output_tokens} tokens · {formatUsd(row.estimated_cost_usd)}</span>
          </div>
        ))}
      </section>
    </div>
  );
}

type Ready = {
  status: string;
  checks: Record<string, boolean>;
  worker: { alive: boolean; consumer: string | null; age_seconds: number | null };
  queue_depth: number | null;
  langfuse_configured: boolean;
  storage_backend: string;
};

export function HealthPage() {
  const [ready, setReady] = useState<Ready | null>(null);
  const [health, setHealth] = useState<string>("");
  const [metrics, setMetrics] = useState("");
  const [error, setError] = useState("");

  async function load() {
    const [live, readiness, metricText] = await Promise.all([
      api<{ status: string; environment: string }>("/health"),
      api<Ready>("/ready"),
      fetch("/metrics").then((response) => response.text()),
    ]);
    setHealth(`${live.status} · ${live.environment}`);
    setReady(readiness);
    const interesting = metricText.split("\n").filter((line) => line.startsWith("rag_") || line.startsWith("# HELP rag_")).slice(0, 40);
    setMetrics(interesting.join("\n") || "No rag_ metrics have been recorded yet.");
  }

  useEffect(() => {
    load().catch((err) => setError(err instanceof Error ? err.message : "Health check failed"));
  }, []);

  if (error) return <ErrorNote message={error} />;
  if (!ready) return <div className="text-sm text-slate-500">Checking dependencies…</div>;
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">System health</h1>
      <p className="text-sm text-slate-600">Liveness is {health}. Readiness is {ready.status}. A healthy API does not mean every dependency is up.</p>
      <div className="grid gap-3 sm:grid-cols-2">
        {Object.entries(ready.checks).map(([name, ok]) => (
          <div key={name} className="rounded-lg border border-line bg-white px-4 py-3">
            <div className="text-xs uppercase text-slate-500">{name}</div>
            <div className="text-lg font-semibold">{ok ? "Ready" : "Unavailable"}</div>
          </div>
        ))}
      </div>
      <div className="rounded-lg border border-line bg-white p-4 text-sm">
        <div>Worker heartbeat: {ready.worker.alive ? `alive (${ready.worker.consumer}, ${ready.worker.age_seconds}s ago)` : "no recent heartbeat"}</div>
        <div>Queue depth: {ready.queue_depth ?? "unavailable"}</div>
        <div>Storage: {ready.storage_backend}</div>
        <div>Langfuse: {ready.langfuse_configured ? "configured" : "disabled"}</div>
      </div>
      <pre className="overflow-auto rounded-lg border border-line bg-ink p-4 text-xs text-slate-100">{metrics}</pre>
    </div>
  );
}

type StageChunk = { chunk_id: string; document_id: string; page: number; score: number; snippet: string; fused_score?: number | null };

export function RetrievalPage() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [query, setQuery] = useState("What was the revenue?");
  const [strategy, setStrategy] = useState("hybrid");
  const [rerank, setRerank] = useState(true);
  const [stages, setStages] = useState<Record<string, StageChunk[]>>({});
  const [error, setError] = useState("");

  useEffect(() => {
    api<{ items: DocumentItem[] }>("/api/v1/documents?status=READY&limit=100").then((data) => setDocuments(data.items)).catch(() => undefined);
  }, []);

  async function inspect() {
    setError("");
    try {
      const result = await api<{ stages: Record<string, StageChunk[]> }>("/api/v1/query/inspect", {
        method: "POST",
        body: JSON.stringify({ query, document_ids: selected, strategy, rerank, top_k: 8 }),
      });
      setStages(result.stages);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Inspection failed");
    }
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Retrieval Explorer</h1>
      <p className="text-sm text-slate-600">This calls the same hybrid retriever as Ask AI and returns the intermediate lists. It does not generate an answer.</p>
      {error ? <ErrorNote message={error} /> : null}
      <div className="flex flex-wrap gap-2">
        {documents.map((doc) => (
          <button key={doc.document_id} className={`rounded-full border px-3 py-1 text-sm ${selected.includes(doc.document_id) ? "border-blue-700 bg-blue-50" : "border-line bg-white"}`} onClick={() => setSelected((current) => current.includes(doc.document_id) ? current.filter((id) => id !== doc.document_id) : [...current, doc.document_id])}>{doc.filename}</button>
        ))}
      </div>
      <textarea className={`${inputClass} min-h-20`} aria-label="Retrieval query" value={query} onChange={(e) => setQuery(e.target.value)} />
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <select className="rounded-md border border-line px-2 py-2" aria-label="Retrieval strategy" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
          <option value="hybrid">Hybrid</option>
          <option value="dense">Dense</option>
          <option value="keyword">BM25</option>
        </select>
        <label className="flex items-center gap-2"><input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} /> Rerank</label>
        <Button onClick={() => void inspect()}>Inspect</Button>
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        {["dense", "keyword", "fused", "reranked", "context"].map((name) => (
          <section key={name} className="rounded-lg border border-line bg-white p-3">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">{name}</h2>
            {(stages[name] ?? []).length === 0 ? <p className="mt-2 text-sm text-slate-500">No rows.</p> : (stages[name] ?? []).map((row, index) => (
              <div key={`${row.chunk_id}-${index}`} className="mt-2 border-t border-line pt-2 text-sm">
                <div className="text-xs text-slate-500">#{index + 1} page {row.page} · score {row.score}{row.fused_score != null ? ` · rrf ${row.fused_score}` : ""}</div>
                <p>{row.snippet}</p>
              </div>
            ))}
          </section>
        ))}
      </div>
    </div>
  );
}

export function EvaluationPage() {
  const [catalog, setCatalog] = useState<{ dataset: string | null; question_count: number; reports: Array<{ name: string; provider?: string }> } | null>(null);
  const [report, setReport] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  const [settings, setSettings] = useState<SettingsView | null>(null);

  useEffect(() => {
    Promise.all([
      api<{ dataset: string | null; question_count: number; reports: Array<{ name: string; provider?: string }> }>("/api/v1/evaluation/reports"),
      api<SettingsView>("/api/v1/settings"),
    ]).then(([data, config]) => {
      setCatalog(data);
      setSettings(config);
    }).catch((err) => setError(err instanceof Error ? err.message : "Evaluation catalog unavailable"));
  }, []);

  async function open(name: string) {
    const body = await api<Record<string, unknown>>(`/api/v1/evaluation/reports/${name}`);
    setReport(body);
  }

  async function run(mode: "offline" | "live") {
    setRunning(true);
    setError("");
    try {
      const result = await api<Record<string, unknown>>("/api/v1/evaluation/runs", { method: "POST", body: JSON.stringify({ mode }) });
      setReport(result);
      const data = await api<NonNullable<typeof catalog>>("/api/v1/evaluation/reports");
      setCatalog(data);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Run failed");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Evaluation Lab</h1>
      <p className="text-sm text-slate-600">Offline runs use the committed dataset with deterministic embeddings. Live runs need a configured chat provider and are stored separately.</p>
      {error ? <ErrorNote message={error} /> : null}
      <div className="flex gap-2">
        <Button disabled={running} onClick={() => void run("offline")}>Run offline</Button>
        <Button kind="ghost" disabled={running || settings?.llm_provider === "offline"} onClick={() => void run("live")}>Run live</Button>
      </div>
      {catalog ? <p className="text-sm">Dataset {catalog.dataset ?? "missing"} · {catalog.question_count} questions</p> : null}
      <ul className="rounded-lg border border-line bg-white">
        {(catalog?.reports ?? []).map((item) => (
          <li key={item.name}><button className="block w-full px-3 py-2 text-left text-sm hover:bg-slate-50" onClick={() => void open(item.name)}>{item.name} {item.provider ? `· ${item.provider}` : ""}</button></li>
        ))}
      </ul>
      {report ? <pre className="max-h-[28rem] overflow-auto rounded-lg border border-line bg-white p-3 text-xs">{JSON.stringify(report, null, 2)}</pre> : <Empty title="No report open" body="Choose a stored report or start an offline run." />}
    </div>
  );
}

export function SettingsPage() {
  const [data, setData] = useState<SettingsView | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api<SettingsView>("/api/v1/settings").then(setData).catch((err) => setError(err instanceof Error ? err.message : "Settings unavailable"));
  }, []);
  if (error) return <ErrorNote message={error} />;
  if (!data) return <div className="text-sm text-slate-500">Loading settings…</div>;
  const rows: Array<[string, string]> = [
    ["Environment", data.environment],
    ["Chat provider", `${data.llm_provider} · ${data.llm_model}`],
    ["Embeddings", `${data.embedding_provider} · ${data.embedding_model} · ${data.embedding_dimensions}d`],
    ["Retrieval", `${data.retrieval.strategy} · rerank ${data.retrieval.rerank_enabled ? "on" : "off"} · top ${data.retrieval.default_top_k}`],
    ["Fusion", `dense ${data.retrieval.dense_weight} / keyword ${data.retrieval.keyword_weight} · context ${data.retrieval.final_context_count}`],
    ["Chunking", `${data.ingest.chunking_strategy} · ${data.ingest.chunk_size} / overlap ${data.ingest.chunk_overlap}`],
    ["Cache", data.cache.enabled ? `on · ${data.cache.ttl_seconds}s` : "off"],
    ["Rate limit", data.rate_limit.enabled ? `${data.rate_limit.requests_per_minute}/min · queries ${data.rate_limit.query_requests_per_minute}/min` : "off"],
    ["Langfuse", data.langfuse_configured ? "configured" : "disabled"],
    ["Storage", data.storage_backend],
  ];
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Settings</h1>
      <p className="text-sm text-slate-600">{data.note}</p>
      <dl className="rounded-lg border border-line bg-white">
        {rows.map(([label, value]) => (
          <div key={label} className="grid gap-1 border-b border-line px-4 py-3 text-sm last:border-b-0 sm:grid-cols-[180px_1fr]">
            <dt className="text-slate-500">{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
