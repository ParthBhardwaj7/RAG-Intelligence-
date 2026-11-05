import { useEffect, useState } from "react";
import { api, ApiError, type DocumentItem, type QueryResult, type QuerySource } from "../api";
import { Button, Empty, ErrorNote, StatusPill, formatUsd, inputClass } from "../ui";

const INSUFFICIENT = "I don't have enough information in the provided documents to answer this.";

export function AskPage() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<QueryResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [active, setActive] = useState<QuerySource | null>(null);

  useEffect(() => {
    api<{ items: DocumentItem[] }>("/api/v1/documents?status=READY&limit=100")
      .then((data) => setDocuments(data.items))
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load documents"));
  }, []);

  async function ask(text = question) {
    setError("");
    setLoading(true);
    try {
      const payload = await api<QueryResult>("/api/v1/query", {
        method: "POST",
        body: JSON.stringify({ query: text, document_ids: selected, top_k: 8 }),
      });
      setResult(payload);
      setActive(payload.sources[0] ?? null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  }

  const insufficient = result != null && (result.sources.length === 0 || result.answer === INSUFFICIENT);

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(280px,0.8fr)]">
      <section className="space-y-4">
        <div>
          <h1 className="text-2xl font-semibold">Ask AI</h1>
          <p className="text-sm text-slate-600">Answers are generated from the documents you select. Citations point at retrieved chunks.</p>
        </div>
        {error ? <ErrorNote message={error} /> : null}
        <div className="rounded-lg border border-line bg-white p-3">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Document scope</div>
          <div className="mt-2 flex flex-wrap gap-2">
            {documents.length === 0 ? <span className="text-sm text-slate-500">No READY documents.</span> : documents.map((doc) => {
              const on = selected.includes(doc.document_id);
              return (
                <button
                  key={doc.document_id}
                  className={`rounded-full border px-3 py-1 text-sm ${on ? "border-blue-700 bg-blue-50" : "border-line"}`}
                  onClick={() => setSelected((current) => on ? current.filter((id) => id !== doc.document_id) : [...current, doc.document_id])}
                >
                  {doc.filename}
                </button>
              );
            })}
          </div>
          {selected.length === 0 ? <p className="mt-2 text-xs text-slate-500">No filter selected: the query searches all of your READY documents.</p> : null}
        </div>
        <div className="flex flex-wrap gap-2">
          {["What are the key figures?", "Which page mentions revenue?"].map((example) => (
            <button key={example} className="rounded-full border border-line bg-white px-3 py-1 text-xs" onClick={() => { setQuestion(example); void ask(example); }}>
              {example}
            </button>
          ))}
        </div>
        <textarea className={`${inputClass} min-h-28`} aria-label="Question" value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask a question about your documents" />
        <Button disabled={loading || question.trim().length === 0} onClick={() => void ask()}>{loading ? "Asking…" : "Ask"}</Button>
        {result ? (
          <article className="rounded-lg border border-line bg-white p-4">
            <div className="text-xs uppercase tracking-wide text-slate-500">Generated answer</div>
            {insufficient ? (
              <div className="mt-3 rounded-md bg-amber-50 px-3 py-3 text-sm text-amber-900">
                The documents do not contain enough evidence to answer this. No citation was invented.
              </div>
            ) : (
              <div className="mt-3 whitespace-pre-wrap text-sm leading-7">{renderAnswer(result.answer, result.sources, setActive)}</div>
            )}
          </article>
        ) : (
          <Empty title="No question yet" body="Select documents and ask something that should be supported by their text." />
        )}
      </section>
      <aside className="space-y-3">
        <div className="rounded-lg border border-line bg-white p-4">
          <h2 className="font-semibold">Evidence</h2>
          {result && result.sources.length > 0 ? result.sources.map((source, index) => (
            <button key={`${source.chunk_id}-${index}`} className={`mt-3 block w-full rounded-md border px-3 py-2 text-left text-sm ${active?.chunk_id === source.chunk_id ? "border-blue-700 bg-blue-50" : "border-line"}`} onClick={() => setActive(source)}>
              <div className="font-medium">[{index + 1}] {source.filename} · page {source.page}</div>
              <div className="text-xs text-slate-700">{source.chunk_id} · score {source.score.toFixed(3)}</div>
            </button>
          )) : <p className="mt-2 text-sm text-slate-500">Supporting snippets appear here after a grounded answer.</p>}
          {active ? <p className="mt-3 whitespace-pre-wrap border-t border-line pt-3 text-sm leading-6">{active.snippet}</p> : null}
        </div>
        {result ? (
          <div className="rounded-lg border border-line bg-white p-4 text-sm">
            <h2 className="font-semibold">Query metadata</h2>
            <dl className="mt-2 space-y-1 text-slate-700">
              <Row label="Latency" value={`${result.metadata.latency_ms} ms`} />
              <Row label="Tokens" value={`${result.metadata.input_tokens} in / ${result.metadata.output_tokens} out`} />
              <Row label="Estimated cost" value={formatUsd(result.metadata.estimated_cost_usd)} />
              <Row label="Cache" value={result.metadata.cache_hit ? "hit" : "miss"} />
              <Row label="Model" value={result.metadata.model} />
              <Row label="Trace" value={result.metadata.trace_id || "not recorded"} />
            </dl>
            <div className="mt-2"><StatusPill status={result.metadata.cache_hit ? "CACHE HIT" : "CACHE MISS"} /></div>
          </div>
        ) : null}
      </aside>
    </div>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return <div className="flex justify-between gap-3"><dt className="text-slate-500">{label}</dt><dd className="text-right">{value}</dd></div>;
}

function renderAnswer(answer: string, sources: QuerySource[], onClick: (source: QuerySource) => void) {
  const parts = answer.split(/(\[\d+\])/g);
  return parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return <span key={index}>{part}</span>;
    const source = sources[Number(match[1]) - 1];
    if (!source) return <span key={index}>{part}</span>;
    return (
      <button key={index} className="citation-mark" onClick={() => onClick(source)}>
        {part}
      </button>
    );
  });
}
