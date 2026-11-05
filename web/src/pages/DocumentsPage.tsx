import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, ApiError, type DocumentItem } from "../api";
import { Button, Empty, ErrorNote, StatusPill, formatBytes } from "../ui";

const STAGES = ["UPLOADED", "PROCESSING", "CHUNKING", "EMBEDDING", "INDEXING", "READY"];

export function DocumentsPage() {
  const [items, setItems] = useState<DocumentItem[]>([]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [sort, setSort] = useState("newest");
  const [busy, setBusy] = useState(false);

  async function load() {
    const params = new URLSearchParams({ limit: "100" });
    if (status) params.set("status", status);
    const data = await api<{ items: DocumentItem[] }>(`/api/v1/documents?${params}`);
    setItems(data.items);
  }

  useEffect(() => {
    load().catch((err) => setError(err instanceof Error ? err.message : "Could not load documents"));
    const timer = window.setInterval(() => {
      load().catch(() => undefined);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [status]);

  const visible = useMemo(() => {
    const filtered = items.filter((item) => item.filename.toLowerCase().includes(query.toLowerCase()));
    return filtered.sort((a, b) => {
      if (sort === "name") return a.filename.localeCompare(b.filename);
      if (sort === "size") return b.file_size - a.file_size;
      return b.created_at.localeCompare(a.created_at);
    });
  }, [items, query, sort]);

  async function upload(file: File) {
    setError("");
    setNotice("");
    setBusy(true);
    try {
      const body = new FormData();
      body.append("file", file);
      await api("/api/v1/documents", { method: "POST", body });
      setNotice(`${file.name} accepted. Ingestion runs in the background.`);
      await load();
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        setNotice("That file is already in your library. Duplicate uploads return 409.");
      } else {
        setError(err instanceof Error ? err.message : "Upload failed");
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-semibold">Documents</h1>
        <p className="text-sm text-slate-600">Upload a PDF. Status comes from the ingestion worker, not a guessed percentage.</p>
      </div>
      {error ? <ErrorNote message={error} /> : null}
      {notice ? <div className="rounded-md border border-blue-200 bg-blue-50 px-3 py-2 text-sm text-blue-900">{notice}</div> : null}
      <label
        className="block rounded-lg border border-dashed border-slate-300 bg-white px-4 py-8 text-center"
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          const file = event.dataTransfer.files[0];
          if (file) void upload(file);
        }}
      >
        <div className="text-sm font-medium">Drop a PDF here or choose a file</div>
        <div className="mt-1 text-xs text-slate-500">PDF only. The API checks the extension, MIME type, and %PDF- magic bytes.</div>
        <input
          className="mt-3 text-sm"
          type="file"
          aria-label="PDF file"
          accept="application/pdf,.pdf"
          disabled={busy}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void upload(file);
          }}
        />
      </label>
      <div className="flex flex-wrap gap-2">
        <input className="rounded-md border border-line px-3 py-2 text-sm" aria-label="Search filename" placeholder="Search filename" value={query} onChange={(e) => setQuery(e.target.value)} />
        <select className="rounded-md border border-line px-3 py-2 text-sm" aria-label="Document status" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option>
          {STAGES.concat("FAILED").map((item) => (
            <option key={item}>{item}</option>
          ))}
        </select>
        <select className="rounded-md border border-line px-3 py-2 text-sm" aria-label="Sort documents" value={sort} onChange={(e) => setSort(e.target.value)}>
          <option value="newest">Newest</option>
          <option value="name">Name</option>
          <option value="size">Size</option>
        </select>
      </div>
      {visible.length === 0 ? (
        <Empty title="No documents yet" body="Upload a PDF to start ingestion." />
      ) : (
        <div className="overflow-hidden rounded-lg border border-line bg-white">
          {visible.map((item) => (
            <Link key={item.document_id} to={`/documents/${item.document_id}`} className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3 last:border-b-0 hover:bg-slate-50">
              <div>
                <div className="font-medium">{item.filename}</div>
                <div className="text-xs text-slate-500">{formatBytes(item.file_size)} · {item.page_count ?? "—"} pages · {item.chunk_count} chunks</div>
              </div>
              <StatusPill status={item.status} />
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}

export function DocumentDetailPage() {
  const { documentId = "" } = useParams();
  const id = documentId;
  const [doc, setDoc] = useState<DocumentItem | null>(null);
  const [jobs, setJobs] = useState<Array<Record<string, unknown>>>([]);
  const [chunks, setChunks] = useState<Array<Record<string, unknown>>>([]);
  const [error, setError] = useState("");
  const [active, setActive] = useState<Record<string, unknown> | null>(null);

  async function load() {
    const [document, jobBody, chunkBody] = await Promise.all([
      api<DocumentItem>(`/api/v1/documents/${id}`),
      api<{ items: Array<Record<string, unknown>> }>(`/api/v1/documents/${id}/jobs`),
      api<{ items: Array<Record<string, unknown>> }>(`/api/v1/documents/${id}/chunks?limit=100`),
    ]);
    setDoc(document);
    setJobs(jobBody.items);
    setChunks(chunkBody.items);
  }

  useEffect(() => {
    load().catch((err) => setError(err instanceof Error ? err.message : "Could not load document"));
  }, [id]);

  async function remove() {
    if (!confirm("Delete this document, its chunks, and its vectors?")) return;
    await api(`/api/v1/documents/${id}`, { method: "DELETE" });
    window.location.assign("/documents");
  }

  if (error) return <ErrorNote message={error} />;
  if (!doc) return <div className="text-sm text-slate-500">Loading document…</div>;
  const stageIndex = Math.max(0, STAGES.indexOf(doc.status));

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">{doc.filename}</h1>
          <p className="text-sm text-slate-600">{formatBytes(doc.file_size)} · uploaded {new Date(doc.created_at).toLocaleString()}</p>
        </div>
        <div className="flex gap-2">
          <StatusPill status={doc.status} />
          <Button kind="danger" onClick={() => void remove()}>Delete</Button>
        </div>
      </div>
      {doc.status === "FAILED" ? <ErrorNote message={doc.error_message || "Ingestion failed. Upload the file again after fixing the PDF."} /> : null}
      <ol className="grid gap-2 sm:grid-cols-6">
        {STAGES.map((stage, index) => (
          <li key={stage} className={`rounded-md border px-2 py-2 text-center text-xs ${index <= stageIndex && doc.status !== "FAILED" ? "border-blue-200 bg-blue-50 text-blue-900" : "border-line bg-white text-slate-500"}`}>
            {stage}
          </li>
        ))}
      </ol>
      <section className="rounded-lg border border-line bg-white p-4">
        <h2 className="font-semibold">Ingestion history</h2>
        {jobs.length === 0 ? <p className="mt-2 text-sm text-slate-500">No jobs recorded.</p> : (
          <ul className="mt-3 space-y-2 text-sm">
            {jobs.map((job) => (
              <li key={String(job.job_id)} className="rounded-md bg-slate-50 px-3 py-2">
                <div className="flex justify-between"><span className="font-mono text-xs">{String(job.job_id)}</span><StatusPill status={String(job.status)} /></div>
                <div className="mt-1 text-xs text-slate-500">Attempts {String(job.attempts)} / {String(job.max_attempts)}</div>
                {job.stage_timings && Object.keys(job.stage_timings as object).length > 0 ? (
                  <div className="mt-1 font-mono text-xs text-slate-600">{JSON.stringify(job.stage_timings)}</div>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </section>
      <section className="grid gap-4 lg:grid-cols-[280px_1fr]">
        <div className="rounded-lg border border-line bg-white">
          <div className="border-b border-line px-3 py-2 text-sm font-medium">Chunks</div>
          {chunks.map((chunk) => (
            <button key={String(chunk.chunk_id)} className="block w-full border-b border-line px-3 py-2 text-left text-sm hover:bg-slate-50" onClick={() => setActive(chunk)}>
              <div>#{String(chunk.chunk_index)} · page {String(chunk.page)}</div>
              <div className="truncate text-xs text-slate-500">{String(chunk.chunk_id)}</div>
            </button>
          ))}
        </div>
        <div className="rounded-lg border border-line bg-white p-4">
          {active ? (
            <>
              <div className="text-xs text-slate-500">Hash {String(active.content_hash)} · vector {String(active.vector_id ?? "pending")}</div>
              <p className="mt-3 whitespace-pre-wrap text-sm leading-6">{String(active.text)}</p>
            </>
          ) : (
            <p className="text-sm text-slate-500">Select a chunk to read the indexed text.</p>
          )}
        </div>
      </section>
    </div>
  );
}
