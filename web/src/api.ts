export class ApiError extends Error {
  status: number;
  code: string;
  details: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

const TOKEN_KEY = "rag_token";
const EMAIL_KEY = "rag_email";

export function getToken(): string | null {
  return sessionStorage.getItem(TOKEN_KEY);
}

export function setSession(token: string, email: string): void {
  sessionStorage.setItem(TOKEN_KEY, token);
  sessionStorage.setItem(EMAIL_KEY, email);
}

export function clearSession(): void {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(EMAIL_KEY);
}

export function getEmail(): string | null {
  return sessionStorage.getItem(EMAIL_KEY);
}

export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(path, { ...options, headers });
  const text = await response.text();
  const data = text ? JSON.parse(text) : null;
  if (response.status === 401 && !path.includes("/auth/")) {
    clearSession();
    if (window.location.pathname !== "/login") window.location.assign("/login");
  }
  if (!response.ok) {
    const error = data?.error ?? { code: "request_failed", message: response.statusText };
    throw new ApiError(response.status, error.code ?? "request_failed", error.message ?? "Request failed", error.details);
  }
  return data as T;
}

export type SettingsView = {
  environment: string;
  llm_provider: string;
  llm_model: string;
  embedding_provider: string;
  embedding_model: string;
  embedding_dimensions: number;
  retrieval: {
    strategy: string;
    rerank_enabled: boolean;
    default_top_k: number;
    final_context_count: number;
    dense_weight: number;
    keyword_weight: number;
  };
  ingest: { chunk_size: number; chunk_overlap: number; chunking_strategy: string; max_file_size_bytes: number };
  cache: { enabled: boolean; ttl_seconds: number };
  rate_limit: { enabled: boolean; requests_per_minute: number; query_requests_per_minute: number; upload_requests_per_minute: number };
  langfuse_configured: boolean;
  storage_backend: string;
  mutable: boolean;
  note: string;
};

export type DocumentItem = {
  document_id: string;
  filename: string;
  file_size: number;
  page_count: number | null;
  chunk_count: number;
  status: string;
  error_message: string | null;
  created_at: string;
  updated_at: string;
};

export type QuerySource = {
  document_id: string;
  filename: string;
  page: number;
  chunk_id: string;
  score: number;
  snippet: string;
};

export type QueryResult = {
  answer: string;
  sources: QuerySource[];
  metadata: {
    latency_ms: number;
    retrieval_ms?: number;
    rerank_ms?: number;
    retrieval_count: number;
    reranked_count: number;
    model: string;
    input_tokens: number;
    output_tokens: number;
    estimated_cost_usd: number;
    cache_hit: boolean;
    trace_id?: string | null;
  };
};
