import { useState, type FormEvent, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, ApiError } from "../api";
import { useAuth } from "../auth";
import { Button, ErrorNote, Field, inputClass } from "../ui";

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      const result = await api<{ access_token: string }>("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      login(email, result.access_token);
      navigate("/");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Login failed");
    }
  }

  return (
    <AuthCard title="Sign in" subtitle="Use the account that owns your documents.">
      <form className="space-y-4" onSubmit={submit}>
        {error ? <ErrorNote message={error} /> : null}
        <Field label="Email">
          <input className={inputClass} type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        </Field>
        <Field label="Password">
          <input className={inputClass} type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        </Field>
        <Button type="submit" className="w-full">Sign in</Button>
      </form>
      <p className="mt-4 text-sm text-slate-600">
        No account? <Link className="text-blue-700 underline" to="/register">Create one</Link>
      </p>
    </AuthCard>
  );
}

export function RegisterPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      await api("/api/v1/auth/register", { method: "POST", body: JSON.stringify({ email, password }) });
      const result = await api<{ access_token: string }>("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      login(email, result.access_token);
      navigate("/");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Registration failed");
    }
  }

  return (
    <AuthCard title="Create account" subtitle="Passwords must be at least 10 characters.">
      <form className="space-y-4" onSubmit={submit}>
        {error ? <ErrorNote message={error} /> : null}
        <Field label="Email">
          <input className={inputClass} type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        </Field>
        <Field label="Password">
          <input className={inputClass} type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={10} />
        </Field>
        <Button type="submit" className="w-full">Create account</Button>
      </form>
      <p className="mt-4 text-sm text-slate-600">
        Already registered? <Link className="text-blue-700 underline" to="/login">Sign in</Link>
      </p>
    </AuthCard>
  );
}

function AuthCard({ title, subtitle, children }: { title: string; subtitle: string; children: ReactNode }) {
  return (
    <div className="flex min-h-screen items-center justify-center bg-[#f4f6f8] px-4">
      <div className="w-full max-w-md rounded-xl border border-line bg-white p-6 shadow-sm">
        <div className="text-xs uppercase tracking-[0.16em] text-slate-500">RAG Intelligence Studio</div>
        <h1 className="mt-2 text-2xl font-semibold">{title}</h1>
        <p className="mb-5 mt-1 text-sm text-slate-600">{subtitle}</p>
        {children}
      </div>
    </div>
  );
}
