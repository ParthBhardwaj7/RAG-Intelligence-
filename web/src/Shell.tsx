import { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { api, type SettingsView } from "./api";
import { useAuth } from "./auth";

const links = [
  ["/", "Overview"],
  ["/documents", "Documents"],
  ["/ask", "Ask AI"],
  ["/retrieval", "Retrieval Explorer"],
  ["/evaluation", "Evaluation Lab"],
  ["/activity", "Activity"],
  ["/usage", "Usage and Cost"],
  ["/health", "System Health"],
  ["/settings", "Settings"],
] as const;

export function Shell() {
  const { email, logout } = useAuth();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const [settings, setSettings] = useState<SettingsView | null>(null);

  useEffect(() => {
    api<SettingsView>("/api/v1/settings").then(setSettings).catch(() => setSettings(null));
  }, []);

  const mode = settings ? `${settings.llm_provider} / ${settings.embedding_provider}` : "loading";

  return (
    <div className="min-h-screen bg-[#f4f6f8] text-ink md:grid md:grid-cols-[240px_1fr]">
      <aside className={`${open ? "block" : "hidden"} border-b border-white/10 bg-ink text-slate-200 md:block`}>
        <div className="px-4 py-5">
          <div className="text-xs uppercase tracking-[0.16em] text-slate-400">RAG Intelligence</div>
          <div className="mt-1 text-lg font-semibold text-white">Studio</div>
        </div>
        <nav className="flex flex-col gap-1 px-2 pb-6">
          {links.map(([to, label]) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                `rounded-md px-3 py-2 text-sm ${isActive ? "bg-white/10 text-white" : "text-slate-300 hover:bg-white/5"}`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="min-w-0">
        <header className="flex items-center justify-between gap-3 border-b border-line bg-white px-4 py-3">
          <button className="rounded-md border border-line px-2 py-1 text-sm md:hidden" onClick={() => setOpen((v) => !v)}>
            Menu
          </button>
          <div className="text-sm text-slate-600">
            Provider mode <span className="font-medium text-ink">{mode}</span>
            {settings?.langfuse_configured ? " · Langfuse on" : " · Langfuse off"}
          </div>
          <div className="flex items-center gap-3 text-sm">
            <span className="hidden text-slate-600 sm:inline">{email}</span>
            <button
              className="rounded-md border border-line px-2 py-1"
              onClick={() => {
                logout();
                navigate("/login");
              }}
            >
              Log out
            </button>
          </div>
        </header>
        <main className="mx-auto max-w-6xl px-4 py-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
