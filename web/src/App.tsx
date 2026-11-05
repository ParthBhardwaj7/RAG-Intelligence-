import { Navigate, Route, Routes } from "react-router-dom";
import { RequireAuth } from "./auth";
import { AskPage } from "./pages/AskPage";
import { LoginPage, RegisterPage } from "./pages/AuthPages";
import { DocumentDetailPage, DocumentsPage } from "./pages/DocumentsPage";
import { ActivityPage, EvaluationPage, HealthPage, RetrievalPage, SettingsPage, UsagePage } from "./pages/MorePages";
import { OverviewPage } from "./pages/OverviewPage";
import { Shell } from "./Shell";

export function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route element={<RequireAuth><Shell /></RequireAuth>}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/documents" element={<DocumentsPage />} />
        <Route path="/documents/:documentId" element={<DocumentDetailPage />} />
        <Route path="/ask" element={<AskPage />} />
        <Route path="/retrieval" element={<RetrievalPage />} />
        <Route path="/evaluation" element={<EvaluationPage />} />
        <Route path="/activity" element={<ActivityPage />} />
        <Route path="/usage" element={<UsagePage />} />
        <Route path="/health" element={<HealthPage />} />
        <Route path="/settings" element={<SettingsPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
