import { createContext, useContext, useMemo, useState, type ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { clearSession, getEmail, getToken, setSession } from "./api";

type AuthState = {
  token: string | null;
  email: string | null;
  login: (email: string, token: string) => void;
  logout: () => void;
};

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(getToken());
  const [email, setEmail] = useState<string | null>(getEmail());
  const value = useMemo<AuthState>(
    () => ({
      token,
      email,
      login: (nextEmail, nextToken) => {
        setSession(nextToken, nextEmail);
        setToken(nextToken);
        setEmail(nextEmail);
      },
      logout: () => {
        clearSession();
        setToken(null);
        setEmail(null);
      },
    }),
    [token, email],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const value = useContext(AuthContext);
  if (!value) throw new Error("AuthProvider missing");
  return value;
}

export function RequireAuth({ children }: { children: ReactNode }) {
  const { token } = useAuth();
  const location = useLocation();
  if (!token) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return children;
}
