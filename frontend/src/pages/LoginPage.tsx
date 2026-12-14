import { useState } from "react";
import { useTranslation } from "react-i18next";
import Logo from "../components/Logo";
import { Btn, Card, Spinner } from "../components/ui";
import { api, errMsg } from "../lib/api";

/** Full-screen login — rendered by the auth gate in App.tsx whenever the
 *  backend enforces login and no valid session cookie exists. First-boot
 *  (empty user table) never reaches this: the gate passes straight through. */
export default function LoginPage({ onLogin }: { onLogin: () => void }) {
  const { t } = useTranslation();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await api.login(username.trim(), password);
      onLogin();
    } catch (err) {
      setError(errMsg(err));
    } finally {
      setBusy(false);
    }
  };

  const inputCls =
    "w-full rounded-lg border border-edge bg-panel px-3 py-2 text-sm text-fg outline-none focus:border-brand-500";

  return (
    <div className="flex min-h-screen items-center justify-center bg-bg px-4">
      <Card className="w-full max-w-sm p-6">
        <div className="mb-6 flex items-center gap-3">
          <Logo className="h-8 w-8" />
          <div>
            <div className="text-lg font-semibold text-fg">KIARA</div>
            <div className="text-xs text-muted">{t("login.subtitle")}</div>
          </div>
        </div>
        <form onSubmit={submit} className="flex flex-col gap-3">
          <label className="flex flex-col gap-1 text-sm text-muted">
            {t("login.username")}
            <input
              className={inputCls}
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoFocus
              autoComplete="username"
              required
            />
          </label>
          <label className="flex flex-col gap-1 text-sm text-muted">
            {t("login.password")}
            <input
              className={inputCls}
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
              required
            />
          </label>
          {error && <div className="text-sm text-red-400">{error}</div>}
          <Btn type="submit" disabled={busy} className="mt-1 justify-center">
            {busy ? <Spinner className="h-4 w-4" /> : t("login.submit")}
          </Btn>
        </form>
      </Card>
    </div>
  );
}
