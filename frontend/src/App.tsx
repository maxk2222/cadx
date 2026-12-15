import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Suspense, lazy, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Activity,
  BarChart3,
  FolderOpen,
  Library,
  BookOpenCheck,
  LogOut,
  MessagesSquare,
  Wrench,
  Settings,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import {
  BrowserRouter,
  Link,
  Navigate,
  Route,
  Routes,
  useLocation,
} from "react-router-dom";
import HealthDots from "./components/HealthDots";
import LanguageSwitcher from "./components/LanguageSwitcher";
import Logo from "./components/Logo";
import { Spinner, ToastProvider } from "./components/ui";
import { api, ApiError } from "./lib/api";
import { useJobsLive } from "./lib/useJobsLive";
import { useUiMode, applyServerMode} from "./lib/uiMode";
import GuidesPage from "./pages/GuidesPage";
import JobsPage from "./pages/JobsPage";
import LoginPage from "./pages/LoginPage";
import LibraryPage from "./pages/LibraryPage";
import ProjectPage from "./pages/ProjectPage";
import ProjectsPage from "./pages/ProjectsPage";
import SettingsPage from "./pages/SettingsPage";
import StartPage from "./pages/StartPage";

// lazy: keeps the heaviest routes (three.js editors, chat, recharts) out of
// the initial bundle
const ChatPage = lazy(() => import("./pages/ChatPage"));
const EditPage = lazy(() => import("./pages/EditPage"));
const VersionPage = lazy(() => import("./pages/VersionPage"));
const StatsPage = lazy(() => import("./pages/StatsPage"));

const RouteFallback = () => (
  <div className="flex h-screen items-center justify-center" role="status">
    <Spinner className="h-6 w-6 text-faint" />
  </div>
);

function NavItem({
  to,
  icon: Icon,
  label,
  active,
  badge,
  badgeWarn,
  badgeTitle,
}: {
  to: string;
  icon: LucideIcon;
  label: string;
  active: boolean;
  badge?: number;
  /** some badge jobs wait for user input — recolour to draw attention */
  badgeWarn?: boolean;
  /** tooltip override (e.g. "N commits behind origin") */
  badgeTitle?: string;
}) {
  const { t } = useTranslation();
  return (
    <Link
      to={to}
      title={label}
      aria-current={active ? "page" : undefined}
      className={`relative mx-2 flex items-center justify-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-all duration-150 md:justify-start ${
        active
          ? "glow-accent bg-brand-950/70 text-brand-300"
          : "text-muted hover:bg-panel hover:text-fg"
      }`}
    >
      {active && (
        <span className="absolute left-0 top-1/2 h-5 w-0.5 -translate-y-1/2 rounded-full bg-brand-500" />
      )}
      <Icon className="h-[18px] w-[18px] shrink-0" />
      <span className="hidden md:inline">{label}</span>
      {badge ? (
        <span
          title={
            badgeTitle ??
            (badgeWarn ? t("nav:badge.waiting_input") : t("nav:badge.active_jobs"))
          }
          className={`absolute right-1.5 top-1/2 flex h-4 min-w-4 -translate-y-1/2 items-center justify-center rounded-full px-1 text-[10px] font-semibold md:static md:translate-y-0 ${
            badgeWarn ? "bg-amber-500 text-bg" : "bg-brand-600 text-white"
          }`}
        >
          {badge}
        </span>
      ) : null}
    </Link>
  );
}

/** Logout + current user — renders nothing in open mode (no users) or
 *  while the probe hasn't resolved, since logout is meaningless there. */
function LogoutButton() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const me = useQuery({ queryKey: ["auth", "me"], queryFn: api.me, retry: false });
  if (!me.data) return null;
  return (
    <button
      onClick={async () => {
        await api.logout().catch(() => undefined);
        qc.removeQueries({ queryKey: ["auth", "me"] });
        window.dispatchEvent(new Event("kiara:unauthorized"));
      }}
      title={t("login.logout")}
      className="mx-2 flex items-center justify-center gap-2 rounded-lg px-3 py-1.5 text-xs text-faint transition-colors hover:bg-panel hover:text-fg md:justify-start"
    >
      <LogOut className="h-3.5 w-3.5 shrink-0" />
      <span className="hidden truncate md:inline">
        {me.data.username} — {t("login.logout")}
      </span>
    </button>
  );
}

/** basic/advanced switch — always visible since it is the single control
 *  a lay user may ever need. Deliberately subtle: one small button that
 *  flips the whole shell. */
function UiModeToggle() {
  const { t } = useTranslation();
  const { mode, setMode } = useUiMode();
  const next = mode === "basic" ? "advanced" : "basic";
  return (
    <button
      onClick={() => setMode(next)}
      title={t("nav:uimode.hint", { mode: t(`nav:uimode.${next}`) })}
      className="mx-2 flex items-center justify-center gap-2 rounded-lg px-3 py-1.5 text-xs text-faint transition-colors hover:bg-panel hover:text-fg md:justify-start"
    >
      <Wrench className="h-3.5 w-3.5 shrink-0" />
      <span className="hidden truncate md:inline">
        {t("nav:uimode.label")}: {t(`nav:uimode.${mode}`)}
      </span>
    </button>
  );
}

/** route guard — advanced-only pages redirect home in basic mode; the
 *  pages still exist untouched, basic just never deep-links into expert
 *  surfaces. */
function RequireAdvanced({ children }: { children: React.ReactNode }) {
  const { isBasic } = useUiMode();
  if (isBasic) return <Navigate to="/" replace />;
  return <>{children}</>;
}

function SideNav({ jobsLive }: { jobsLive: boolean }) {
  const { t } = useTranslation();
  const loc = useLocation();
  // settings/users surfaces are admin-only backend-side — hide the entry
  // for plain users rather than letting them hit a 403 wall
  const me = useQuery({ queryKey: ["auth", "me"], queryFn: api.me, retry: false });
  const { isBasic } = useUiMode();
  // the lifecycle stream pushes the active list — the HTTP query is only the
  // pre-snapshot fill; it polls solely while the stream is down (degraded)
  const activeJobs = useQuery({
    queryKey: ["jobs", "active"],
    queryFn: () => api.listJobsAll({ active: true, limit: 50 }),
    refetchInterval: () => (jobsLive ? false : 15000),
  });
  const waiting = activeJobs.data?.some((j) => j.status === "waiting_for_input") ?? false;
  // cheap: serves the daemon's cached check and only self-refreshes when >6h stale
  const updateCheck = useQuery({
    queryKey: ["update", "check"],
    queryFn: api.updateCheck,
    refetchInterval: 10 * 60_000,
    staleTime: 5 * 60_000,
    retry: false,
  });
  const updatesBehind =
    updateCheck.data?.update_available && updateCheck.data.behind
      ? updateCheck.data.behind
      : undefined;
  return (
    <aside className="sticky top-0 z-40 flex h-screen w-14 shrink-0 flex-col border-r border-edge/80 bg-bg md:w-44">
      <Link
        to="/"
        title={t("nav:home_title")}
        className="mx-2 mb-2 mt-3 flex items-center justify-center rounded-lg py-3 transition-colors hover:bg-panel"
      >
        <span className="hidden md:inline">
          <Logo size={56} wordmark />
        </span>
        <span className="md:hidden">
          <Logo size={40} />
        </span>
      </Link>
      <nav className="flex flex-col gap-1">
        <NavItem
          to="/"
          icon={Sparkles}
          label={t("nav:new_part")}
          active={loc.pathname === "/"}
        />
        <NavItem
          to="/projects"
          icon={FolderOpen}
          label={t("nav:projects")}
          active={loc.pathname === "/projects"}
        />
        <NavItem
          to="/guides"
          icon={BookOpenCheck}
          label={t("nav:guides")}
          active={loc.pathname === "/guides"}
        />
        {!isBasic && (
          <>
            <NavItem
              to="/chat"
              icon={MessagesSquare}
              label={t("nav:chat")}
              active={loc.pathname.startsWith("/chat")}
            />
            <NavItem
              to="/jobs"
              icon={Activity}
              label={t("nav:jobs")}
              active={loc.pathname === "/jobs"}
              badge={activeJobs.data?.length}
              badgeWarn={waiting}
            />
            <NavItem
              to="/stats"
              icon={BarChart3}
              label={t("nav:stats")}
              active={loc.pathname === "/stats"}
            />
            <NavItem
              to="/library"
              icon={Library}
              label={t("nav:library")}
              active={loc.pathname === "/library"}
            />
          </>
        )}
        {(!me.data || me.data.role === "admin") && (
        <NavItem
          to="/settings"
          icon={Settings}
          label={t("nav:settings")}
          active={loc.pathname === "/settings"}
          badge={updatesBehind}
          badgeTitle={
            updatesBehind
              ? t("nav:badge.updates", { count: updatesBehind })
              : undefined
          }
        />
        )}
      </nav>
      <div className="mt-auto flex flex-col items-center gap-1 border-t border-edge/80 py-2 md:items-stretch md:px-2">
        <UiModeToggle />
        <LanguageSwitcher />
        <LogoutButton />
        <div className="flex justify-center md:justify-start md:px-1">
          <HealthDots />
        </div>
      </div>
    </aside>
  );
}

function JobsLiveBridge() {
  const connected = useJobsLive();
  return <SideNav jobsLive={connected} />;
}

/** Auth gate — decides once per mount whether the app shell renders at
 *  all. Three states: loading probe, login screen (enforced + no valid
 *  session), or the shell. First-boot systems with an empty user table
 *  pass straight through (open mode). A 401 surfacing anywhere in the
 *  app (expired/revoked session) flips back to the login screen. */
function AuthGate({ children }: { children: React.ReactNode }) {
  const qc = useQueryClient();
  const [loggedOut, setLoggedOut] = useState(false);
  const state = useQuery({
    queryKey: ["auth", "state"],
    queryFn: api.authState,
    staleTime: 5 * 60_000,
    // the boot probe is the first request the app ever makes — on lossy
    // links it must retry, or a single dropped handshake means a spinner
    // until manual reload
    retry: 5,
    retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 8000),
  });
  const me = useQuery({
    queryKey: ["auth", "me"],
    queryFn: api.me,
    enabled: state.data?.login_required === true && !loggedOut,
    // only a real 401 is final — transport errors (timeouts, resets on
    // lossy links) get retries instead of an instant false logout
    retry: (failureCount, error) => {
      if (error instanceof ApiError) return false;
      return failureCount < 4;
    },
    retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 8000),
    staleTime: 5 * 60_000,
  });

  useEffect(() => {
    const on401 = () => {
      qc.removeQueries({ queryKey: ["auth", "me"] });
      setLoggedOut(true);
    };
    window.addEventListener("kiara:unauthorized", on401);
    return () => window.removeEventListener("kiara:unauthorized", on401);
  }, [qc]);

  // per-user ui_mode (ws-a.1): the server preference applies when the
  // session identity arrives — a lay user on a new device lands in their
  // mode without touching anything. empty means no preference recorded:
  // whatever the browser already had wins
  useEffect(() => {
    if (me.data?.ui_mode) {
      applyServerMode(me.data.ui_mode);
    }
  }, [me.data?.ui_mode]);

  if (!state.data) return <RouteFallback />;
  const enforced = state.data.login_required;
  // network errors must NEVER pass as auth failures — a stalled request
  // on a slow path would otherwise throw a perfectly valid session out.
  // only an authenticated answer from the server (401) counts; anything
  // else keeps the fallback visible while the query retries in background.
  const meAuthFailed =
    me.isError && me.error instanceof ApiError && me.error.status === 401;
  if (enforced && (loggedOut || meAuthFailed)) {
    return (
      <LoginPage
        onLogin={() => {
          setLoggedOut(false);
          void qc.invalidateQueries({ queryKey: ["auth"] });
        }}
      />
    );
  }
  if (enforced && !me.data) return <RouteFallback />;
  return <>{children}</>;
}

export default function App() {
  return (
    <BrowserRouter>
      <ToastProvider>
        <AuthGate>
          <div className="flex min-h-screen">
            <JobsLiveBridge />
            <main className="min-w-0 flex-1">
              <RoutedViews />
            </main>
          </div>
        </AuthGate>
      </ToastProvider>
    </BrowserRouter>
  );
}

/** keyed on pathname → every page mount fades in softly */
function RoutedViews() {
  const loc = useLocation();
  return (
    <div key={loc.pathname} className="anim-fade-in min-w-0">
      <Suspense fallback={<RouteFallback />}>
        <Routes location={loc}>
          <Route path="/" element={<StartPage />} />
          <Route path="/projects" element={<ProjectsPage />} />
          <Route path="/projects/:id" element={<ProjectPage />} />
          <Route path="/guides" element={<GuidesPage />} />
          <Route
            path="/chat"
            element={
              <RequireAdvanced>
                <ChatPage />
              </RequireAdvanced>
            }
          />
          <Route
            path="/chat/:chatId"
            element={
              <RequireAdvanced>
                <ChatPage />
              </RequireAdvanced>
            }
          />
          <Route path="/versions/:id" element={<VersionPage />} />
          <Route path="/versions/:id/edit" element={<EditPage />} />
          <Route
            path="/jobs"
            element={
              <RequireAdvanced>
                <JobsPage />
              </RequireAdvanced>
            }
          />
          <Route
            path="/stats"
            element={
              <RequireAdvanced>
                <StatsPage />
              </RequireAdvanced>
            }
          />
          <Route
            path="/library"
            element={
              <RequireAdvanced>
                <LibraryPage />
              </RequireAdvanced>
            }
          />
          <Route path="/settings" element={<SettingsPage />} />
        </Routes>
      </Suspense>
    </div>
  );
}
