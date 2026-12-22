import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import {
  api,
  errMsg,
  type EdgeAdminStatus,
  type EdgeConfigView,
  type EdgeDownloadEntry,
  type EdgeLogView,
} from "../lib/api";
import { Btn, Card, Chip, SectionTitle, Spinner } from "./ui";

function fmtGb(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

function fmtMbNum(mb: unknown): string {
  if (typeof mb !== "number" || !Number.isFinite(mb)) return "—";
  return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`;
}

/** runtime lifecycle — the pause flag is the operator hold; the supervise
 *  loop keeps watching but never respawns while stopped */
function RuntimeCard({ name, runtime }: { name: string; runtime: EdgeAdminStatus["runtime"] }) {
  const { t } = useTranslation("settings");
  const qc = useQueryClient();
  const ctl = useMutation({
    mutationFn: (action: "start" | "stop" | "restart") => api.edgeAdminRuntime(name, action),
    onSettled: () => qc.invalidateQueries({ queryKey: ["edgeAdmin", name] }),
  });
  if (!runtime.enabled) {
    return <div className="text-xs text-muted">{t("clients.runtime_not_configured")}</div>;
  }
  const tone = runtime.up ? "green" : runtime.paused ? "amber" : "red";
  const label = runtime.up
    ? t("clients.rt_up", { pid: runtime.pid })
    : runtime.paused
      ? t("clients.rt_stopped")
      : t("clients.rt_starting");
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <Chip tone={tone}>{label}</Chip>
        <Btn variant="ghost" busy={ctl.isPending} onClick={() => ctl.mutate(runtime.paused || !runtime.up ? "start" : "stop")}>
          {runtime.paused || !runtime.up ? t("clients.start") : t("clients.stop")}
        </Btn>
        <Btn variant="ghost" busy={ctl.isPending} onClick={() => ctl.mutate("restart")}>
          {t("clients.restart")}
        </Btn>
      </div>
      {ctl.isError ? <div className="mt-1 text-xs text-red-400">{errMsg(ctl.error)}</div> : null}
    </div>
  );
}

/** llm catalog + weight downloads — llm repos download onto the edge via
 *  hf-cli children, gen models via the runtime's own DownloadManager */
function ModelsCard({ name }: { name: string }) {
  const { t } = useTranslation("settings");
  const qc = useQueryClient();
  const [repo, setRepo] = useState("");
  const [dlName, setDlName] = useState("");

  const catalog = useQuery({
    queryKey: ["edgeAdmin", name, "models"],
    queryFn: () => api.edgeAdminModels(name),
    refetchInterval: 10000,
  });
  const downloads = useQuery({
    queryKey: ["edgeAdmin", name, "downloads"],
    queryFn: () => api.edgeAdminDownloads(name),
    refetchInterval: 3000,
  });
  const dl = useMutation({
    mutationFn: () => api.edgeAdminDownload(name, repo.trim(), dlName.trim() || undefined),
    onSuccess: () => {
      setRepo("");
      setDlName("");
      qc.invalidateQueries({ queryKey: ["edgeAdmin", name, "downloads"] });
    },
  });
  const genDl = useMutation({
    mutationFn: (modelId: string) => api.edgeAdminGenDownload(name, modelId),
    onSettled: () => qc.invalidateQueries({ queryKey: ["edgeAdmin", name, "models"] }),
  });
  const cancel = useMutation({
    mutationFn: (id: string) => api.edgeAdminCancelDownload(name, id),
    onSettled: () => qc.invalidateQueries({ queryKey: ["edgeAdmin", name, "downloads"] }),
  });

  const rows = catalog.data?.models ?? [];
  const running = (downloads.data?.downloads ?? []).filter(
    (d: EdgeDownloadEntry) => d.status === "running",
  );
  const finished = (downloads.data?.downloads ?? []).filter(
    (d: EdgeDownloadEntry) => d.status !== "running",
  );

  return (
    <div className="space-y-3">
      {/* llm weight download — org/repo + optional dir name */}
      <div className="flex flex-wrap items-end gap-2">
        <input
          className="min-w-0 flex-1 rounded border border-edge bg-panel2 px-2 py-1 text-sm"
          placeholder={t("clients.repo_ph")}
          value={repo}
          onChange={(e) => setRepo(e.target.value)}
        />
        <input
          className="w-40 rounded border border-edge bg-panel2 px-2 py-1 text-sm"
          placeholder={t("clients.dlname_ph")}
          value={dlName}
          onChange={(e) => setDlName(e.target.value)}
        />
        <Btn busy={dl.isPending} disabled={!repo.includes("/")} onClick={() => dl.mutate()}>
          {t("clients.download")}
        </Btn>
      </div>
      {dl.isError ? <div className="text-xs text-red-400">{errMsg(dl.error)}</div> : null}

      {running.map((d) => (
        <div key={d.id} className="rounded border border-edge bg-panel2/60 px-3 py-2 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate font-mono">{d.repo}</span>
            <Btn variant="ghost" busy={cancel.isPending} onClick={() => cancel.mutate(d.id)}>
              {t("clients.cancel")}
            </Btn>
          </div>
          <div className="mt-1 text-muted">
            {fmtGb(d.bytes_done)}
            {d.bytes_total != null ? ` / ${fmtGb(d.bytes_total)}` : ""}
          </div>
          {d.bytes_total != null && d.bytes_total > 0 ? (
            <div className="mt-1 h-1 rounded bg-panel">
              <div
                className="h-1 rounded bg-edge2"
                style={{ width: `${Math.min(100, (d.bytes_done / d.bytes_total) * 100).toFixed(0)}%` }}
              />
            </div>
          ) : null}
        </div>
      ))}
      {finished.slice(0, 3).map((d) => (
        <div key={d.id} className="px-1 text-[11px] text-muted">
          {d.repo} — {t(`clients.dl_${d.status}`)}
          {d.error ? ` (${d.error})` : ""}
        </div>
      ))}

      {/* merged catalog */}
      {catalog.isLoading ? (
        <Spinner />
      ) : catalog.isError ? (
        <div className="text-xs text-red-400">{errMsg(catalog.error)}</div>
      ) : rows.length === 0 ? (
        <div className="text-xs text-muted">{t("clients.models_empty")}</div>
      ) : (
        <div className="divide-y divide-edge/60">
          {rows.map((m) => (
            <div key={`${m.kind ?? "llm"}:${m.id}`} className="flex items-center gap-2 py-1.5 text-sm">
              <span className="min-w-0 flex-1 truncate font-mono text-xs">{m.id}</span>
              <span className="text-[10px] text-muted">{m.kind ?? "llm"}{m.backend ? `·${m.backend}` : ""}</span>
              {m.loaded ? <Chip tone="green">{t("clients.loaded")}</Chip> : null}
              {m.supports_vision ? <Chip tone="blue">vision</Chip> : null}
              {m.downloaded === false ? (
                <Btn variant="ghost" busy={genDl.isPending} onClick={() => genDl.mutate(m.id)}>
                  {t("clients.download")}
                </Btn>
              ) : null}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** rtcfg overlay editor — per-key value/applies/source, PATCH on save;
 *  "applies: next_model_load" means the change waits for the next load */
function ConfigCard({ name }: { name: string }) {
  const { t } = useTranslation("settings");
  const qc = useQueryClient();
  const cfg = useQuery({
    queryKey: ["edgeAdmin", name, "config"],
    queryFn: () => api.edgeAdminConfig(name),
  });
  const [draft, setDraft] = useState<Record<string, string>>({});
  const save = useMutation({
    mutationFn: (patchBody: Record<string, unknown>) => api.edgeAdminPutConfig(name, patchBody),
    onSuccess: () => {
      setDraft({});
      qc.invalidateQueries({ queryKey: ["edgeAdmin", name, "config"] });
    },
  });
  if (cfg.isLoading) return <Spinner />;
  if (cfg.isError) return <div className="text-xs text-red-400">{errMsg(cfg.error)}</div>;
  const view = cfg.data as EdgeConfigView;
  const keys = Object.keys(view.config);
  const dirty = Object.keys(draft).length > 0;
  const submit = () => {
    const patchBody: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(draft)) {
      if (v.trim() === "") patchBody[k] = null; // null = back to env/default
      else if (v.trim() === "true" || v.trim() === "false") patchBody[k] = v.trim() === "true";
      else if (!Number.isNaN(Number(v))) patchBody[k] = Number(v);
      else patchBody[k] = v;
    }
    save.mutate(patchBody);
  };
  return (
    <div>
      <div className="space-y-1.5">
        {keys.map((k) => {
          const meta = view.config[k];
          return (
            <div key={k} className="flex items-center gap-2 text-xs">
              <code className="w-44 shrink-0 text-muted">{k}</code>
              <input
                className="w-28 rounded border border-edge bg-panel2 px-1.5 py-0.5 font-mono"
                value={draft[k] ?? String(meta.value)}
                onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
              />
              <span className="text-[10px] text-faint">
                {meta.source} · {meta.applies}
              </span>
            </div>
          );
        })}
      </div>
      <div className="mt-2 flex items-center gap-2">
        <Btn busy={save.isPending} disabled={!dirty} onClick={submit}>
          {t("clients.config_save")}
        </Btn>
        {save.isSuccess && !dirty ? <span className="text-xs text-green-400">{t("clients.config_saved")}</span> : null}
      </div>
      {save.isError ? <div className="mt-1 text-xs text-red-400">{errMsg(save.error)}</div> : null}
    </div>
  );
}

/** log tail — runtime.log is the spawn-redirected child output, the edge
 *  src tries journalctl and degrades honestly where systemd is absent */
function LogsCard({ name }: { name: string }) {
  const { t } = useTranslation("settings");
  const [src, setSrc] = useState<"runtime" | "edge">("runtime");
  const logs = useQuery<EdgeLogView>({
    queryKey: ["edgeAdmin", name, "logs", src],
    queryFn: () => api.edgeAdminLogs(name, src, 200),
    refetchInterval: 5000,
  });
  return (
    <div>
      <div className="mb-2 flex gap-1">
        {(["runtime", "edge"] as const).map((s) => (
          <button
            key={s}
            onClick={() => setSrc(s)}
            className={`rounded px-2 py-0.5 text-xs ${src === s ? "bg-edge2 text-fg" : "text-muted hover:bg-panel2"}`}
          >
            {t(`clients.logs_${s}`)}
          </button>
        ))}
      </div>
      {logs.isLoading ? (
        <Spinner />
      ) : (
        <pre className="max-h-64 overflow-auto rounded border border-edge bg-panel p-2 font-mono text-[10px] leading-relaxed text-muted">
          {(logs.data?.lines ?? []).join("\n") || logs.data?.error || t("clients.logs_empty")}
        </pre>
      )}
    </div>
  );
}

/** one connected edge = one managed client. All management traffic runs
 *  through the admin tunnel proxy — the page never holds a credential. */
export default function ClientCard({ name }: { name: string }) {
  const { t } = useTranslation("settings");
  const status = useQuery({
    queryKey: ["edgeAdmin", name, "status"],
    queryFn: () => api.edgeAdminStatus(name),
    refetchInterval: 5000,
  });
  const residents = useQuery({
    queryKey: ["edgeAdmin", name, "residents"],
    queryFn: () => api.edgeAdminResidents(name),
    refetchInterval: 8000,
  });
  const [tab, setTab] = useState<"models" | "config" | "logs" | "residents">("models");

  if (status.isLoading) {
    return (
      <Card>
        <Spinner />
      </Card>
    );
  }
  if (status.isError) {
    return (
      <Card>
        <div className="text-xs text-red-400">
          {name}: {errMsg(status.error)}
        </div>
      </Card>
    );
  }
  const s = status.data as EdgeAdminStatus;
  const gpu = (s.gpu ?? {}) as Record<string, unknown>;
  const llmRows = residents.data?.llm ?? [];

  return (
    <Card>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <b className="text-base">{name}</b>
        <Chip tone={s.mode === "full" ? "green" : "blue"}>{t(`clients.mode_${s.mode}`)}</Chip>
        <span className="text-xs text-muted">{s.device}</span>
        <span className="text-[10px] text-faint">v{s.version}</span>
      </div>

      <div className="mb-3 grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-4">
        <div>
          <span className="text-muted">VRAM: </span>
          {fmtMbNum(gpu?.vram_free_mb)} / {fmtMbNum(gpu?.vram_total_mb)}
        </div>
        <div>
          <span className="text-muted">RAM: </span>
          {fmtMbNum((s.machine as Record<string, unknown>)?.mem_free_mb)} /{" "}
          {fmtMbNum((s.machine as Record<string, unknown>)?.mem_total_mb)}
        </div>
        <div>
          <span className="text-muted">LLM: </span>
          {s.llm.loaded_model ?? t("clients.no_model")}
        </div>
        <div>
          <span className="text-muted">{t("clients.in_flight")}: </span>
          {s.admission.in_flight}
        </div>
      </div>

      <div className="mb-3">
        <SectionTitle>{t("clients.runtime_title")}</SectionTitle>
        <RuntimeCard name={name} runtime={s.runtime} />
      </div>

      <div className="mb-2 flex gap-1 border-b border-edge pb-2">
        {(["models", "residents", "config", "logs"] as const).map((tb) => (
          <button
            key={tb}
            onClick={() => setTab(tb)}
            className={`rounded px-2.5 py-1 text-xs ${tab === tb ? "bg-edge2 font-medium text-fg" : "text-muted hover:bg-panel2"}`}
          >
            {t(`clients.tab_${tb}`)}
          </button>
        ))}
      </div>

      {tab === "models" ? <ModelsCard name={name} /> : null}
      {tab === "config" ? <ConfigCard name={name} /> : null}
      {tab === "logs" ? <LogsCard name={name} /> : null}
      {tab === "residents" ? (
        <div className="space-y-1">
          {llmRows.length === 0 ? (
            <div className="text-xs text-muted">{t("clients.residents_empty")}</div>
          ) : (
            llmRows.map((r) => (
              <div key={r.id} className="flex items-center gap-2 text-xs">
                <span className="font-mono">{r.id}</span>
                <span className="text-muted">{r.backend}</span>
                {r.loaded ? <Chip tone="green">{t("clients.loaded")}</Chip> : null}
              </div>
            ))
          )}
          <pre className="mt-2 max-h-48 overflow-auto rounded border border-edge bg-panel p-2 font-mono text-[10px] text-muted">
            {JSON.stringify(residents.data?.runtime_queue ?? {}, null, 1)}
          </pre>
        </div>
      ) : null}
    </Card>
  );
}
