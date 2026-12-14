import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { api, errMsg } from "../lib/api";
import { Card, SectionTitle, Spinner } from "./ui";

type Edge = {
  name: string;
  connected_at: number;
  caps: Record<string, boolean>;
  machine: Record<string, unknown>;
};

function fmtMb(mb: unknown): string {
  if (typeof mb !== "number" || !Number.isFinite(mb)) return "—";
  return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`;
}

/** Settings → edges: the reverse-connect topology (ws-d3). GPU
 *  workstations running kiara-edge dial OUT to this backend — no open
 *  port on their side — and announce themselves here. Read-only v0:
 *  the truth is the live socket, there is nothing to edit server-side. */
export default function EdgesTab() {
  const { t } = useTranslation("settings");
  const edges = useQuery({
    queryKey: ["edges"],
    queryFn: api.listEdges,
    refetchInterval: 5000,
  });

  return (
    <div className="space-y-4">
      <SectionTitle>{t("edges.title")}</SectionTitle>
      <p className="text-sm text-muted">{t("edges.hint")}</p>
      {edges.isLoading && <Spinner />}
      {edges.error && <p className="text-sm text-red-400">{errMsg(edges.error)}</p>}
      {edges.data && edges.data.length === 0 && (
        <Card>
          <p className="text-sm text-muted">{t("edges.empty")}</p>
        </Card>
      )}
      {(edges.data ?? []).map((e: Edge) => (
        <Card key={e.name}>
          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
            <b className="text-base">{e.name}</b>
            <span className="text-xs text-muted">
              {t("edges.connected")}: {new Date(e.connected_at * 1000).toLocaleTimeString()}
            </span>
            <span className="text-xs text-muted">
              {t("edges.device")}: {String(e.machine?.device ?? "—")}
            </span>
          </div>
          <div className="mt-2 grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-4">
            <div>
              <span className="text-muted">VRAM: </span>
              {fmtMb(e.machine?.vram_free_mb)} / {fmtMb(e.machine?.vram_total_mb)}
            </div>
            <div>
              <span className="text-muted">RAM: </span>
              {fmtMb(e.machine?.mem_free_mb)} / {fmtMb(e.machine?.mem_total_mb)}
            </div>
            <div>
              <span className="text-muted">LLM: </span>
              {e.caps?.llm ? "✓" : "—"}
            </div>
            <div>
              <span className="text-muted">Embeddings: </span>
              {e.caps?.embeddings ? "✓" : "—"}
            </div>
          </div>
          <div className="mt-2 text-xs text-muted">
            {t("edges.baseurl")}: <code>/api/edge/{e.name}/v1</code>
          </div>
        </Card>
      ))}
    </div>
  );
}
