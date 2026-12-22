import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { api } from "../../lib/api";
import type { Settings } from "../../lib/types";

export interface FieldSpec {
  key: keyof Settings;
  label: string;
  hint?: string;
  kind?: "text" | "number" | "bool";
  options?: [string, string][];
  /** span the full row of the two-column field grid (URLs, JSON, long hints) */
  wide?: boolean;
}

/** responsive field layout — one column on narrow screens, two from sm up */
export const FIELD_GRID = "grid grid-cols-1 gap-x-4 sm:grid-cols-2";

/** compact token-count rendering for context-window chips: 131k, 262k, 1M */
export const fmtCtx = (n: number | null | undefined): string => {
  if (!n || n <= 0) return "";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n % 1_000_000 ? 1 : 0)}M`;
  if (n >= 1000) return `${Math.round(n / 1000)}k`;
  return String(n);
};

/** Client-Edge picker — which connected edge the "client" provider
 *  targets. mesh_base_url carries the routing: `{api}/api/edge` is the
 *  default (first-connected) edge, `{api}/api/edge/{name}` addresses one
 *  by its tunnel name. The base prefix is kept from the current value —
 *  the UI cannot know the docker-internal api host, and auto-integration
 *  already writes it correctly on first pair. A mesh_base_url that does
 *  not end in /api/edge* is an operator-managed foreign mesh server —
 *  the picker then refuses to rewrite and says so. */
export function EdgePicker({
  meshBaseUrl,
  set,
}: {
  meshBaseUrl: string;
  set: (key: string, v: string) => void;
}) {
  const { t } = useTranslation("settings");
  const edges = useQuery({ queryKey: ["edges"], queryFn: api.listEdges, refetchInterval: 10_000 });
  const m = /^(.*)\/api\/edge(?:\/([^/]+))?$/.exec(meshBaseUrl.trim());
  if (!m) {
    return (
      <div className="mb-3 text-xs text-muted">{t("clients.foreign_mesh_hint")}</div>
    );
  }
  const base = m[1];
  const current = m[2] ?? "";
  const names = (edges.data ?? []).map((e) => e.name);
  const choose = (name: string) =>
    set("mesh_base_url", `${base}/api/edge${name ? `/${name}` : ""}`);
  return (
    <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
      <span className="text-muted">{t("clients.serving_edge")}</span>
      <select
        className="rounded border border-edge bg-panel2 px-2 py-1 text-sm"
        value={current}
        onChange={(e) => choose(e.target.value)}
      >
        <option value="">{t("clients.edge_default")}</option>
        {names.map((n) => (
          <option key={n} value={n}>
            {n}
          </option>
        ))}
      </select>
      {current && !names.includes(current) ? (
        <span className="text-amber-400">{t("clients.edge_offline", { name: current })}</span>
      ) : null}
    </div>
  );
}
