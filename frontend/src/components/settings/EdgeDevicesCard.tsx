import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { api, errMsg, type EdgeDeviceView } from "../../lib/api";
import { Btn, Card, Chip, Spinner } from "../ui";

export type LiveEdge = {
  name: string;
  connected_at: number;
  caps: Record<string, boolean>;
  machine: Record<string, unknown>;
  edge_id: string | null;
};

export function fmtMb(mb: unknown): string {
  if (typeof mb !== "number" || !Number.isFinite(mb)) return "—";
  return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`;
}

export function machineSummary(machine: Record<string, unknown>): string {
  const parts: string[] = [];
  const device = machine?.device;
  if (typeof device === "string" && device) parts.push(device);
  const vram = machine?.vram_total_mb;
  if (typeof vram === "number" && vram > 0) parts.push(`${fmtMb(vram)} VRAM`);
  const ram = machine?.mem_total_mb;
  if (typeof ram === "number" && ram > 0) parts.push(`${fmtMb(ram)} RAM`);
  return parts.join(" · ");
}

/** one paired-device row — the approval click IS the trust decision of the
 *  edge auto-connect flow (same shape as the AR-headset pairing): the click
 *  on Approve is the single moment the edge's token becomes a live tunnel
 *  credential, and — on a factory-fresh server — the moment mesh/llm traffic
 *  gets auto-wired through the tunnel. Registrations alone never change
 *  anyone's access. */
function DeviceRow({ row, liveEdge }: { row: EdgeDeviceView; liveEdge?: LiveEdge }) {
  const { t } = useTranslation("settings");
  const qc = useQueryClient();
  const invalidate = () => qc.invalidateQueries({ queryKey: ["edgeDevices"] });
  const decide = useMutation({
    mutationFn: ({ decision }: { decision: "approved" | "rejected" }) =>
      api.decideEdgeDevice(row.edgeId, decision),
    onSuccess: invalidate,
  });
  const remove = useMutation({
    mutationFn: () => api.deleteEdgeDevice(row.edgeId),
    onSuccess: invalidate,
  });
  const toneOf = { pending: "amber", approved: "green", rejected: "red" } as const;
  const fmtWhen = (iso: string | null) =>
    iso ? new Date(iso).toLocaleString() : t("edges.never");
  // live hello telemetry wins over the registration-time payload whenever the
  // edge is connected — machine caps can change (driver updates, other load)
  const machine = liveEdge?.machine ?? row.machine ?? {};
  const summary = machineSummary(machine);
  return (
    <div className="flex flex-wrap items-center gap-3 rounded border border-edge bg-panel2/60 px-3 py-2">
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="truncate text-sm font-medium text-fg">
            {row.name || row.edgeId.slice(0, 8)}
          </span>
          <Chip tone={toneOf[row.status]}>{t(`edges.status_${row.status}`)}</Chip>
          {row.connected ? <Chip tone="green">{t("edges.chip_connected")}</Chip> : null}
        </div>
        <div className="mt-0.5 font-mono text-[11px] text-muted">
          {row.edgeId.slice(0, 8)}… · {t("edges.last_seen")}: {fmtWhen(row.lastSeenAt)}
        </div>
        {summary ? <div className="mt-0.5 text-[11px] text-muted">{summary}</div> : null}
        {liveEdge ? (
          <div className="mt-1 flex flex-wrap gap-x-4 gap-y-0.5 text-[11px] text-muted">
            <span>
              VRAM: {fmtMb(machine?.vram_free_mb)} / {fmtMb(machine?.vram_total_mb)}
            </span>
            <span>
              LLM: {liveEdge.caps?.llm ? "✓" : "—"} · Embeddings:{" "}
              {liveEdge.caps?.embeddings ? "✓" : "—"}
            </span>
          </div>
        ) : null}
      </div>
      <div className="flex items-center gap-2">
        {row.status !== "approved" ? (
          <Btn busy={decide.isPending} onClick={() => decide.mutate({ decision: "approved" })}>
            {t("edges.approve")}
          </Btn>
        ) : null}
        {row.status !== "rejected" ? (
          <Btn
            variant="ghost"
            busy={decide.isPending}
            onClick={() => decide.mutate({ decision: "rejected" })}
          >
            {t("edges.reject")}
          </Btn>
        ) : null}
        <Btn
          variant="ghost"
          busy={remove.isPending}
          onClick={() => {
            if (window.confirm(t("edges.delete_confirm", { name: row.name || row.edgeId }))) {
              remove.mutate();
            }
          }}
        >
          {t("edges.delete")}
        </Btn>
      </div>
      {decide.isError ? (
        <div className="w-full text-xs text-red-400">{errMsg(decide.error)}</div>
      ) : null}
      {remove.isError ? (
        <div className="w-full text-xs text-red-400">{errMsg(remove.error)}</div>
      ) : null}
    </div>
  );
}

/** Paired-edge administration — approve/reject/remove. Shared between the
 *  simple setup screen (pairing is the single required action there) and
 *  the advanced Clients tab. Self-fetching; the query cache deduplicates
 *  it against EdgesTab's own polls. */
export default function EdgeDevicesCard() {
  const { t } = useTranslation("settings");
  const devices = useQuery({
    queryKey: ["edgeDevices"],
    queryFn: api.edgeDevices,
    refetchInterval: 5000, // pending edges must appear promptly — the admin is waiting on exactly this
  });
  const live = useQuery({
    queryKey: ["edges"],
    queryFn: api.listEdges,
    refetchInterval: 5000,
  });
  const rows = devices.data ?? [];
  const pendingCount = rows.filter((r) => r.status === "pending").length;
  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between">
        <b className="text-sm">{t("edges.devices_title")}</b>
        {pendingCount > 0 ? (
          <Chip tone="amber">{t("edges.pending_chip", { count: pendingCount })}</Chip>
        ) : null}
      </div>
      {devices.isLoading ? (
        <Spinner />
      ) : devices.isError ? (
        <div className="text-xs text-red-400">{errMsg(devices.error)}</div>
      ) : rows.length === 0 ? (
        <div className="text-xs text-muted">{t("edges.devices_empty")}</div>
      ) : (
        <div className="space-y-2">
          {rows.map((row) => (
            <DeviceRow
              key={row.edgeId}
              row={row}
              liveEdge={(live.data ?? []).find((e) => e.edge_id === row.edgeId)}
            />
          ))}
        </div>
      )}
    </Card>
  );
}
