import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { api } from "../lib/api";
import ClientCard from "./ClientCard";
import EdgeDevicesCard, {
  fmtMb,
  type LiveEdge,
} from "./settings/EdgeDevicesCard";
import { Card, Chip, SectionTitle } from "./ui";

/** Settings → clients: the reverse-connect topology plus the auto-connect
 *  pairing administration. GPU workstations running kiara-edge dial OUT to
 *  this backend — no open port on their side; pairing is how they earn the
 *  tunnel credential without anyone copying secrets onto the workstation. */
export default function EdgesTab() {
  const { t } = useTranslation("settings");
  const devices = useQuery({
    queryKey: ["edgeDevices"],
    queryFn: api.edgeDevices,
    refetchInterval: 5000,
  });
  const live = useQuery({
    queryKey: ["edges"],
    queryFn: api.listEdges,
    refetchInterval: 5000,
  });

  const rows = devices.data ?? [];
  // a live edge with no pairing row connected via the deployment/bootstrap
  // token — works, but is anonymous: no per-device revocation, no machine
  // identity. Surface it so the admin knows pairing is the upgrade path.
  // matching is by the cryptographically bound edge_id (paired connections
  // carry it in the hello), never by the self-declared display name.
  const knownIds = new Set(rows.map((r) => r.edgeId));
  const unpairedLive = (live.data ?? []).filter((e) => !e.edge_id || !knownIds.has(e.edge_id));
  // every connected edge is a managed client — the tunnel name addresses
  // its /internal/admin surface through the backend's admin proxy
  const liveEdges = live.data ?? [];

  return (
    <div className="space-y-4">
      <SectionTitle>{t("edges.title")}</SectionTitle>
      <p className="text-sm text-muted">{t("edges.hint")}</p>

      {liveEdges.map((e) => (
        <ClientCard key={e.name} name={e.name} />
      ))}

      <EdgeDevicesCard />

      {unpairedLive.map((e: LiveEdge) => (
        <Card key={e.name}>
          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
            <b className="text-base">{e.name}</b>
            <Chip tone="amber">{t("edges.chip_unpaired")}</Chip>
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
          <div className="mt-2 text-xs text-muted">{t("edges.unpaired_hint")}</div>
          <div className="mt-1 text-xs text-muted">
            {t("edges.baseurl")}: <code>/api/edge/{e.name}/v1</code>
          </div>
        </Card>
      ))}
    </div>
  );
}
