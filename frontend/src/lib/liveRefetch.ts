/** Central live-refetch polling policy — the backbone that makes manual
 *  reloads unnecessary. Pure decision logic, unit-testable.
 *
 *  The architectural rule (learned the hard way on lossy links): SSE/lifecycle
 *  events are a latency accelerator ONLY. They drop silently on bad networks
 *  and must never be the sole channel through which externally-spawned jobs
 *  become visible. Polling is the backbone — cheap, relentless, correct.
 *
 *  The bootstrap trap this kills: conditional intervals of the form
 *  `data.some(active) ? fast : false` never start polling on a page that
 *  loaded while idle — so a job spawned from chat / another device / an API
 *  client stayed invisible until manual reload. The idle heartbeat below is
 *  what makes such jobs appear by themselves. */

/** ms between refetches while work is visibly running — the live-demo cadence */
export const LIVE_ACTIVE_MS = 2500;

/** ms between refetches while apparently idle — the heartbeat that makes
 *  externally-spawned jobs appear without any reload. 30s worst-case
 *  discovery latency when every event is lost; usually SSE wins and it is
 *  effectively instant. */
export const LIVE_IDLE_HEARTBEAT_MS = 30_000;

export interface LiveRefetchInput {
  /** the query's own data already shows queued/running/waiting work */
  hasActiveData: boolean;
  /** document.hidden — background tabs get the heartbeat, not the live cadence */
  documentHidden: boolean;
}

export function liveRefetchInterval(input: LiveRefetchInput): number {
  if (input.hasActiveData && !input.documentHidden) return LIVE_ACTIVE_MS;
  return LIVE_IDLE_HEARTBEAT_MS;
}

/** convenience for the common document access, injectable for tests */
export function pageHidden(): boolean {
  return typeof document !== "undefined" && document.hidden;
}
