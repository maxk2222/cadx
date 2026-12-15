/** Honest remaining-time estimation for running jobs — pure functions,
 *  unit-testable without a DOM.
 *
 *  The honesty contract: progress is an iteration fraction, not a time
 *  fraction, and early estimates lie systematically (pipelines front-load
 *  cheap steps). So the estimator refuses to guess below a confidence
 *  floor and rounds coarsely when it does answer — false precision would
 *  be dishonest. Elapsed time is always exact and needs no estimation. */

export interface EtaResult {
  /** estimated remaining seconds; null when the estimate is not load-bearing */
  remainingS: number | null;
  /** exact elapsed seconds since started_at */
  elapsedS: number;
}

/** Minimum progress before any extrapolation is shown at all — below this
 *  the error bars dwarf the estimate and the honest answer is "follows". */
const MIN_PROGRESS_FOR_ETA = 0.1;

export interface EtaQuality {
  /** job.iteration — the worker derives progress from iterations only when > 0 */
  iteration?: number | null;
  /** job.live.max_iterations — present only when the iteration budget is known */
  maxIterations?: number | null;
}

/** Progress-quality gate, mirroring the worker exactly
 *  (backend/kiara/agent/worker_jobs.py): when no iteration budget is known,
 *  progress is a synthetic +0.05-per-event liveness bump capped at 0.95 —
 *  it says nothing about time and extrapolating it would be a lie. Only
 *  iteration-derived fractions may feed the estimate. Mission-style jobs
 *  (guide pipeline) carry no budget and therefore honestly report
 *  "estimate follows" for now. */
export function progressIsTimeMeaningful(q: EtaQuality): boolean {
  return (
    typeof q.maxIterations === "number" &&
    q.maxIterations > 0 &&
    typeof q.iteration === "number" &&
    q.iteration > 0
  );
}

export function estimateJobEta(
  progress: number | null | undefined,
  startedAt: string | null | undefined,
  nowMs: number,
  quality: EtaQuality = {},
): EtaResult | null {
  if (!startedAt) return null;
  const startMs = Date.parse(startedAt);
  if (!Number.isFinite(startMs)) return null;
  const elapsedS = Math.max(0, (nowMs - startMs) / 1000);
  const p = typeof progress === "number" ? progress : 0;
  if (!progressIsTimeMeaningful(quality) || !(p >= MIN_PROGRESS_FOR_ETA) || p >= 1) {
    // synthetic liveness progression, below the floor, or already done —
    // in all three cases there is no honest number to show
    return { remainingS: null, elapsedS };
  }
  // elapsed = p × total  →  remaining = elapsed × (1−p)/p
  const remainingS = elapsedS * ((1 - p) / p);
  return { remainingS: coarseRound(remainingS), elapsedS };
}

/** Coarse rounding — the estimate is an order of magnitude, not a promise.
 *  Under 2 min: 30s steps; under 10 min: whole minutes; beyond: 5-min steps. */
function coarseRound(seconds: number): number {
  if (seconds < 120) return Math.max(30, Math.round(seconds / 30) * 30);
  if (seconds < 600) return Math.round(seconds / 60) * 60;
  return Math.round(seconds / 300) * 300;
}

/** mm:ss or h:mm:ss for the elapsed/remaining displays. */
export function formatDuration(totalSeconds: number): string {
  const s = Math.max(0, Math.round(totalSeconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = h > 0 ? String(m).padStart(2, "0") : String(m);
  const ss = String(sec).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}
