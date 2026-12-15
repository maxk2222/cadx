import { describe, expect, it } from "vitest";
import { estimateJobEta, formatDuration, progressIsTimeMeaningful } from "./jobEta";

const NOW = Date.parse("2026-12-15T12:00:00Z");
const started = (secondsAgo: number) => new Date(NOW - secondsAgo * 1000).toISOString();
// iteration-derived quality — the only case the worker produces a real fraction
const REAL = { iteration: 5, maxIterations: 10 };

describe("estimateJobEta", () => {
  it("refuses to estimate below the confidence floor — honest null", () => {
    const r = estimateJobEta(0.05, started(600), NOW, REAL);
    expect(r).not.toBeNull();
    expect(r!.remainingS).toBeNull();
    expect(r!.elapsedS).toBeCloseTo(600, 0);
  });

  it("estimates proportionally at meaningful progress", () => {
    // 50% after 10 minutes → 10 minutes remaining, coarse-rounded to minutes
    const r = estimateJobEta(0.5, started(600), NOW, REAL);
    expect(r!.remainingS).toBe(600);
  });

  it("rounds coarsely — never false precision", () => {
    // 30% after 100s → 233s raw → must round to a 30s step, not 233
    const r = estimateJobEta(0.3, started(100), NOW, REAL);
    expect(r!.remainingS).not.toBeNull();
    expect(r!.remainingS! % 30).toBe(0);
  });

  it("returns null without a start timestamp", () => {
    expect(estimateJobEta(0.5, null, NOW, REAL)).toBeNull();
    expect(estimateJobEta(0.5, undefined, NOW, REAL)).toBeNull();
  });

  it("never estimates negative or nonsense for finished/overflowing progress", () => {
    const r = estimateJobEta(1.0, started(600), NOW, REAL);
    expect(r!.remainingS).toBeNull();
  });

  it("elapsed is exact even when estimation is refused", () => {
    const r = estimateJobEta(0, started(342), NOW, REAL);
    expect(r!.elapsedS).toBeCloseTo(342, 0);
  });

  it("long jobs get 5-minute-step rounding", () => {
    // 20% after 600s → 2400s remaining → stays a multiple of 300
    const r = estimateJobEta(0.2, started(600), NOW, REAL);
    expect(r!.remainingS! % 300).toBe(0);
  });

  // --- the synthetic-liveness trap, mirroring the worker exactly ---

  it("REFUSES the 0.95 liveness cap when no iteration budget exists", () => {
    // mission-style jobs (guide pipeline) reach 0.95 within a minute purely
    // from +0.05 event bumps — extrapolating that would be a confident lie
    const r = estimateJobEta(0.95, started(60), NOW, { iteration: 0, maxIterations: null });
    expect(r!.remainingS).toBeNull();
    expect(r!.elapsedS).toBeCloseTo(60, 0);
  });

  it("refuses missing quality metadata entirely", () => {
    const r = estimateJobEta(0.5, started(600), NOW);
    expect(r!.remainingS).toBeNull();
  });

  it("refuses when iteration is still zero even with a budget", () => {
    const r = estimateJobEta(0.5, started(600), NOW, { iteration: 0, maxIterations: 10 });
    expect(r!.remainingS).toBeNull();
  });
});

describe("progressIsTimeMeaningful — the worker's own condition", () => {
  it("true only with budget AND started iterations", () => {
    expect(progressIsTimeMeaningful({ iteration: 3, maxIterations: 10 })).toBe(true);
    expect(progressIsTimeMeaningful({ iteration: 0, maxIterations: 10 })).toBe(false);
    expect(progressIsTimeMeaningful({ iteration: 3, maxIterations: 0 })).toBe(false);
    expect(progressIsTimeMeaningful({ iteration: 3, maxIterations: null })).toBe(false);
    expect(progressIsTimeMeaningful({})).toBe(false);
  });
});

describe("formatDuration", () => {
  it("formats mm:ss below an hour", () => {
    expect(formatDuration(83)).toBe("1:23");
    expect(formatDuration(0)).toBe("0:00");
  });

  it("formats h:mm:ss at an hour and beyond", () => {
    expect(formatDuration(3661)).toBe("1:01:01");
  });
});
