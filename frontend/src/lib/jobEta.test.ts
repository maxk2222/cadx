import { describe, expect, it } from "vitest";
import { estimateJobEta, formatDuration } from "./jobEta";

const NOW = Date.parse("2026-12-15T12:00:00Z");
const started = (secondsAgo: number) => new Date(NOW - secondsAgo * 1000).toISOString();

describe("estimateJobEta", () => {
  it("refuses to estimate below the confidence floor — honest null", () => {
    const r = estimateJobEta(0.05, started(600), NOW);
    expect(r).not.toBeNull();
    expect(r!.remainingS).toBeNull();
    expect(r!.elapsedS).toBeCloseTo(600, 0);
  });

  it("estimates proportionally at meaningful progress", () => {
    // 50% after 10 minutes → 10 minutes remaining, coarse-rounded to minutes
    const r = estimateJobEta(0.5, started(600), NOW);
    expect(r!.remainingS).toBe(600);
  });

  it("rounds coarsely — never false precision", () => {
    // 30% after 100s → 233s raw → must round to a 30s step, not 233
    const r = estimateJobEta(0.3, started(100), NOW);
    expect(r!.remainingS).not.toBeNull();
    expect(r!.remainingS! % 30).toBe(0);
  });

  it("returns null without a start timestamp", () => {
    expect(estimateJobEta(0.5, null, NOW)).toBeNull();
    expect(estimateJobEta(0.5, undefined, NOW)).toBeNull();
  });

  it("never estimates negative or nonsense for finished/overflowing progress", () => {
    const r = estimateJobEta(1.0, started(600), NOW);
    expect(r!.remainingS).toBeNull();
  });

  it("elapsed is exact even when estimation is refused", () => {
    const r = estimateJobEta(0, started(342), NOW);
    expect(r!.elapsedS).toBeCloseTo(342, 0);
  });

  it("long jobs get 5-minute-step rounding", () => {
    // 20% after 600s → 2400s remaining → stays a multiple of 300
    const r = estimateJobEta(0.2, started(600), NOW);
    expect(r!.remainingS! % 300).toBe(0);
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
