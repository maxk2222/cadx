import { describe, expect, it } from "vitest";
import { LIVE_ACTIVE_MS, LIVE_IDLE_HEARTBEAT_MS, liveRefetchInterval } from "./liveRefetch";

describe("liveRefetchInterval — the never-reload-again policy", () => {
  it("active + visible → live cadence", () => {
    expect(liveRefetchInterval({ hasActiveData: true, documentHidden: false })).toBe(
      LIVE_ACTIVE_MS,
    );
  });

  it("idle + visible → heartbeat, NEVER false (the bootstrap trap)", () => {
    const iv = liveRefetchInterval({ hasActiveData: false, documentHidden: false });
    expect(iv).toBe(LIVE_IDLE_HEARTBEAT_MS);
    expect(iv).toBeGreaterThan(0);
  });

  it("active + hidden → heartbeat only (background tab throttling)", () => {
    expect(liveRefetchInterval({ hasActiveData: true, documentHidden: true })).toBe(
      LIVE_IDLE_HEARTBEAT_MS,
    );
  });

  it("no input state ever disables polling entirely", () => {
    for (const hasActiveData of [true, false])
      for (const documentHidden of [true, false])
        expect(liveRefetchInterval({ hasActiveData, documentHidden })).toBeGreaterThan(0);
  });
});
