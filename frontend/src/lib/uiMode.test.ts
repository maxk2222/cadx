// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { getUiMode, setUiMode } from "./uiMode";

describe("getUiMode — basic is the default for new browsers", () => {
  beforeEach(() => localStorage.clear());

  it("no stored preference → basic (lay audience lands calm)", () => {
    expect(getUiMode()).toBe("basic");
  });

  it("explicit advanced choice is honored forever", () => {
    setUiMode("advanced");
    expect(getUiMode()).toBe("advanced");
  });

  it("explicit basic round-trips", () => {
    setUiMode("basic");
    expect(getUiMode()).toBe("basic");
  });

  it("garbage values degrade to the safe default, never to advanced", () => {
    localStorage.setItem("kiara.uiMode", "gibberish");
    expect(getUiMode()).toBe("basic");
  });
});
