import { describe, expect, it } from "vitest";
import { getUiMode, initialVersionTab } from "./uiMode";

describe("initialVersionTab", () => {
  it("advanced lands guide versions on the guide tab", () => {
    expect(initialVersionTab("guide", false, "guide", "overview")).toBe("guide");
  });

  it("basic lands guide versions on the model tab — the guide is one click away", () => {
    // regression anchor: basic project deep-links must open the MODEL,
    // not the Anleitung (user requirement 2026-12-15)
    expect(initialVersionTab("guide", true, "guide", "overview")).toBe("overview");
  });

  it("part versions always land on the model tab in both modes", () => {
    expect(initialVersionTab("generate", false, "guide", "overview")).toBe("overview");
    expect(initialVersionTab("generate", true, "guide", "overview")).toBe("overview");
    expect(initialVersionTab(undefined, true, "guide", "overview")).toBe("overview");
  });
});

describe("getUiMode default", () => {
  it("basic is the factory default (no stored choice)", () => {
    expect(getUiMode()).toBe("basic");
  });
});
