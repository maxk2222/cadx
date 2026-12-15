import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "./api";

/** The auth gate's load-bearing contract: HTTP error responses must throw
 *  ApiError carrying the status (so a real 401 is distinguishable), while
 *  transport failures stay native TypeErrors. If these ever blur together
 *  again, a dropped packet on a slow link logs the user out — the exact
 *  production bug this test guards. */
describe("api error classification", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("401 responses throw ApiError with status 401", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail: "unauthorized" }), { status: 401 })),
    );
    const err = await api.me().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(401);
  });

  it("network failure stays a non-ApiError — never classifiable as auth failure", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("Failed to fetch");
      }),
    );
    const err = await api.me().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(TypeError);
    expect(err).not.toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBeUndefined();
  });

  it("other http statuses carry their status too — no false 401", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail: "boom" }), { status: 500 })),
    );
    const err = await api.me().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(500);
  });
});
