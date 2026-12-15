/** ui_mode — basic vs. advanced layout. Per-browser preference
 *  (localStorage): the lay user must be able to land in basic without any
 *  login or admin rights, so this deliberately does NOT live in the
 *  admin-only server settings. A custom event propagates changes live to
 *  every useUiMode consumer in the tab. */

import { useSyncExternalStore } from "react";

export type UiMode = "basic" | "advanced";

const KEY = "kiara.uiMode";
const EVENT = "kiara:uimode-changed";

/** basic is the default for new browsers — the lay audience lands in the
 *  calm surface, power users opt into advanced once and the explicit choice
 *  is honored forever (storage value, server-synced across devices). */
export function getUiMode(): UiMode {
  try {
    return localStorage.getItem(KEY) === "advanced" ? "advanced" : "basic";
  } catch {
    return "basic";
  }
}

export function setUiMode(mode: UiMode): void {
  try {
    localStorage.setItem(KEY, mode);
  } catch {
    /* private mode — in-memory fallback is fine, the event still fires */
  }
  window.dispatchEvent(new Event(EVENT));
}

function subscribe(cb: () => void): () => void {
  window.addEventListener(EVENT, cb);
  // cross-tab sync via the storage event keeps parallel tabs coherent
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(EVENT, cb);
    window.removeEventListener("storage", cb);
  };
}

/** server sync (ws-a.1): the preference follows the user across devices
 *  once authenticated. loop-free by construction — applyServerMode writes
 *  localStorage directly and never re-pushes; only the explicit user
 *  toggle (setMode) pushes upstream. fire-and-forget upstream: the local
 *  layer is fully functional offline, a failed sync is silently retried
 *  at the next toggle rather than surfaced as noise. */
export function applyServerMode(serverMode: string): void {
  if (serverMode === "basic" || serverMode === "advanced") {
    if (getUiMode() !== serverMode) {
      try {
        localStorage.setItem(KEY, serverMode);
      } catch {
        /* private mode — the event still propagates the change */
      }
      window.dispatchEvent(new Event(EVENT));
    }
  }
}

async function pushServerMode(mode: UiMode): Promise<void> {
  try {
    const { api } = await import("./api");
    await api.setUiModePref(mode);
  } catch {
    /* logged-out or offline — localStorage already has it, next toggle retries */
  }
}

export function useUiMode(): { mode: UiMode; isBasic: boolean; setMode: (m: UiMode) => void } {
  const mode = useSyncExternalStore(subscribe, getUiMode);
  return {
    mode,
    isBasic: mode === "basic",
    setMode: (m: UiMode) => {
      setUiMode(m);
      void pushServerMode(m);
    },
  };
}

/** Landing tab when a version page opens. Advanced users opening a guide
 *  version want the guide itself — it is the reason the version exists.
 *  In basic the model is the tangible entry point ("default seite soll
 *  modell sein, nicht anleitung"): the assembly renders in the viewer,
 *  the Anleitung stays one explicit tab click away. */
export function initialVersionTab<T extends string>(
  kind: string | undefined,
  isBasic: boolean,
  guideTab: T,
  overviewTab: T,
): T {
  return kind === "guide" && !isBasic ? guideTab : overviewTab;
}
