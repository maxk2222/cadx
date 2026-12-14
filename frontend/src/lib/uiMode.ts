/** ui_mode — basic vs. advanced layout. Per-browser preference
 *  (localStorage): the lay user must be able to land in basic without any
 *  login or admin rights, so this deliberately does NOT live in the
 *  admin-only server settings. A custom event propagates changes live to
 *  every useUiMode consumer in the tab. */

import { useSyncExternalStore } from "react";

export type UiMode = "basic" | "advanced";

const KEY = "kiara.uiMode";
const EVENT = "kiara:uimode-changed";

export function getUiMode(): UiMode {
  try {
    return localStorage.getItem(KEY) === "basic" ? "basic" : "advanced";
  } catch {
    return "advanced";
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

export function useUiMode(): { mode: UiMode; isBasic: boolean; setMode: (m: UiMode) => void } {
  const mode = useSyncExternalStore(subscribe, getUiMode);
  return { mode, isBasic: mode === "basic", setMode: setUiMode };
}
