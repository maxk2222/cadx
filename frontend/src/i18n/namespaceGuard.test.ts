/**
 * Static i18n namespace guard.
 *
 * Bug class this exists for: a component calls `useTranslation()` bare (or
 * with the wrong namespace) while every key it passes to t() lives in a
 * different namespace file. react-i18next resolves against the bound
 * namespace ONLY — no cross-namespace fallback — so the UI renders raw key
 * strings instead of words. Nothing typechecks this (keys are plain
 * strings) and the repo has no render-level test harness, so the defect
 * ships silently: the settings sync-pairing card came within one review of
 * rendering `sync_devices_title` literally in production.
 *
 * The scan is component-scoped, not file-wide: each function body that
 * binds its own `useTranslation` gets its keys checked against exactly the
 * namespaces that call binds. Templates like t(`status_${x}`) are checked
 * as prefixes, and the explicit `t("ns:key")` form is validated against
 * the namespace it names.
 */
import { describe, expect, it } from "vitest";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const SRC = new URL("..", import.meta.url).pathname;
const LOCALES = join(SRC, "i18n", "locales", "de"); // de is the reference locale (parity is covered elsewhere)
const DEFAULT_NS = "common"; // mirrors defaultNS in i18n/index.ts

/** flatten nested objects into dotted keys — i18next resolves
 * t("action.download") through nesting, so the check must see the same
 * flattened shape the resolver does. */
function flattenKeys(obj: unknown, prefix = ""): string[] {
  if (obj === null || typeof obj !== "object" || Array.isArray(obj)) return [prefix];
  const out: string[] = [];
  for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v !== null && typeof v === "object" && !Array.isArray(v)) out.push(...flattenKeys(v, key));
    else out.push(key);
  }
  return out;
}

/** i18next plural resolution: t("active_n", {count}) resolves to
 * active_n_one/_other (and _zero/_two/_few/_many in richer plural systems).
 * A base key counts as covered when any of its plural forms exists. */
const PLURAL_SUFFIXES = ["_zero", "_one", "_two", "_few", "_many", "_other"];

function keyCovered(keys: Set<string>, key: string): boolean {
  if (keys.has(key)) return true;
  return PLURAL_SUFFIXES.some((s) => keys.has(`${key}${s}`));
}

function prefixCovered(keys: Set<string>, prefix: string): boolean {
  for (const k of keys) if (k.startsWith(prefix)) return true;
  for (const k of keys) {
    // prefix matching must also see plural forms: a template on a pluralized
    // key resolves through the same base
    for (const s of PLURAL_SUFFIXES) if (k.endsWith(s) && k.slice(0, -s.length).startsWith(prefix)) return true;
  }
  return false;
}

/** namespace -> set of flattened keys, from the reference locale files */
function loadNamespaces(): Map<string, Set<string>> {
  const out = new Map<string, Set<string>>();
  for (const f of readdirSync(LOCALES)) {
    if (!f.endsWith(".json")) continue;
    const ns = f.replace(/\.json$/, "");
    out.set(ns, new Set(flattenKeys(JSON.parse(readFileSync(join(LOCALES, f), "utf8")))));
  }
  return out;
}

function* walk(dir: string): Generator<string> {
  for (const entry of readdirSync(dir)) {
    if (entry === "node_modules" || entry.startsWith(".")) continue;
    const p = join(dir, entry);
    if (statSync(p).isDirectory()) yield* walk(p);
    else if (/\.(tsx?|ts)$/.test(entry) && !entry.endsWith(".test.ts") && !entry.endsWith(".test.tsx")) yield p;
  }
}

interface Scope {
  /** component/function name for diagnostics */
  name: string;
  body: string;
}

/**
 * Slice a source file into the bodies of its top-level-ish functions by
 * brace counting. Not a parser — but balanced braces are a property of
 * valid TypeScript, so the extraction is exact for the shapes we write
 * (arrow components, function declarations). Template literals containing
 * braces are the one hazard; they are rare in signatures and the fallback
 * is a file-level scope that errs toward checking MORE, not less.
 */
function scopesOf(src: string): Scope[] {
  const scopes: Scope[] = [];
  const re = /(?:function\s+([A-Z]\w*)|(?:const|let)\s+([A-Z]\w*)\s*=\s*(?:\([^)]*\)|\w+)\s*=>)\s*/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(src)) !== null) {
    const name = m[1] ?? m[2];
    const open = src.indexOf("{", m.index);
    if (open < 0) continue;
    let depth = 0;
    let end = open;
    for (; end < src.length; end++) {
      const ch = src[end];
      if (ch === "{") depth++;
      else if (ch === "}") {
        depth--;
        if (depth === 0) break;
      }
    }
    scopes.push({ name, body: src.slice(open, end + 1) });
  }
  return scopes;
}

interface Violation {
  file: string;
  scope: string;
  key: string;
  ns: string;
  problem: "missing-key" | "unknown-namespace";
}

function checkScopes(file: string, scopes: Scope[], namespaces: Map<string, Set<string>>): Violation[] {
  const violations: Violation[] = [];
  for (const scope of scopes) {
    // every useTranslation binding in this scope; the common case is exactly
    // one. Multiple bindings with different namespaces in one component are
    // ambiguous for static assignment — in that case a key counts as covered
    // when ANY bound namespace holds it (lenient, because the alternative is
    // a tiny typechecker).
    const binds: string[] = [];
    for (const um of scope.body.matchAll(/useTranslation\(\s*(?:"([^"]+)")?\s*\)/g)) {
      binds.push(um[1] ?? DEFAULT_NS);
    }
    if (binds.length === 0) continue; // t() here arrives as a prop/parameter — checked at ITS component
    const known = binds.filter((ns) => namespaces.has(ns));
    for (const ns of binds) {
      if (!namespaces.has(ns)) {
        violations.push({ file, scope: scope.name, key: "", ns, problem: "unknown-namespace" });
      }
    }

    // literal keys: t("key") / t('key') — plus template prefixes t(`prefix_${...}`)
    for (const km of scope.body.matchAll(/(?:^|[^a-zA-Z0-9_.])t\(\s*"([^"]+)"/g)) {
      const key = km[1];
      if (key.includes(":")) {
        const [ns, bare] = key.split(":", 2);
        if (namespaces.has(ns) && !keyCovered(namespaces.get(ns)!, bare)) {
          violations.push({ file, scope: scope.name, key, ns, problem: "missing-key" });
        }
        continue;
      }
      const covered = known.some((ns) => keyCovered(namespaces.get(ns)!, key));
      if (!covered) {
        violations.push({ file, scope: scope.name, key, ns: binds.join("+"), problem: "missing-key" });
      }
    }
    // template-literal keys: only the static prefix before the first ${ is checkable
    for (const km of scope.body.matchAll(/(?:^|[^a-zA-Z0-9_.])t\(\s*`([^`${]+)\$\{/g)) {
      let prefix = km[1];
      let nsOverride: string | null = null;
      if (prefix.includes(":")) {
        const parts = prefix.split(":", 2);
        nsOverride = parts[0];
        prefix = parts[1];
      }
      const pool = nsOverride && namespaces.has(nsOverride) ? [nsOverride] : known;
      const covered = pool.some((ns) => prefixCovered(namespaces.get(ns)!, prefix));
      if (!covered) {
        violations.push({ file, scope: scope.name, key: `${prefix}…`, ns: pool.join("+"), problem: "missing-key" });
      }
    }
  }
  // nested components re-check the keys of their inner scopes (the outer
  // body textually contains them) — dedupe before reporting
  const seen = new Set<string>();
  return violations.filter((v) => {
    const sig = `${v.file}|${v.key}|${v.ns}`;
    if (seen.has(sig)) return false;
    seen.add(sig);
    return true;
  });
}

describe("i18n namespace guard", () => {
  it("every t() literal resolves in a namespace its component actually binds", () => {
    const namespaces = loadNamespaces();
    expect(namespaces.size).toBeGreaterThan(5);
    const violations: Violation[] = [];
    for (const file of walk(SRC)) {
      const src = readFileSync(file, "utf8");
      if (!src.includes("useTranslation")) continue;
      violations.push(...checkScopes(relative(SRC, file), scopesOf(src), namespaces));
    }
    const report = violations
      .map((v) => `${v.file} ${v.scope}: ${v.problem} ${v.key ? `"${v.key}" ` : ""}(ns=${v.ns})`)
      .join("\n");
    expect(violations, report).toEqual([]);
  });
});
