import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type {
  MeshHealth,
  MeshModelInfo,
  ProviderTestResult,
  Settings,
} from "../../lib/types";
import ModelsTab from "../ModelsTab";
import { Btn, Card, Chip, SectionTitle } from "../ui";
import EdgeDevicesCard from "./EdgeDevicesCard";
import { EdgePicker, FIELD_GRID, fmtCtx, type FieldSpec } from "./shared";

export interface KeySlot {
  value: string;
  setValue: (v: string) => void;
  cleared: boolean;
  toggleClear: () => void;
}

/** everything the simple setup screen borrows from the SettingsPage form
 *  machinery — the page owns state + save, this component only renders. */
export interface SetupCtx {
  s: Settings;
  form: Record<string, string>;
  set: (key: string, v: string) => void;
  field: (spec: FieldSpec) => ReactNode;
  apiKeyField: (
    label: string,
    isSet: boolean,
    value: string,
    onChange: (v: string) => void,
    cleared: boolean,
    onToggleClear: () => void,
    hint?: string,
  ) => ReactNode;
  extModelField: (key: string, label: string, hint?: string) => ReactNode;
  clientModelField: (spec: {
    key: string;
    label: string;
    hint?: string;
    empty?: string;
  }) => ReactNode;
  meshModelField: () => ReactNode;
  imageModelField: (
    key: "image_model" | "image_edit_model",
    label: string,
    hint?: string,
  ) => ReactNode;
  clientLlm: MeshModelInfo[];
  imageAdapters: MeshModelInfo[];
  allModels: MeshModelInfo[];
  machine: {
    device: string;
    mem_free_mb?: number | null;
    mem_total_mb?: number | null;
    vram_free_mb?: number | null;
    vram_total_mb?: number | null;
  } | null;
  meshHealth?: MeshHealth;
  llmKey: KeySlot;
  tripoKey: KeySlot;
  imageKey: KeySlot;
  hfKey: KeySlot;
  tp?: ProviderTestResult;
  testBusy: boolean;
  testError?: string;
  onTest: () => void;
}

/** basic mode — one guided setup screen: client pairing, provider choice,
 *  model pickers, keys. Every expert knob (budgets, timeouts, FEM,
 *  executor) stays reachable by switching the UI mode to advanced. */
export default function SimpleSetup({ c }: { c: SetupCtx }) {
  const { t } = useTranslation("settings");
  const { s, form, set } = c;
  const llmBackend = form.model_provider || "external";
  const meshBackend = form.mesh_backend || "client";
  const imageBackend = form.image_backend || "client";
  const meshOnline = !!c.meshHealth?.ok;
  const pickedVision = c.clientLlm.find((m) => m.id === form.llm_model_vision);
  const edgeTunnel = /\/api\/edge(\/|$)/.test(form.mesh_base_url ?? "");

  return (
    <div className="space-y-4">
      <EdgeDevicesCard />

      {/* ---- LLM provider ---- */}
      <Card className="p-4">
        <SectionTitle>{t("provider_title")}</SectionTitle>
        <div className="mb-4 flex gap-1 rounded-lg border border-edge bg-panel/80 p-1">
          {(
            [
              ["client", t("backend_client")],
              ["external", t("backend_external")],
            ] as const
          ).map(([v, l]) => (
            <button
              key={v}
              onClick={() => set("model_provider", v)}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm transition-colors ${
                llmBackend === v
                  ? "bg-edge2 font-medium text-fg"
                  : "text-muted hover:bg-panel2 hover:text-fg"
              }`}
            >
              {l}
            </button>
          ))}
        </div>

        {llmBackend === "client" ? (
          <>
            <div className="mb-3 text-xs text-faint">
              {meshOnline
                ? t("sidecar_online", {
                    n: c.clientLlm.filter((m) => m.downloaded).length,
                    total: c.clientLlm.length,
                  })
                : t("sidecar_offline")}
            </div>
            <EdgePicker meshBaseUrl={form.mesh_base_url || ""} set={set} />
            {!edgeTunnel && (
              <div className="mb-3 rounded-md border border-amber-700 bg-amber-950/40 p-2 text-sm text-amber-300">
                {t("simple.no_client_url")}
              </div>
            )}
            <div className={FIELD_GRID}>
              {c.clientModelField({
                key: "llm_model_vision",
                label: t("f.llm_model_vision"),
                hint: t("f.llm_model_vision_h"),
              })}
              {c.clientModelField({
                key: "llm_model_code",
                label: t("f.llm_model_code"),
                hint: t("f.llm_model_code_h"),
              })}
            </div>
            {pickedVision && !pickedVision.supports_vision && (
              <div className="mb-3 rounded-md border border-amber-700 bg-amber-950/40 p-2 text-sm text-amber-300">
                {t("vision_needed")}
              </div>
            )}
          </>
        ) : (
          <>
            <div className="mb-3 text-xs text-muted">{t("external_hint")}</div>
            {!s.llm_api_key_set && (
              <div className="mb-3 rounded-md border border-amber-700 bg-amber-950/40 p-2 text-sm text-amber-300">
                {t("no_key_warn")}
              </div>
            )}
            <div className={FIELD_GRID}>
              {c.field({
                key: "llm_base_url",
                label: t("f.llm_base_url"),
                hint: t("f.llm_base_url_h"),
                wide: true,
              })}
              <div className="sm:col-span-2">
                {c.apiKeyField(
                  t("key_api"),
                  s.llm_api_key_set,
                  c.llmKey.value,
                  c.llmKey.setValue,
                  c.llmKey.cleared,
                  c.llmKey.toggleClear,
                )}
              </div>
              {c.extModelField(
                "llm_model_vision",
                t("f.llm_model_vision"),
                t("f.llm_model_vision_h"),
              )}
              {c.extModelField(
                "llm_model_code",
                t("f.llm_model_code"),
                t("f.llm_model_code_h"),
              )}
            </div>
          </>
        )}
        <div className="mt-2 flex items-center gap-2">
          <Btn variant="ghost" onClick={c.onTest} busy={c.testBusy}>
            {t("test_provider")}
          </Btn>
          {c.tp && (
            <span className={`text-xs ${c.tp.ok ? "text-emerald-400" : "text-red-400"}`}>
              {c.tp.ok
                ? `${t("test_ok", { ms: c.tp.latency_ms })}${c.tp.vision_ok ? ` · ${t("vision_ok")}` : ` · ${t("vision_failed")}`}${
                    c.tp.context?.code?.context_tokens
                      ? ` · ctx ${fmtCtx(c.tp.context.code.context_tokens)} (${c.tp.context.code.source || t("detected")})`
                      : ""
                  }`
                : t("test_failed", { err: c.tp.error ?? "?" })}
            </span>
          )}
          {c.testError && <span className="text-xs text-red-400">{c.testError}</span>}
        </div>
      </Card>

      {/* ---- mesh (image → 3D) ---- */}
      <Card className="p-4">
        <div className="mb-3 flex items-center justify-between">
          <SectionTitle>{t("mesh_title")}</SectionTitle>
          {meshBackend === "client" && c.meshHealth && (
            <Chip tone={meshOnline ? "green" : "red"} title={c.meshHealth.error ?? ""}>
              {meshOnline ? `online · ${c.meshHealth.device}` : "offline"}
            </Chip>
          )}
        </div>
        <div className="mb-4 flex gap-1 rounded-lg border border-edge bg-panel/80 p-1">
          {(
            [
              ["client", t("backend_client")],
              ["tripo", "Tripo3D API"],
            ] as const
          ).map(([v, l]) => (
            <button
              key={v}
              onClick={() => set("mesh_backend", v)}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm transition-colors ${
                meshBackend === v
                  ? "bg-edge2 font-medium text-fg"
                  : "text-muted hover:bg-panel2 hover:text-fg"
              }`}
            >
              {l}
            </button>
          ))}
        </div>
        {meshBackend === "client" ? (
          <>
            {!meshOnline && (
              <div className="mb-2 text-xs text-faint">
                {t("mesh_offline_pre")} <code>kiara-edge</code>. {t("mesh_offline_post")}
              </div>
            )}
            <div className={FIELD_GRID}>{c.meshModelField()}</div>
          </>
        ) : (
          <>
            <div className="mb-3 text-xs text-muted">{t("tripo_hint")}</div>
            <div className={FIELD_GRID}>
              <div className="sm:col-span-2">
                {c.apiKeyField(
                  t("key_tripo"),
                  s.tripo_api_key_set,
                  c.tripoKey.value,
                  c.tripoKey.setValue,
                  c.tripoKey.cleared,
                  c.tripoKey.toggleClear,
                )}
              </div>
              {c.field({
                key: "tripo_model",
                label: t("f.tripo_model"),
                options: [
                  ["v2.5-20250123", "v2.5-20250123"],
                  ["v2.0-20240919", "v2.0-20240919"],
                  ["v1.4-20240625", "v1.4-20240625"],
                ],
              })}
            </div>
          </>
        )}
      </Card>

      {/* ---- image generation ---- */}
      <Card className="p-4">
        <div className="mb-3 flex items-center justify-between">
          <SectionTitle>{t("image_title")}</SectionTitle>
          {imageBackend === "client" && c.meshHealth && (
            <Chip
              tone={
                !meshOnline ? "red" : c.imageAdapters.length ? "green" : "amber"
              }
              title={c.meshHealth.error ?? ""}
            >
              {!meshOnline
                ? "offline"
                : c.imageAdapters.length
                  ? `online · ${c.imageAdapters.length}`
                  : t("st.no_adapters")}
            </Chip>
          )}
        </div>
        <div className="mb-4 flex gap-1 rounded-lg border border-edge bg-panel/80 p-1">
          {(
            [
              ["client", t("backend_client")],
              ["openai", "OpenAI API"],
            ] as const
          ).map(([v, l]) => (
            <button
              key={v}
              onClick={() => set("image_backend", v)}
              className={`flex-1 rounded-md px-3 py-1.5 text-sm transition-colors ${
                imageBackend === v
                  ? "bg-edge2 font-medium text-fg"
                  : "text-muted hover:bg-panel2 hover:text-fg"
              }`}
            >
              {l}
            </button>
          ))}
        </div>
        {imageBackend === "client" ? (
          <div className={FIELD_GRID}>
            {c.imageModelField("image_model", t("f.image_model"))}
            {c.imageModelField(
              "image_edit_model",
              t("f.image_edit_model"),
              t("f.image_edit_model_h"),
            )}
          </div>
        ) : (
          <>
            <div className="mb-3 text-xs text-muted">{t("openai_img_hint")}</div>
            <div className={FIELD_GRID}>
              {c.field({
                key: "image_openai_model",
                label: t("f.image_openai_model"),
                options: [
                  ["gpt-image-1", "gpt-image-1"],
                  ["dall-e-3", "dall-e-3"],
                  ["dall-e-2", "dall-e-2"],
                ],
              })}
              <div className="sm:col-span-2">
                {c.apiKeyField(
                  t("key_image"),
                  s.image_api_key_set,
                  c.imageKey.value,
                  c.imageKey.setValue,
                  c.imageKey.cleared,
                  c.imageKey.toggleClear,
                  t("img_key_hint"),
                )}
              </div>
            </div>
          </>
        )}
      </Card>

      {/* ---- keys + local models ---- */}
      <Card className="p-4">
        <SectionTitle>{t("hf_title")}</SectionTitle>
        {c.apiKeyField(
          t("key_hf"),
          s.hf_token_set,
          c.hfKey.value,
          c.hfKey.setValue,
          c.hfKey.cleared,
          c.hfKey.toggleClear,
          t("hf_hint"),
        )}
      </Card>

      <details className="group rounded-lg border border-edge bg-panel">
        <summary className="cursor-pointer select-none px-4 py-3 text-sm font-medium text-fg">
          {t("simple.models_manage")}
          <span className="ml-2 text-xs text-faint group-open:hidden">
            {t("simple.models_count", { n: c.allModels.length })}
          </span>
        </summary>
        <div className="border-t border-edge px-4 py-3">
          <ModelsTab models={c.allModels} machine={c.machine} />
        </div>
      </details>

      <div className="text-xs text-faint">{t("simple.advanced_hint")}</div>
    </div>
  );
}
