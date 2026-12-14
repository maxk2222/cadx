import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { BookOpenCheck, Glasses, Trash2 } from "lucide-react";
import { Btn, Card, ConfirmModal, EmptyState, PageShell, Spinner } from "../components/ui";
import { api, errMsg } from "../lib/api";
import { useTitle } from "../lib/useTitle";

/** AR guide store — everything the glasses can pull plus web-published
 *  guides in one list. This is the visibility answer to "glasses update
 *  guides on web backend": a CAS push from the headset shows up here with
 *  its bumped version, indistinguishable from a web edit. Management only
 *  (list/delete) — placement editing stays out of scope by plan. */
export default function GuidesPage() {
  const { t } = useTranslation("guides");
  const qc = useQueryClient();
  useTitle(t("title"));
  const guides = useQuery({ queryKey: ["instructions"], queryFn: api.listInstructions });
  const me = useQuery({ queryKey: ["auth", "me"], queryFn: api.me, retry: false });
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [err, setErr] = useState("");

  const del = useMutation({
    mutationFn: (guideId: string) => api.deleteInstruction(guideId),
    onSuccess: () => {
      setConfirmId(null);
      setErr("");
      void qc.invalidateQueries({ queryKey: ["instructions"] });
    },
    onError: (e) => setErr(errMsg(e)),
  });

  const isAdmin = !me.data || me.data.role === "admin";
  const rows = [...(guides.data ?? [])].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));

  return (
    <PageShell
      title={
        <span className="flex items-center gap-2">
          <BookOpenCheck className="h-5 w-5 text-brand-400" /> {t("title")}
        </span>
      }
      subtitle={t("subtitle")}
    >

      {guides.isPending ? (
        <div className="flex justify-center py-12">
          <Spinner className="h-6 w-6 text-faint" />
        </div>
      ) : rows.length === 0 ? (
        <EmptyState
          title={t("empty_title")}
          hint={t("empty_hint")}
        />
      ) : (
        <Card className="overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-edge text-left text-xs text-faint">
                <th className="px-4 py-2.5">{t("col_title")}</th>
                <th className="px-4 py-2.5">{t("col_version")}</th>
                <th className="px-4 py-2.5">{t("col_steps")}</th>
                <th className="px-4 py-2.5">{t("col_updated")}</th>
                <th className="px-4 py-2.5">{t("col_ar")}</th>
                {isAdmin && <th className="px-4 py-2.5" />}
              </tr>
            </thead>
            <tbody>
              {rows.map((g) => (
                <tr key={g.guideId} className="border-t border-edge/60">
                  <td className="px-4 py-2.5 text-fg">{g.title}</td>
                  <td className="px-4 py-2.5 text-muted">v{g.version}</td>
                  <td className="px-4 py-2.5 text-muted">{g.steps?.length ?? 0}</td>
                  <td className="px-4 py-2.5 text-muted">
                    {new Date(g.updatedAt).toLocaleString()}
                  </td>
                  <td className="px-4 py-2.5">
                    {g.arVisible ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-950/60 px-2 py-0.5 text-xs text-emerald-300">
                        <Glasses className="h-3 w-3" /> {t("ar_visible")}
                      </span>
                    ) : (
                      <span className="rounded-full bg-panel px-2 py-0.5 text-xs text-faint">
                        {t("ar_hidden")}
                      </span>
                    )}
                  </td>
                  {isAdmin && (
                    <td className="px-4 py-2.5 text-right">
                      <Btn size="sm" variant="ghost" onClick={() => setConfirmId(g.guideId)}>
                        <Trash2 className="h-3.5 w-3.5" />
                      </Btn>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      {err && <div className="mt-3 text-sm text-red-400">{err}</div>}

      <ConfirmModal
        open={confirmId != null}
        title={t("delete_title")}
        body={t("delete_body", { title: rows.find((g) => g.guideId === confirmId)?.title })}
        confirmLabel={t("delete_confirm")}
        busy={del.isPending}
        onConfirm={() => confirmId && del.mutate(confirmId)}
        onClose={() => setConfirmId(null)}
      />
    </PageShell>
  );
}
