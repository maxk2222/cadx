import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { api, errMsg } from "../lib/api";
import { Btn, Card, SectionTitle, Spinner } from "./ui";

/** Settings → users: admin user management (create/disable/role/reset)
 *  plus the signed-in user's own password change. Admin-only surface —
 *  the backend 403s everything here for plain users anyway. */
export default function UsersTab() {
  const { t } = useTranslation("settings");
  const qc = useQueryClient();
  const users = useQuery({ queryKey: ["auth", "users"], queryFn: api.listUsers });
  const me = useQuery({ queryKey: ["auth", "me"], queryFn: api.me });
  const [err, setErr] = useState("");

  const invalidate = () => {
    void qc.invalidateQueries({ queryKey: ["auth", "users"] });
    void qc.invalidateQueries({ queryKey: ["auth", "me"] });
  };

  const patch = useMutation({
    mutationFn: ({ id, body }: { id: string; body: Parameters<typeof api.patchUser>[1] }) =>
      api.patchUser(id, body),
    onSuccess: () => {
      setErr("");
      invalidate();
    },
    onError: (e) => setErr(errMsg(e)),
  });

  // create form
  const [nu, setNu] = useState("");
  const [np, setNp] = useState("");
  const [nr, setNr] = useState("user");
  const create = useMutation({
    mutationFn: () => api.createUser(nu, np, nr),
    onSuccess: () => {
      setNu("");
      setNp("");
      setNr("user");
      setErr("");
      invalidate();
    },
    onError: (e) => setErr(errMsg(e)),
  });

  // own password
  const [oldPw, setOldPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [pwDone, setPwDone] = useState(false);
  const changePw = useMutation({
    mutationFn: () => api.changePassword(oldPw, newPw),
    onSuccess: () => {
      setOldPw("");
      setNewPw("");
      setPwDone(true);
      setErr("");
    },
    onError: (e) => {
      setPwDone(false);
      setErr(errMsg(e));
    },
  });

  const inputCls =
    "rounded-lg border border-edge bg-panel px-3 py-1.5 text-sm text-fg outline-none focus:border-brand-500";

  return (
    <div className="flex flex-col gap-4">
      <Card className="p-4">
        <SectionTitle>{t("users.title")}</SectionTitle>
        {users.isPending ? (
          <Spinner className="h-5 w-5 text-faint" />
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-faint">
                <th className="pb-2">{t("common:login.username")}</th>
                <th className="pb-2">{t("users.role")}</th>
                <th className="pb-2">{t("users.status")}</th>
                <th className="pb-2" />
              </tr>
            </thead>
            <tbody>
              {(users.data ?? []).map((u) => (
                <tr key={u.id} className="border-t border-edge/60">
                  <td className="py-2 text-fg">{u.username}</td>
                  <td className="py-2">
                    <select
                      className={inputCls}
                      value={u.role}
                      disabled={u.id === me.data?.id}
                      onChange={(e) =>
                        patch.mutate({ id: u.id, body: { role: e.target.value } })
                      }
                    >
                      <option value="user">{t("users.role_user")}</option>
                      <option value="admin">{t("users.role_admin")}</option>
                    </select>
                  </td>
                  <td className="py-2 text-muted">
                    {u.disabled ? t("users.disabled") : t("users.active")}
                  </td>
                  <td className="py-2 text-right">
                    {u.id !== me.data?.id && (
                      <Btn
                        size="sm"
                        variant={u.disabled ? "primary" : "danger"}
                        busy={patch.isPending}
                        onClick={() =>
                          patch.mutate({ id: u.id, body: { disabled: !u.disabled } })
                        }
                      >
                        {u.disabled ? t("users.enable") : t("users.disable")}
                      </Btn>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <div className="mt-4 border-t border-edge/60 pt-3">
          <div className="mb-2 text-sm font-medium text-fg">{t("users.create")}</div>
          <form
            className="flex flex-wrap items-end gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              create.mutate();
            }}
          >
            <input
              className={inputCls}
              placeholder={t("common:login.username")}
              value={nu}
              onChange={(e) => setNu(e.target.value)}
              required
            />
            <input
              className={inputCls}
              type="password"
              placeholder={t("users.new_password")}
              value={np}
              onChange={(e) => setNp(e.target.value)}
              minLength={8}
              required
            />
            <select className={inputCls} value={nr} onChange={(e) => setNr(e.target.value)}>
              <option value="user">{t("users.role_user")}</option>
              <option value="admin">{t("users.role_admin")}</option>
            </select>
            <Btn type="submit" busy={create.isPending}>
              {t("users.create_btn")}
            </Btn>
          </form>
        </div>
      </Card>

      <Card className="p-4">
        <SectionTitle>{t("users.change_password")}</SectionTitle>
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            changePw.mutate();
          }}
        >
          <input
            className={inputCls}
            type="password"
            placeholder={t("users.current_password")}
            value={oldPw}
            onChange={(e) => setOldPw(e.target.value)}
            autoComplete="current-password"
            required
          />
          <input
            className={inputCls}
            type="password"
            placeholder={t("users.new_password")}
            value={newPw}
            onChange={(e) => setNewPw(e.target.value)}
            autoComplete="new-password"
            minLength={8}
            required
          />
          <Btn type="submit" busy={changePw.isPending}>
            {t("users.change_btn")}
          </Btn>
          {pwDone && <span className="text-sm text-emerald-400">{t("users.changed")}</span>}
        </form>
      </Card>
      {err && <div className="text-sm text-red-400">{err}</div>}
    </div>
  );
}
