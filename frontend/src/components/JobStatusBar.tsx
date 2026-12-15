import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Loader2, CheckCircle2, XCircle, Hourglass } from "lucide-react";
import { api, errMsg } from "../lib/api";
import { useToast } from "./ui";
import { estimateJobEta, formatDuration } from "../lib/jobEta";
import { stepLabel } from "../lib/steps";
import type { JobStream } from "../lib/useJobEvents";

/** Basic-mode replacement for the full agent-activity surface (JobLog +
 *  iteration chips + trace). One honest glance: how far along, how long
 *  already, roughly how long to go, what it is doing right now — in the
 *  user's language, with zero pipeline internals. The estimate follows the
 *  honesty contract in lib/jobEta: below the confidence floor it says so
 *  instead of inventing a number.
 *
 *  Questions are NOT agent noise — they are the job asking the user — so
 *  waiting_for_input still renders a compact answer form; everything else
 *  about the pipeline stays hidden. */
export default function JobStatusBar({
  stream,
  onSelectJob,
  onDone,
}: {
  stream: JobStream;
  /** answering spawns a resume job — the parent re-points the stream at it */
  onSelectJob?: (id: string) => void;
  onDone?: () => void;
}) {
  const { t } = useTranslation("jobs");
  const toast = useToast();
  const { job, progress, answers, setAnswers, setJob } = stream;
  // ticking clock for the elapsed display — 1s while mounted; browsers
  // throttle background tabs themselves
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    const iv = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(iv);
  }, []);

  const [submitting, setSubmitting] = useState(false);

  const eta = useMemo(
    () =>
      estimateJobEta(progress, job?.started_at ?? null, nowMs, {
        iteration: job?.iteration,
        maxIterations: stream.live?.max_iterations ?? null,
      }),
    [progress, job?.started_at, job?.iteration, stream.live?.max_iterations, nowMs],
  );

  if (!job) return null;
  const status = job.status;
  const active = status === "running" || status === "queued";
  const waiting = status === "waiting_for_input" && (job.questions?.length ?? 0) > 0;
  const failed = status === "failed" || status === "cancelled";
  const done = status === "succeeded" || status === "needs_review";
  const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));

  const submitAnswers = (useDefaults: boolean) => {
    if (!job.questions || submitting) return;
    setSubmitting(true);
    api
      .answerJob(
        job.id,
        job.questions.map((q, i) => ({
          answer: (useDefaults ? "" : answers[i]) || q.default_assumption || "use the default",
        })),
      )
      .then((r) => {
        setSubmitting(false);
        setJob(null);
        onSelectJob?.(r.job_id);
        onDone?.();
      })
      .catch((e) => {
        setSubmitting(false);
        toast(errMsg(e), "error");
      });
  };

  return (
    <div className="rounded-xl border border-edge2 bg-panel2/70 p-4" data-testid="job-statusbar">
      {/* status line */}
      <div className="mb-2 flex items-center gap-2 text-sm font-medium text-fg">
        {active && <Loader2 className="h-4 w-4 animate-spin text-accent" />}
        {waiting && <Hourglass className="h-4 w-4 text-amber-400" />}
        {done && <CheckCircle2 className="h-4 w-4 text-emerald-400" />}
        {failed && <XCircle className="h-4 w-4 text-red-400" />}
        <span>
          {active && job.step
            ? stepLabel(job.step)
            : waiting
              ? t("needs_answers")
              : done
                ? t("statusbar_done")
                : failed
                  ? t("statusbar_failed")
                  : t("queued")}
          {active && !job.step && t("starting")}
        </span>
      </div>

      {/* progress bar — only meaningful while active */}
      {active && (
        <>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-edge2/60">
            <div
              className="h-full rounded-full bg-accent transition-[width] duration-700 ease-out"
              style={{ width: `${Math.max(3, pct)}%` }}
            />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-xs text-fg2">
            <span>{pct}%</span>
            {eta && (
              <span>
                {t("log_elapsed")} {formatDuration(eta.elapsedS)}
              </span>
            )}
            {eta && eta.remainingS != null && (
              <span title={t("log_eta_hint")}>{t("log_eta", { t: formatDuration(eta.remainingS) })}</span>
            )}
            {eta && eta.remainingS == null && status === "running" && (
              <span className="text-fg3">{t("statusbar_eta_pending")}</span>
            )}
            {status === "queued" && job.queue_position != null && (
              <span>{t("statusbar_queue_pos", { n: job.queue_position + 1 })}</span>
            )}
          </div>
        </>
      )}

      {/* questions — interaction, not noise: compact answer form */}
      {waiting && job.questions && (
        <div className="mt-1 flex flex-col gap-3">
          {job.questions.map((q, i) => (
            <div key={i}>
              <div className="text-sm text-fg">{q.question}</div>
              {q.default_assumption && (
                <div className="text-xs text-fg3">{q.default_assumption}</div>
              )}
              <textarea
                className="mt-1 w-full rounded-md border border-edge2 bg-panel px-2 py-1 text-sm text-fg"
                rows={2}
                value={answers[i] ?? ""}
                placeholder={q.default_assumption}
                onChange={(e) =>
                  setAnswers((prev) => {
                    const next = [...prev];
                    next[i] = e.target.value;
                    return next;
                  })
                }
              />
            </div>
          ))}
          <div className="flex gap-2">
            <button
              className="rounded-md bg-accent px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50"
              disabled={submitting}
              onClick={() => submitAnswers(false)}
            >
              {t("log_submit")}
            </button>
            <button
              className="rounded-md border border-edge2 px-3 py-1.5 text-sm text-fg2 disabled:opacity-50"
              disabled={submitting}
              onClick={() => submitAnswers(true)}
            >
              {t("log_use_defaults")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
