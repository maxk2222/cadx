"""Export guide-corpus metrics for the paper — per-run gate matrix,
per-mission LLM usage, wall-clock, scores.

Reads ``evals/results/<case>/<ts>_<label>/stages/guide.json`` trees and
emits a markdown table + a json dump per label.

Usage::

    python3 evals/tools/guide_corpus_metrics.py /path/to/evals/results paperv1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MISSIONS = ["guide_doc", "guide_steps", "guide_parts",
            "guide_assembly", "guide_review", "guide_annotate"]


def load_runs(root: Path, label: str) -> list[dict]:
    runs = []
    for f in sorted(root.glob(f"*/*{label}*/stages/guide.json")):
        j = json.loads(f.read_text())
        j["_case"] = f.parent.parent.parent.name
        j["_run"] = f.parent.parent.name
        runs.append(j)
    return runs


def render(runs: list[dict], label: str) -> str:
    out = [f"# guide corpus — label `{label}` ({len(runs)} runs)", ""]
    out.append("| case | run | status | wall_s | score | placed | gates pass/fail/inc |")
    out.append("|---|---|---|---|---|---|---|")
    for j in runs:
        m = j.get("metrics") or {}
        gates = j.get("gates") or []
        npass = sum(1 for g in gates if g.get("ok") is True)
        nfail = sum(1 for g in gates if g.get("ok") is False)
        ninc = sum(1 for g in gates if g.get("ok") is None)
        out.append(
            f"| {j['_case']} | {j['_run'].rsplit('_', 1)[-1] if '_r' in j['_run'] else 'r1'} "
            f"| {j.get('status','?')} "
            f"| {j.get('wall_s', 0):.0f} | {m.get('score')} "
            f"| {m.get('guide_placed', '')} | {npass}/{nfail}/{ninc} |"
        )
    out += ["", "## per-mission LLM usage (sums over runs)", "",
            "| mission | calls | prompt_tok | completion_tok | latency_s |",
            "|---|---|---|---|---|"]
    for mis in MISSIONS:
        calls = pt = ct = lat = 0
        for j in runs:
            s = ((j.get("metrics") or {}).get("step_stats") or {}).get(mis) or {}
            calls += s.get("calls", 0)
            pt += s.get("prompt_tokens", 0)
            ct += s.get("completion_tokens", 0)
            lat += s.get("latency_ms", 0)
        if calls:
            out.append(f"| {mis} | {calls} | {pt} | {ct} | {lat/1000:.1f} |")
    return "\n".join(out) + "\n"


def main(root: str, label: str) -> None:
    runs = load_runs(Path(root), label)
    print(render(runs, label))
    (Path(root) / f"guide_corpus_{label}.json").write_text(
        json.dumps(runs, indent=1, default=str))
    print(f"\njson -> {root}/guide_corpus_{label}.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
