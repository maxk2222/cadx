"""Shared guide-step text rewrite — the audience/language variant pass.

Extracted from ``api/routers/guide.py::rewrite_guide`` so the REST
endpoint (post-hoc variants) and the guide runner (spawn-time
``state.audience`` rewrite before emit) share ONE implementation — the
variant contract (``_original`` snapshot, ``<audience>:<language>`` key,
apply-to-canonical-steps) must not diverge.

Coverage: EVERY user-facing text — step title/text/display_text,
safety_hint, sub-step texts, annotation placard texts and arrow labels,
the guide title and the localized "Teile:"-style parts label. The
``_original`` snapshot (first rewrite only) preserves all of them so the
variant picker can return to the untranslated guide.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from kiara.agent.context import read_prompt
from kiara.guide.state import GuideState
from kiara.logging import get_logger

log = get_logger(__name__)


class _RewriteStep(BaseModel):
    number: int
    title: str = ""
    text: str
    display_text: str
    safety_hint: str = ""
    sub_texts: list[str] = Field(default_factory=list)


class _RewriteAnn(BaseModel):
    index: int
    text: str = ""
    label: str = ""


class _RewriteOut(BaseModel):
    title: str = ""
    parts_label: str = ""
    steps: list[_RewriteStep]
    annotations: list[_RewriteAnn] = Field(default_factory=list)


def _step_row(s: Any) -> dict[str, Any]:
    return {
        "number": s.number,
        "title": s.title,
        "text": s.text,
        "display_text": s.display_text,
        "safety_hint": s.safety_hint,
        "sub_texts": [ss.text for ss in s.sub_steps],
    }


def _extras_snapshot(state: GuideState, title: str) -> dict[str, Any]:
    return {
        "title": title,
        "parts_label": state.parts_label,
        "annotations": [
            {"index": i, "text": str(a.get("text", "")), "label": str(a.get("label", ""))}
            for i, a in enumerate(state.annotations)
        ],
    }


def apply_variant_payload(state: GuideState, key: str) -> int:
    """Apply a stored variant (steps + extras) to the canonical state —
    shared by the REST variant route and tests. Returns rows applied."""
    rows = state.variants.get(key) or []
    by_no = {int(r["number"]): r for r in rows}
    applied = 0
    for s in state.steps:
        r = by_no.get(s.number)
        if r is None:
            continue
        s.title = str(r.get("title") or s.title)
        s.text = str(r.get("text") or s.text)
        s.display_text = str(r.get("display_text") or s.display_text)
        if "safety_hint" in r:
            s.safety_hint = str(r.get("safety_hint") or "")
        sub_texts = r.get("sub_texts")
        if isinstance(sub_texts, list):
            for ss, t in zip(s.sub_steps, sub_texts, strict=False):
                ss.text = str(t or ss.text)
        applied += 1
    extras = state.variant_extras.get(key) or {}
    if "title" in extras:
        state.title = str(extras.get("title") or "")
    if "parts_label" in extras:
        state.parts_label = str(extras.get("parts_label") or "")
    for ra in extras.get("annotations") or []:
        idx = int(ra.get("index", -1))
        if 0 <= idx < len(state.annotations):
            ann = state.annotations[idx]
            if "text" in ra:
                ann["text"] = str(ra.get("text") or "")
            if "label" in ra:
                ann["label"] = str(ra.get("label") or "")
    return applied


def _resolve_title(state: GuideState) -> str:
    if str(state.title or "").strip():
        return str(state.title).strip()
    if state.document is not None and state.document.pdf_path:
        return state.document.pdf_path.rsplit("/", 1)[-1].replace(".pdf", "")
    return ""


async def apply_rewrite(
    state: GuideState,
    *,
    audience: str,
    language: str,
    llm: Any,
) -> dict[str, Any]:
    """Rewrite ``state.steps`` for an audience/language, store the variant
    and apply it to the canonical steps.

    Returns ``{"applied": int, "key": "<audience>:<language>"}``. Raises
    on LLM/parse failure — callers decide whether that is a 502 (REST) or
    a shippable warning (runner pre-emit). Does NOT save the state or
    regenerate unity_guide.json — both callers persist right after.
    """
    cur_title = _resolve_title(state)
    payload = {
        "title": cur_title,
        "parts_label": state.parts_label or "",
        "steps": [_step_row(s) for s in state.steps],
        "annotations": [
            {"index": i, "text": str(a.get("text", "")), "label": str(a.get("label", ""))}
            for i, a in enumerate(state.annotations)
        ],
    }
    prompt = (
        read_prompt("guide_rewrite.md")
        .replace("{audience}", audience)
        .replace("{language}", language.strip() or "original")
    )
    res = await llm.chat(
        "code",
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        json_schema=_RewriteOut,
    )
    out = (
        _RewriteOut.model_validate(res.parsed)
        if res.parsed is not None
        else _RewriteOut.model_validate_json(res.text)
    )

    # snapshot the pre-rewrite text once — the variant picker must be
    # able to return to the untranslated original (steps AND the
    # non-step fields: title, parts label, annotation texts)
    if "_original" not in state.variants:
        state.variants["_original"] = [_step_row(s) for s in state.steps]
        state.variant_extras["_original"] = _extras_snapshot(state, cur_title)
    applied, variant_rows = _apply_rewrite_out(state, out)
    key = f"{audience}:{(language.strip() or 'original').lower()}"
    state.variants[key] = variant_rows
    state.variant_extras[key] = _extras_snapshot(state, state.title or cur_title)
    return {"applied": applied, "key": key}


def _apply_rewrite_out(state: GuideState, out: _RewriteOut) -> tuple[int, list[dict[str, Any]]]:
    """Mutate canonical state from a parsed rewrite response — returns
    (steps applied, variant rows for storage)."""
    by_no = {s.number: s for s in out.steps}
    applied = 0
    variant_rows: list[dict] = []
    for s in state.steps:
        r = by_no.get(s.number)
        if r is None:
            continue
        if r.title.strip():
            s.title = r.title.strip()
        if r.text.strip():
            s.text = r.text.strip()
        if r.display_text.strip():
            s.display_text = r.display_text.strip()
        if r.safety_hint.strip():
            s.safety_hint = r.safety_hint.strip()
        for ss, t in zip(s.sub_steps, r.sub_texts, strict=False):
            if str(t).strip():
                ss.text = str(t).strip()
        variant_rows.append(_step_row(s))
        applied += 1
    for ra in out.annotations:
        if 0 <= ra.index < len(state.annotations):
            ann = state.annotations[ra.index]
            if ra.text.strip() and ann.get("kind") == "text":
                ann["text"] = ra.text.strip()
            if ra.label.strip() and ann.get("kind") == "arrow":
                ann["label"] = ra.label.strip()
    if out.title.strip():
        state.title = out.title.strip()
    if out.parts_label.strip():
        state.parts_label = out.parts_label.strip()
    return applied, variant_rows
