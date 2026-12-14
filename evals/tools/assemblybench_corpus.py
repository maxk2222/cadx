"""Convert AssemblyBench (MERL, Zenodo/HF) objects into guide-eval corpora.

Source: AssemblyWorld/assemblybench (HF parquet, extends Assemble-Them-All /
Fusion 360 Gallery lineage — MIT). 2,789 industrial assemblies, per-part
normalized OBJ meshes, 6-DoF poses per step, synthetic manual pages (224x224
diagram+arrow PNGs) plus multi-LOD step text.

For each chosen object this emits under ``evals/assets/abench/<obj>/``:

* ``<part_id>.glb`` — one file per part, meters->mm x1000 (AssemblyBench
  geometry is unitless-normalized; poses share the same frame, so the
  assembled state scales coherently), recentered on bbox centre.
* ``manual.pdf`` — a composed manual: title + Stueckliste page, then one
  page per step with the step text (manual text_lod_2) plus the step's
  diagram and arrow overlays. Documented adaptation: the source ships
  per-step PNG diagrams, not a continuous PDF.
* ``manifest.json`` — part list, per-step added parts, final-state poses.
* ``GROUND_TRUTH.md`` — assembly sequence + final pose summary.

Usage::

    python3 evals/tools/assemblybench_corpus.py /path/to/all-00000.parquet 281 122 274
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import trimesh
from PIL import Image, ImageDraw

_PAGE = (794, 1123)  # ~A4 @96dpi
_MM = 1000.0


def _quat_rot(q: list[float]) -> np.ndarray:
    tx, ty, tz, qw, qx, qy, qz = q
    n = qw * qw + qx * qx + qy * qy + qz * qz
    s = 2.0 / n
    wx, wy, wz = s * qw * qx, s * qw * qy, s * qw * qz
    xx, xy, xz = s * qx * qx, s * qx * qy, s * qx * qz
    yy, yz, zz = s * qy * qy, s * qy * qz, s * qz * qz
    return np.array(
        [
            [1 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1 - (xx + yy)],
        ]
    )


def _page_png(page: Image.Image) -> Image.Image:
    """Place a 224px manual PNG centred-upper on an A4-ish white page."""
    return page


def _render_pdf(out: Path, title: str, bom_rows: list[tuple[str, str]], steps: list[dict]) -> None:
    """Compose the manual with pymupdf — text as a REAL embedded text layer.

    The first version rasterised everything through PIL: zero extractable
    text, so the doc mission could only read pages visually. Real digitally
    produced manuals carry a text layer; the corpus must not silently test
    a scanned-document scenario it never declared."""
    import pymupdf

    doc = pymupdf.open()
    w, h = _PAGE

    def _text_page() -> "pymupdf.Page":
        page = doc.new_page(width=w, height=h)
        return page

    page = _text_page()
    page.insert_text((60, 60), title, fontsize=16)
    page.insert_text((60, 110), "Parts list / Stueckliste", fontsize=13)
    y = 150
    for pid, name in bom_rows:
        page.insert_text((80, y), f"{pid}  {name}", fontsize=11)
        y += 22

    for st in steps:
        page = _text_page()
        page.insert_text((60, 50), f"Step {st['step_id'] + 1}", fontsize=14)
        page.insert_text((60, 90), st["text"], fontsize=11)
        x = 120
        for png in st["images"]:
            rect = pymupdf.Rect(x, 180, x + 448, 180 + 448)
            page.insert_image(rect, stream=png)
            x += 470

    doc.save(out)
    doc.close()


def convert(row: dict, out_root: Path) -> dict:
    oid = row["object_id"]
    out = out_root / f"ab{oid}"
    out.mkdir(parents=True, exist_ok=True)

    poses = json.loads(row["poses"]) if isinstance(row["poses"], str) else row["poses"]
    manual = json.loads(row["manual"]) if isinstance(row["manual"], str) else row["manual"]
    parts = {p["part_id"]: p for p in row["parts"]}

    # per-part GLB (mm, recentered)
    manifest_parts = []
    for pid, p in parts.items():
        verts = np.asarray(p["vertices"], dtype=np.float64) * _MM
        faces = np.asarray(p["faces"], dtype=np.int64)
        m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        m.apply_translation(-(m.bounds[0] + m.bounds[1]) / 2)
        fname = f"{pid}.glb"
        m.export(out / fname)
        manifest_parts.append(
            {"part_id": pid, "name": p["name"], "file": fname,
             "instances": len(p.get("similar_parts") or [pid])}
        )

    # steps: text + representative pages (diagram/arrow of view 000)
    steps = []
    man_by_step = {e["step_idx"]: e for e in manual}
    for st in row["steps"]:
        sid = st["step_id"]
        imgs = [
            p["image"]["bytes"]
            for p in row["manual_pages"]
            if p["step_id"] == sid and p["view_id"] == "000"
        ]
        steps.append(
            {
                "step_id": sid,
                "text": (man_by_step.get(sid) or {}).get("text_lod_2") or "",
                "added_part_ids": st["added_part_ids"],
                "images": imgs,
            }
        )

    # final pose map
    last = poses["0"][str(max(int(k) for k in poses["0"]))]
    final = {pid: {"t": v[:3], "q": v[3:]} for pid, v in last.items()}

    _render_pdf(
        out / "manual.pdf",
        f"AssemblyBench object {oid}",
        [(p["part_id"], p["name"]) for p in manifest_parts],
        steps,
    )

    manifest = {
        "source": "AssemblyWorld/assemblybench (HF) — MERL AssemblyBench",
        "object_id": oid,
        "n_parts": row["parts_ct"],
        "n_steps": len(row["steps"]),
        "units": "normalized * 1000 -> mm",
        "parts": manifest_parts,
        "steps": [
            {"step_id": s["step_id"], "text": s["text"], "added": s["added_part_ids"]}
            for s in steps
        ],
        "final_poses": final,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    gt = [f"# Ground truth — abench_{oid}", "", f"Source: {manifest['source']},",
          f"object {oid}. {row['parts_ct']} parts, {len(steps)} steps.", "",
          "## Steps"]
    for s in steps:
        gt.append(f"{s['step_id'] + 1}. {s['text']} — adds {s['added_part_ids']}")
    gt += ["", "## Final poses (normalized units; see manifest.json for t/q)",
           json.dumps({k: [round(x, 4) for x in v["t"]] for k, v in final.items()}, indent=1)]
    (out / "GROUND_TRUTH.md").write_text("\n".join(gt) + "\n")
    return manifest


def main(parquet_path: str, out_root: str, ids: list[str]) -> None:
    t = pq.read_table(parquet_path)
    rows = {r["object_id"]: r for r in t.to_pylist()}
    for oid in ids:
        row = rows.get(oid)
        if row is None:
            print(f"!! object {oid} not in shard")
            continue
        m = convert(row, Path(out_root))
        print(f"ab{oid}: parts={m['n_parts']} steps={m['n_steps']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
