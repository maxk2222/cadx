"""Convert IKEA3DassemblyDataset products into guide-eval corpora.

Source: github.com/IKEA/IKEA3DassemblyDataset — real IKEA manual PDFs plus a
final-assembly-state GLB per product. The GLB carries every customer-facing
part as a named node; parts are split across several geometry chunks whose
names share a stem (e.g. ``LEFT SIDE ASSEMBLY_73129`` and
``LEFT SIDE ASSEMBLY_73129_73131`` both belong to the left side panel).

For each product this emits, under ``evals/assets/ikea/<slug>/``:

* ``<part>.glb`` — one file per *part type*, merged across its geometry
  chunks, converted m -> mm (dataset geometry is authored in metres),
  recentered on its own bbox centre so files land near the origin like our
  other eval assets.
* ``manual.pdf`` — the original IKEA assembly PDF.
* ``manifest.json`` — stem -> {file, instance_count, source geometries},
  plus page/step hints extracted from the PDF for ground-truth writing.

Usage::

    python3 evals/tools/ikea_corpus.py /path/to/IKEA3DassemblyDataset/Dataset
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import trimesh

_STEM_RE = re.compile(r"(_[0-9a-fA-F]+)+$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _stem(name: str) -> str:
    """Part-type stem: strip all trailing ``_<alnum>`` segments."""
    return _STEM_RE.sub("", name).strip() or name


def _slug(name: str) -> str:
    return _SLUG_RE.sub("_", name.lower()).strip("_") or "part"


def _page_count(pdf: Path) -> int | None:
    try:
        import pypdf

        return len(pypdf.PdfReader(str(pdf)).pages)
    except Exception:
        return None


def convert_product(product_dir: Path, out_root: Path) -> dict | None:
    glbs = list(product_dir.glob("glTF_glb/*.glb"))
    pdfs = list(product_dir.glob("pdf_documentation/*.pdf"))
    if not glbs or not pdfs:
        return None
    # "<NAME>_<article>_<dims>" -> "<name>-<article>" (article disambiguates
    # e.g. the two BEKVÄM variants and the two EKET cabinets)
    bits = product_dir.name.split("_")
    slug = _slug(bits[0]) + "_" + _slug(bits[1]) if len(bits) > 1 else _slug(bits[0])
    out_dir = out_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = trimesh.load(str(glbs[0]))
    # instance counts: chunks of one physical instance share the node world
    # transform, distinct instances sit at distinct translations. Only
    # node-referenced geometry is exported — the source files also carry
    # orphaned variant chunks never used by the final assembly.
    inst_keys: dict[str, set[str]] = {}
    used_geoms: set[str] = set()
    for node_name in scene.graph.nodes_geometry:
        try:
            matrix, geom_name = scene.graph[node_name]
        except Exception:
            continue
        t = matrix[:3, 3]
        inst_keys.setdefault(_stem(geom_name), set()).add(tuple(t.round(4)))
        used_geoms.add(geom_name)
    groups: dict[str, list[trimesh.Trimesh]] = {}
    orphans: list[str] = []
    for geom_name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh) or not len(geom.vertices):
            continue
        if geom_name not in used_geoms:
            orphans.append(geom_name)
            continue
        groups.setdefault(_stem(geom_name), []).append(geom)

    parts = []
    for stem, geoms in sorted(groups.items()):
        # dedupe instanced copies: ``105215_01..08`` are eight copies of the
        # same screw referenced by eight nodes — one part file needs ONE
        # screw. Copies carry tessellation noise (vert counts differ ~0.1%),
        # so cluster by shape signature instead of exact vertex equality.
        # Sub-chunks of one part (differing geometry) still merge.
        unique: list[trimesh.Trimesh] = []
        sigs: list[tuple[int, list[float], list[float]]] = []
        for g in geoms:
            ext = (g.bounding_box.extents * 1000).round(0).tolist()
            cen = (g.bounding_box.centroid * 1000).round(0).tolist()
            nv = len(g.vertices)
            if any(
                abs(nv - v) <= max(5, v * 0.02) and ext == e and cen == c
                for v, e, c in sigs
            ):
                continue
            sigs.append((nv, ext, cen))
            unique.append(g)
        merged = trimesh.util.concatenate(unique)
        merged.apply_scale(1000.0)  # m -> mm
        merged.apply_translation(-merged.bounding_box.centroid)
        fname = f"{_slug(stem)}.glb"
        merged.export(str(out_dir / fname))
        parts.append(
            {
                "stem": stem,
                "file": f"evals/assets/ikea/{slug}/{fname}",
                "vertices": int(len(merged.vertices)),
                "instances": len(inst_keys.get(stem, ())),
                "size_mm": [round(v, 1) for v in (merged.bounds[1] - merged.bounds[0])],
            }
        )

    pdf_out = out_dir / "manual.pdf"
    shutil.copy2(pdfs[0], pdf_out)
    manifest = {
        "product": product_dir.name,
        "source_pdf": pdfs[0].name,
        "pdf_pages": _page_count(pdf_out),
        "parts": parts,
        "uninstanced_geometries": orphans,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(dataset_dir: str, out_root: str) -> None:
    out = Path(out_root)
    for product in sorted(Path(dataset_dir).iterdir()):
        if not product.is_dir():
            continue
        m = convert_product(product, out)
        if m:
            nparts = len(m["parts"])
            ninst = sum(p["instances"] for p in m["parts"])
            print(f"{m['product']:36s} parts={nparts} instances={ninst} pdf_pages={m['pdf_pages']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "evals/assets/ikea")
