"""Re-compose AssemblyBench manuals with a real embedded text layer.

The first corpus generation rasterised pages through PIL — zero extractable
text, silently turning the corpus into a scanned-document scenario. Real
digitally produced manuals carry a text layer. This migration crops the
step diagrams out of the rasterised pages (they were pasted at fixed
coordinates: y=180, 448x448, x advancing 120/590/…) and re-typesets title,
parts list and step text with pymupdf.

Usage: python3 evals/tools/abench_manual_textlayer.py evals/assets/abench
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pymupdf
from PIL import Image

_PAGE = (794, 1123)
_DIAGRAM_Y = 180
_DIAGRAM_SIZE = 448
_DIAGRAM_XS = (120, 590)


def migrate(case_dir: Path) -> dict:
    pdf_path = case_dir / "manual.pdf"
    manifest = json.loads((case_dir / "manifest.json").read_text())

    old = pymupdf.open(pdf_path)
    # crop the diagrams out of each rasterised step page (page 0 is the
    # title/BOM page and carries no diagrams)
    step_images: dict[int, list[bytes]] = {}
    for pno in range(1, len(old)):
        pix = old[pno].get_pixmap(dpi=96)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        tiles: list[bytes] = []
        for x in _DIAGRAM_XS:
            if x + _DIAGRAM_SIZE > img.width:
                continue
            crop = img.crop((x, _DIAGRAM_Y, x + _DIAGRAM_SIZE, _DIAGRAM_Y + _DIAGRAM_SIZE))
            # a fully white tile means no diagram was pasted at this slot
            if max(crop.getextrema()[0][1], 1) and min(crop.getextrema()[0][0], 255) < 250:
                buf = io.BytesIO()
                crop.save(buf, "PNG")
                tiles.append(buf.getvalue())
        step_images[pno - 1] = tiles
    old.close()

    doc = pymupdf.open()
    w, h = _PAGE
    page = doc.new_page(width=w, height=h)
    page.insert_text((60, 60), f"AssemblyBench object {manifest['object_id']}", fontsize=16)
    page.insert_text((60, 110), "Parts list / Stueckliste", fontsize=13)
    y = 150
    for p in manifest["parts"]:
        page.insert_text((80, y), f"{p['part_id']}  {p['name']}", fontsize=11)
        y += 22

    for st in manifest["steps"]:
        page = doc.new_page(width=w, height=h)
        page.insert_text((60, 50), f"Step {st['step_id'] + 1}", fontsize=14)
        # long step texts wrap crudely at ~95 chars — the line-ascii of the
        # original layout, close enough for a parts-list-style manual
        text = st["text"]
        lines = [text[i : i + 95] for i in range(0, len(text), 95)] or [""]
        for li, line in enumerate(lines[:3]):
            page.insert_text((60, 90 + li * 16), line, fontsize=11)
        for x, tile in zip(_DIAGRAM_XS, step_images.get(st["step_id"], []), strict=False):
            rect = pymupdf.Rect(x, 220, x + _DIAGRAM_SIZE, 220 + _DIAGRAM_SIZE)
            page.insert_image(rect, stream=tile)

    doc.save(pdf_path, deflate=True)
    doc.close()
    chars = sum(len(p.get_text()) for p in pymupdf.open(pdf_path))
    return {"case": case_dir.name, "text_chars": chars, "steps": len(manifest["steps"])}


def main(root: str) -> None:
    for case in sorted(Path(root).glob("ab*/manifest.json")):
        print(migrate(case.parent))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "evals/assets/abench")
