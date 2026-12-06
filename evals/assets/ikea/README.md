# IKEA external eval corpus

External-validity corpus for the guide-pipeline evals — real third-party
assembly manuals instead of our own demonstrator.

## Provenance

All assets derive from **IKEA3DassemblyDataset**
(github.com/IKEA/IKEA3DassemblyDataset, Inter IKEA Systems B.V., released for
research use): real IKEA manual PDFs + final-assembly-state GLBs.

Used products: LACK 30449908 (1-sheet manual), BEKVAM 30178884,
DALFRED 60155602, EKET 70332124. BEKVAM 40463852 and EKET 00333947
(35 part types / 105 instances) are converted but not wired into suite
cases — available as optional stress cases.

## Regenerating the binaries

`*.glb` and `manual.pdf` are gitignored (size). Recreate them:

    git clone https://github.com/IKEA/IKEA3DassemblyDataset /tmp/ikea3d
    python3 evals/tools/ikea_corpus.py /tmp/ikea3d/Dataset evals/assets/ikea

The converter splits each product GLB into one file per part *type*
(stem-normalised names, sub-chunks merged, instanced copies deduped),
scales m->mm, recentres parts, copies the manual PDF and writes
`manifest.json` (parts, real instance counts from scene-graph transforms,
uninstanced variant chunks). `GROUND_TRUTH.md` files are hand-written
against the manuals and tracked.
