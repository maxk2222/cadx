# KIARA/cadx — Paper Skeleton (Arbeitsstand, Platzhalter mit [EVAL])

Arbeitstitel: **"LLMs Propose, Solvers Dispose: Verified Neuro-Symbolic
Authoring of Assembly Guides"**
Venue: ISMAR (Systems Track) · JMS als Journal-Option

## 1. Introduction
- Problem: implizites Montagewissen in Ausbildung/Dienstleistung; Lehrende
  können heute keine maschinenlesbaren, geometrisch korrekten AR-Anleitungen
  ohne CAD-/Authoring-Experten erzeugen
- Gap: LLM-Pipelines (TUM-RAG, Yan IMRA'25, Lin ARAIAG/JMS'25) erzeugen
  plausible Szenen, verifizieren Geometrie aber nie deterministisch
- Claim: Vermittlungsschicht — LLM liest/wählt/annotiert, Solver entscheidet;
  harte Gates statt LLM-Judgement ("honest failure > plausible guess")
- Contributions: (C1) Missions-Architektur mit Verifikationskontrakten,
  (C2) Missing-Part-Bootstrap (verifiziert generierte CAD), (C3) Lifecycle
  Authoring→Governance→Device, (D) Korpus + deterministische Gates-Eval,
  (E) Deployment-Case SHK (Wärmepumpe, Azubis)

## 2. Related Work (Tabelle ~50 Refs — aus Plan §2)

**Vergleichstabelle (drop-in):**

| System | Manual-Intake | Geom.-Verifizierung | Fehlende CAD | Lifecycle | Eval-Methode | Lokal |
|---|---|---|---|---|---|---|
| TUM-RAG (2025/26) | PDF→RAG→AR-Tablet | ✗ (LLM-Platzierung) | ✗ | Intake+Delivery | User-Study (Siemens) | ✗ |
| Yan IMRA'25 | Text→JSON-Szenendoc | ✗ (Szene-Deklaration) | ✗ | Authoring | LLM-Judge/Qualitativ | ✗ |
| Lin ARAIAG/JMS'25 | Punktwolken-Video-Demo | partial (Registrierung) | ✗ (Demo nötig) | Delivery | Demo-Videos | ✗ |
| Vuforia/VKS (industrie) | manuell/CAD-Import | n/a (kein LLM) | ✗ | voller Stack | kommerziell | ✗ SaaS |
| **cadx (ours)** | **PDF→Struktur-Extraktion** | **✓ Solver-Gates + Physik-Audit** | **✓ verifizierte Codegen** | **Intake→Governance→Device** | **deterministische Gates + Varianz** | **✓ air-gap** |

Positionierungs-Satz: "Alle LLM→AR-Pipelines vertrauen dem Modell bei
Geometrie; cadx ist nach unserem Kenntnisstand das erste System, das
LLM-Vorschläge durch deterministische physische Gates bindet — die
Evaluation nutzt dieselben Gates statt eines Judges."
- LLM/AR-Pipelines: TUM-RAG, Yan IMRA'25, Lin ARAIAG/JMS'25 → Spalte
  "geometric verification": ✗/partial/✗ → Positionierung
- Neuro-symbolic / verify-before-commit: GCA, IoT-Brain (Paradigma-Anker)
- Manual-Verständnis: IKEA-Manual (NeurIPS), AssemblyBench (MERL), Manuals2Graph
- Didaktik: CLT (Sweller), Tacit Knowledge (Polanyi/Nonaka), ECIS-AR-Field
  ("AR als Prequel zum Instruktor")
- Eigene Linie: VRST-2026-Demo (KIARA) — Self-Abgrenzung explizit

## 3. System Overview (Fig. 1: Pipeline-Missions-Graph)
Missionen: `guide_doc → guide_steps → guide_parts → guide_assembly
→ guide_review (≤3 reopens) → guide_annotate → emit (unity_guide.json)`
Jede Mission: LLM-Tool-Loop mit begrenztem Werkzeug-Set; Output ist
strukturiertes Artefakt mit Gates, kein Freitext.

## 4. Verification Contracts (Kern)
Kontraktstellen C1..C6, jede mit Formel + Code-Referenz:

**C4.1 Port-Mate-Gate** (`guide/tolerances.py`, `solver.py`):
```
seated(p,q) ⟺ gap(p,q) < 0.05 mm          (GAP_GATE_MM — sub-print-accuracy)
            ∧ dot(n_p, n_q) ≤ −0.999      (NORMAL_DOT_GATE — antiparallel ~2.6°)
interface score = 0.5 (male↔female) | 0.2 (socket↔socket) | 0.1 base
fit: radial margin ≤2mm = socket fit, ≥10mm = pass-through (COLLAR band)
opening rejection: r_host > 1.85·r_plug ∨ +12mm → aperture, no grip
bore depth ≥400mm probe-saturated → through-hole, never grips
```
**C4.2 Candidate space** (`solver.py:1080`): LLM sieht NUR solver-erzeugte
Kandidaten mit `geometry_ok`-Flag; `buried_frac>0.45`/`swallow>0.6`
prerejected (BURIAL_FRAC_GATE/SWALLOW_FRAC_GATE). LLM wählt Index,
commit via `place_instance` → Solver re-verifiziert (defense in depth).

**C4.3 Plan-Lint** (`planlint.py`): deklarierte Referenzen vs. erkannte
Stückliste; Coverage-Kontrakt: fuzzy Bindings müssen per `alias_part`
deklariert werden — außer signatur-konsistente Singletons
(Kategorie + dn/l + Endtypen-Multiset pro Quelle ⇒ auto-cover, 58a7081d).
Quantity: `demand(pid) ≤ registered qty`, sonst Blocker. Misbind-
Diskriminierung: 'Muffe auf Muffe'↛elbow_socket_spigot (per-Source-
Endtypen-Multiset).

**C4.4 Physics-Audit** (`preassembly.py`, `guide_runner.py`):
buried_instances / disconnected_instances / cavity-routing
(ROUTED_INSIDE_FRAC 0.35, ray-parity auf Subsample 400 Verts —
funktioniert auch auf offenen Schalen). Post-hoc: gap ≤20×gate (∪30mm),
ndot ≤−0.95 (POSTHOC_*).

**C4.5 Review-Repair-Loop**: bis `guide_review_max_iter=3` reopens,
fail-fast wenn Kontrakt unerfüllbar — honest failure als Feature.

**C4.6 Missing-Part-Bootstrap**: detected-not-shipped → codegen-Mission
→ verify_spec PASS-Gate → registriertes Part; kein generiertes Teil
ohne deterministische Verifikation.

**LLM surface contract**: "LLMs propose (doc/alias/context/candidate-
index/annotations), solvers dispose (detection, mating, audit, emit)."

## 5. Evaluation
- Setup: RTX 5090 (32GB), daisyrose-27b-nvfp4 via vLLM; serielle Runs,
  N=3/Case; deterministische Gates (kein LLM-Judge)
- Korpus: 8 interne (inkl. Friction-Cases bare/minimal-prompt,
  missing-part, blender-fallback) + 6 IKEA + 6 AssemblyBench
  → 20 Cases × 3 × 2 Code-Stände
- Tabelle A: Gate-Matrix (connected/mate-quality/parts/quantity/score)
- Tabelle B: Wall-clock + per-Mission LLM calls/tokens
  (step_stats: doc|steps|parts|assembly|review|annotate)
- Ablations: (1) review_max_iter=0, (2) qwen3.8-27b Modellwechsel
- Friction-Vergleich paperv1 (pre-fix) vs paperv2 (post-fix):
  Coverage-Blocker-Rate [EVAL]

### 5.x Failure-Taxonomie (aus paperv1, Pre-Fix-Baseline)
Beobachtete honest-failure-Modi — alle *verweigert*, nicht geraten:
- **F1 Coverage-Blocker**: fuzzy-gebundener Part ohne Deklaration →
  Reopen-Loop konvergiert nicht in 2 Zyklen (Fix 58a7081d auto-covert
  signatur-konsistente Singletons; Misbinds wie 'Muffe auf Muffe'→
  socket_spigot bleiben Blocker)
- **F2 Quantity-Blocker**: Plan verlangt 2x, Stückliste shippt 1x —
  Demand-Attribution auf detected:-Key maskierte vor Fix die reale
  Demand (bare-Case)
- **F3 Review-Budget**: Mission erschöpft LLM-Call-Budget ohne
  `done_mission` (missing_part — schwerster Case, Codegen-Pfad)
- **F4 Minimal-Prompt-Friction** (bare): reduzierte Extraktion →
  mehr Ambiguität → längere Walls (1135s vs. ~200s median)
- Figuren-Material: jeder Run archiviert `render_assembly_{top,front,iso}.png`
  + `unity_guide.json` — Per-Run-Evidenzkette vollständig

## 6. Deployment Case: SHK-Azubis (Wärmepumpe)
- Setup, verwendeter Guide (id [TBD mit Team]), unity_guide.json →
  AR-Brille via AR-Sync-Pull; Outcome-Zahlen → Folgepaper (scope-markiert)
- Fig.: Device-Foto + Screenshot der Emission

## 7. Limitations & Ethics
- lokale 27B-Klasse → Konvergenz variiert (Friction-Daten [EVAL])
- synthetische Manuals im abench-Subset (deklarierte Adaption)
- IKEA = Möbel-Regime ohne modellierte Bohrungen → ehrlicher Stress
- Study scope-begrenzt (Deployment-Context, keine TK-Auswertung hier)

## Appendix
- Gate-Definitionen vollständig (tolerances.py Konstanten-Tabelle)
- Korpus-Manifest (pro Case: source, #parts, #steps, PDF-Seiten)
- Review-Prompts / Tool-API-Fläche (Tabelle aller Missions-Tools)

## Zahlen-Slots für Export
- [EVAL] gate matrix pro Case×Rep (guide_corpus_{label}.json)
- [EVAL] mean wall_s, tokens pro Mission
- [EVAL] ablation deltas (noreview, qwen38)
- [EVAL] friction rate: coverage blocker / quantity blocker / success
