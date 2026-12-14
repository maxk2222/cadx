# Masterplan: Forschungspaper zu KIARA/cadx (Technik-Paper)

Stand: 2026-12-04 (rev. nach Scope-Entscheid) · Basis: Repo-Audit
(`kiara`-Branch @ 777e9959) + Literaturrecherche

**Scope-Entscheide:**
- Fokus **Guide-Pipeline**; CAD/FEM nur wo es der Guide-Story dient
  (Missing-Part-Codegen = zentraler Beitrag; FEM/TopOpt = Nebensatz/
  Verweis, kein eigener Abschnitt)
- **SHK-Azubi-Studie bereits durchgeführt** → dient diesem Paper als
  Deployment-Evidenz/Realfall (Kurz-Sektion + Zahlen, die freigegeben
  sind); die volle didaktische Auswertung wandert ins **Folgepaper**
  → dieses Paper referenziert vorwärts, hebt die TK-Transfer-Inhalte
  nicht ab

---

## 0. Befund in einem Absatz

KIARA/cadx ist die **Ingenieurs-Fortführung des VRST-2026-Demos** (Klein, Raskar, Munz,
de Laporte, **Koch**, Grommes, Varney, Richert — TH Köln, BMAS-gefördert,
DOI 10.1145/3822517.3849973). Das Demo zeigt den Workflow (PDF → AR-Anleitung);
das neue Paper muss zeigen **WIE es funktioniert und WARUM es korrekt ist**:
die Verification-first-Agenturarchitektur, den Solver-Gate-Platzierungsvertrag,
Missing-Part-Generierung, den Eval-Harness und den Authoring→Governance→Device-
Lebenszyklus. Drei der nächsten Konkurrenzarbeiten (TUM-RAG 2025/26, Yan IMRA
2025, Lin JMS 2025/ARAIAG) verifizieren Geometrie nicht deterministisch —
genau dort sitzt die wissenschaftliche Kernerzählung. Die absolvierte
SHK-Studie (Demonstrator: Wärmepumpe — deckungsgleich mit der Eval-Suite)
liefert den industrienahen Realfall, der die Technik-Claims erdet.

---

## 1. Was das System technisch kann (aus dem Code, paper-relevant)

### 1.1 Kernarchitektur: "LLM proposes — deterministic solvers dispose"

- **Missions-Pipeline** (`guide/guide_runner.py`): `doc → steps → parts →
  assembly → review(loop) → annotate → emit`, jede Mission eine bounded
  LLM-Tool-Session mit missions-spezifischer Tool-Allowlist (`guide/tools.py`)
- **Typed Blackboard** (`guide/state.py`): atomar persistierter `GuideState`
  unter `version_dir/guide/` — Resume via `missions_done`; LLM liest/schreibt
  nur über Tool-Calls
- **Platzierungsvertrag**: der LLM liefert NIE Transforms —
  `solve_*_preview` erzeugt server-gecachte Kandidaten, `place_instance`
  konsumiert `candidate_id` (`guide/assembly_tools.py`). Harte Gates
  (`guide/solver.py` + `tolerances.py`): joint gap < 0.05 mm,
  normal_dot ≤ −0.999 (antiparalleler Mate), Port-Frames, Kabsch,
  Gender/Fit-Physik (_score_pair, _physical_fit, _thread_seat)
- **Physik-Audit**: manifold3d-Boolean-Kollision (`guide/scene.py`),
  buried/disconnected-Detection, End-State-Audit im emittierten Doc
- **Review-Repair-Loop**: LLM-Reviewer scored Steps+Assembly vs.
  PDF-Evidenz; Blocker-Findings reopen die benannte Mission
  (`guide_review_max_iter` 3 / Blender 5, Score-Target 8)

### 1.2 Weitere differenzierende Fähigkeiten

- **Missing-Part-Generierung**: `generate_missing_part` → volle verifizierte
  Codegen-Pipeline (sandboxed build123d + `verifyspec`-Konformität) —
  schließt die Lücke "PDF vorhanden, CAD unvollständig"
- **Zwei Modi**: `cad` (Port-Solver) und `blender` (freie Szenen-Erzeugung
  über BlenderMCP mit Tag-Kontrakt `kiara_part`/`kiara_step`/`kiara_premount`;
  Scene-Gate liest `matrix_world` deterministisch zurück; Joint-Graph aus
  physischem Kontakt `touch_pairs` statt Port-Solver)
- **Dual-Text-Kontrakt**: `text` (intern, detailliert) vs `display_text`
  (AR-Caption ≤240 Zeichen, validiert); Annotationen als extra
  Experten-Hinweise — didaktische Trennung von Arbeitsanweisung und
  Wissensvermittlung
- **Didaktische Adaptierung**: `audience` beginner/intermediate/pro-Rewrite,
  Vollfeld-Übersetzung als versionierte Child-Versionen (safety_hint,
  sub_steps, annotations, parts_label, Arrow-Labels; Original-Snapshot
  `_original` bleibt)
- **Edit-Lebenszyklus**: REST-Mutations-API (steps/instances/annotations/
  media/notes) — Instruktor-Korrekturen persistieren im State, Republish-
  Hook aktualisiert die AR-Artefakte
- **Governance→Device**: Guide-Entity + CAS/contentHash + `accepted`-+
  `passed`-Sichtbarkeitsvertrag → Pull-Sync auf AR-Devices
  (`/api/sync/guide*`, `guides_from_db`, meta) — deployt + live verifiziert
- **Lokal-first**: kompletter Stack on-prem — LLM über Mesh-Sidecar
  (llama.cpp/vLLM-Subprozesse, OpenAI-kompatibel), kein Cloud-Zwang
  (IP-Schutz / Berufsschul-Kontext)

### 1.3 Eval-Infrastruktur (Methodik-Beitrag)

`evalkit` + `evals/suite/kiara_guide_*.json`: deterministische Gates auf dem
emittierten Artefakt — `guide_joints` (Mate-Graph vs. Erwartung, Synonyme
toleriert), `guide_mate_quality` (gap/normal_dot/buried pro Joint),
`guide_connected` (End-State-Audit), `guide_steps/parts/placed/score`.
Läuft als `make eval`, Baselines/Diffs persistierbar — **reproduzierbare,
artefakt-level Evaluation ohne LLM-as-Judge**.

---

## 2. Forschungslandschaft (verifizierte Referenzen)

### 2.1 Grundlagen AR-Instruktionseffektivität
- Henderson & Feiner, ISMAR 2009/2011 — AR-Wartungsassistenz, Task-
  Lokalisierung/Psychomotorik signifikant schneller+präziser vs. LCD
- Scoping Review (24 Studien), PMC 2024 — AR-Training "promising but not
  consistently better"; Methodenheterogenität als Erklärung
- Cairn/Le Travail Humain 2022 — Review: AR reduziert Fehler, nicht
  konsistent Zeit/Workload; fordert industrienahe Studien
- Agrawala et al., SIGGRAPH 2003 — kognitive Design-Prinzipien für
  Assembly-Instruktionen (action diagrams, Schritt-Sichtbarkeit)
- Heiser et al., AVI 2004 — generierte Instruktionen: −35% Zeit, −50%
  Fehler vs. Fabrik-Manuale (Der Design-Validierungs-Anker)

### 2.2 Automatisierte Erzeugung — direkte Konkurrenz
- **Seiler et al. (TUM/Siemens, 2025/26)** — RAG aus PDF → tablet-basierte
  AR-Anleitung; 20-Experten-Studie (NASA-TLX, SUS, Zeit/Fehler besser als
  PDF). Nächster Verwandter am Intake; **kein** geometrisch verifiziertes
  Platzieren echter 3D-Parts — Content-Extraktion statt Szene-Grounding
- **Yan et al., IMRA 2025** — LLM parst Anleitungen → JSON-Szenendocs →
  AR; −39% Kompilierzeit. LLM ordnet zu, verifiziert nicht
- **Lin et al. (ARAIAG), JMS 2025** — Punkcloud-Video-Demonstration +
  RANSAC/ICP-Registrierung + LLM-Text (ROUGE +20/67/42%). Spatial Ground
  Truth aus echter Demo — komplementärer Input-Pfad, kein PDF-Intake
- **KIARA-VRST-Demo (eigenes, 2026)** — Workflow-Positionierung; kein
  Methoden-/Evaluations-Inhalt

### 2.3 AR-Authoring-Ökosystem
- Vuforia Expert Capture/Studio, VKS u.a. — Capture-basiert (Experte
  filmt), kein Document-Intake, SaaS/Cloud
- Frontiers 2022 Toolkit-Review (69 Tools) — kaum evaluierte,
  lehrer:taugliche Authoring-Tools; Lücke empirisch belegt

### 2.4 Neuro-symbolische Agenten (Framing-Anker)
- GCA (arXiv 2511.22659) — geometrisch constraint-e Agent: VLM als
  semantischer Analyst + deterministischer Tool-Solver; +27% SOTA
- IoT-Brain/STG (ANAI 2025) — "verify-before-commit" als Paradigma
- LAM neuro-symbolic (arXiv 2512.11620) — LLM erzeugt Problem-State,
  deterministischer Solver validiert; Halluzination → Solver-Fail statt
  physischem Fehler ← **KIARA ist die Domänen-Instanz dieses Paradigmas
  für prozedurale/AR-Inhalte**

### 2.5 Assembly-Sequenzplanung (Solver-Linie)
- Bourjault 1984 (Precedence-Fragen), AND/OR-Graph-Generation via
  Kollisionsanalyse, Assembly-by-Disassembly, ProCIRP-Reviews 2019–23 —
  KIARAs Port-Mating/Joint-Graph ist eine LLM-geführte, solver-geprüfte
  Variante dieser Linie (ohne vollständige ASP-Suche: Sequenz kommt aus
  dem Manual, Physik verifiziert Mate)

### 2.6 Tacit Knowledge & Ausbildung (Motivations-Anker)
- Polanyi/Nonaka SECI — implizites Wissen als Transfer-Problem
- AR-COMPASS (TU Wien) — 6 TK-Typen für Maintenance; A/B: AR-Gruppe
  −18.1% Zeit, kritische Fehler eliminiert vs. Papier −9.4%/−60%
- ECIS 2024 "Man and Machine" — Feldexperiment: TK am effektivsten wenn
  AR-Training dem menschlichen Instruktor **vorgelagert** ist (Komplement
  statt Ersatz — wichtig für das Paper-Framing!)
- Niederl. Verteidigungs-Case (Procedia CIRP 2023) — Master-Apprentice-
  Ersatz via unaufdringlicher AR
- CLT/Sweller worked-example-Effekt + split-attention/redundancy —
  Rechtfertigung für Dual-Text + audience-adaptierte Texte

### 2.7 Datensätze/Benchmarks
- IKEA-Manual (NeurIPS 2022): 102 Objekte + annotierte Manuale
- IKEA-Bench (2025): VLM-Diagramm↔Video-Alignment — VLMs scheitern an
  Diagramm-Verständnis
- IKEA Video Manuals (NeurIPS 2024): 4D-Grounding-Anker
→ nutzbar als External-Validitäts-Corpus für den Intake-Teil

---

## 3. Forschungslücken (die Kernerzählung)

| # | Lücke | Beleg aus Literatur | KIARA/cadx-Beitrag |
|---|-------|--------------------|--------------------|
| G1 | **LLM-extrahierte AR-Inhalte werden geometrisch nicht verifiziert** — Platzierung via Heuristik/LLM-Urteil | TUM-RAG, Yan IMRA — Extraktion ohne physische Gates | Port-Solver + Kandidaten-Vertrag + Physik-Audit: "LLM wählt, Solver entscheidet" — Halluzination kann keinen physischen Zustand erzeugen |
| G2 | **Bootstrap-Problem fehlender CAD-Assets** — alle Systeme setzen vollständige 3D-Sets oder Live-Demos voraus | ARAIAG braucht echte Demo-Aufnahme; Vuforia braucht CAD oder Capture | Missing-Part-Generierung durch verifizierte parametrische Codegenerierung — der fehlende Teil wird *gebaut und geprüft* |
| G3 | **Kein beschriebener Authoring→Governance→Device-Lebenszyklus** | Paper beschreiben jeweils nur Teil (Intake ODER Authoring ODER Delivery) | Versionierte Guide-Entities, Accept/Passed-Sichtbarkeit, CAS-Pull-Sync, Edit-Republish — ein System, dokumentiert |
| G4 | **TK-Verankerung als System-Funktion** — TK-Literatur beschreibt Erfassung (Demo-Filmen), nicht das Schreiben in generierte Struktur | AR-COMPASS: TK-Typen-Taxonomie; ECIS: AR-komplementiert Instruktor | Edit-API + Notes + Annotationen: das generierte Gerüst ist Substrat, auf das der Lehrende implizites Wissen schreibt (dual-text = instruktive vs. deskriptive Ebene). *In diesem Paper: Architektur-Beitrag; empirische TK-Auswertung → Folgepaper* |
| G5 | **Evaluation nur per LLM-Judge oder User-Study — keine deterministischen Artefakt-Gates** | alle LLM→AR-Paper evaluieren via ROUGE/User-Study/LLM-Judge | evalkit-Gates: Mate-Graph, gap/normal_dot, buried, Connectivity, Coverage — reproduzierbare Metrik ohne Judge |
| G6 | **Cloud-/SaaS-Zwang blockiert Industrie- & Schul-Adoption** | Vuforia/VKS SaaS-only; IP-Schutz-Bedenken in Industrie-AR-Literatur dokumentiert | Komplett lokaler Stack inkl. lokaler LLM-Serving-Schicht (Sidecar) — air-gap-fähig |

**Schärfste Einzel-Claim (Titel-/Abstract-Kandidat):** *"The first
PDF→AR-instruction pipeline in which every geometric claim an LLM makes
is adjudicated by deterministic solvers and physical audits — an
LLM can propose a mate, it can never place a part."*

---

## 4. Paper-Design

### 4.1 Empfohlener Framing-Strang

**"Verified Neuro-Symbolic Authoring"** als Begriffs-Beitrag:
die Pipeline als Domänen-Instanz des verify-before-commit-Paradigmas
(GCA/IoT-Brain/LAM zitieren), konkretisiert auf prozedurale Wissens-
Artifakte. Didaktischer Oberbau (TK, CLT, Ausbildung) rahmt Motivation
+ Evaluation.

### 4.2 Titel-Kandidaten

1. *"LLMs Propose, Solvers Dispose: Verified Generation of AR Assembly
   Instructions from Legacy Technical Documentation"* (Systems)
2. *"From Manual to Mixed Reality: Hallucination-Gated Authoring of
   Verified AR Work Instructions for Vocational Training"* (Training-
   Framing)
3. *"Grounding Procedural Knowledge: A Neuro-Symbolic Pipeline for
   Verified AR Instruction Authoring"* (Methoden-Framing)

### 4.3 Research Questions

- **RQ1** — Wie gut extrahiert+strukturiert die Pipeline Prozedur-Schritte
  aus heterogenen PDF-Manualen? (Coverage, Schritt-Treue vs. Quelltext)
- **RQ2** — Sind die resultierenden Platzierungen physisch korrekt?
  (Mate-Graph-Vollständigkeit, gap/normal_dot, buried=0, Connectivity)
- **RQ3** — Funktioniert Missing-Part-Generierung? (Erfolgsrate +
  Konformität der generierten Parts vs. Port-Anforderungen)
- **RQ4** — Was kostet Qualität? (Laufzeit, LLM-Calls, Review-Iterationen
  bis Gate-Pass; lokale-LLM vs. Frontier-LLM als Ablationsachse)
- **RQ5 (Deployment)** — Trägt das Ergebnis einen realen
  Ausbildungseinsatz? → beantwortet über die **durchgeführte SHK-Studie**
  als Deployment-Kontext: Setup, Guide-Artefakte, grobe Outcome-Zahlen —
  volle didaktische Analyse im Folgepaper

### 4.4 Struktur (12-Seiten-Vollbeitrag)

1. Intro — TK-Transfer-Problem in Ausbildung/Industrie; Authoring-
   Engpass; Beiträge-Liste (4 bullets)
2. Related Work — 4 Cluster: AR-Effektivität, Authoring-Automatisierung
   (TUM/Yan/ARAIAG als Vergleichstabelle!), Neuro-symbolische Agenten,
   TK/Didaktik
3. System Architecture — Missionen, Blackboard, Tool-Verträge;
   Solver-Gates mit Toleranz-Tabelle; Review-Repair; beide Modi
4. Verification Contracts — der Herzstück-Abschnitt: was der LLM
   entscheiden darf vs. was gemessen wird (Formalismus: Wahlraum
   `candidate_id` ⊆ Solver-Ausgabe; Gates als Predicate)
5. Lifecycle & Authoring — Edit, Versions-/Übersetzungs-Semantik,
   Governance→Device, Local-First
6. Evaluation — Evalkit-Gates, Corpus (Eval-Suite + externe Manuals),
   Metriken RQ1–4, Ablations
7. Deployment Case — SHK-Wärmepumpen-Demonstrator: der Guide aus der
   Azubi-Studie durchgängig (PDF → Steps → Placement → AR-Device), mit
   Zahlen aus echtem Lauf (LLM-Calls, Iterationen, Gate-History) und den
   freigegebenen Studien-Headline-Ergebnissen; Verweis Folgepaper
8. Discussion/Limits — LLM-Variabilität, Single-User-Annahme,
   Blender-Modus-Heuristik, Manual-Heterogenität
9. Conclusion

### 4.5 Evaluation-Masterplan

**A. Deterministische System-Evaluation (machbar sofort)**
- Corpus: bestehende Eval-Suite (heatpump, no_pipes, two_pipes,
  missing_part, blender, text_only, bare, text_endstate) **+ ~10
  externe Manuals** (IKEA-Manual-Subset für External Validity +
  Industrie-Manuals aus dem Projekt-Kontext)
- N=3 Runs pro Manual (LLM-Variabilität!), Metriken: Gate-Pass-Rate,
  joints coverage vs. Ground-Truth, Schritt-F1 vs. annotierte Referenz,
  Laufzeit/LLM-Calls, Repair-Iterationen
- **Ablations**: (a) lokales LLM vs. Frontier-Modell, (b) ohne
  Review-Loop, (c) cad- vs. blender-Modus — zeigt, dass Gates das
  schwächere Modell auffangen (das IST der Verification-first-Claim)
- Alles reproduzierbar: evalkit + Suite-JSONs im Repo

**B. Deployment-Evidenz (RQ5 — SHK-Studie, bereits durchgeführt)**
- Rolle in DIESEM Paper: Deployment-Case, nicht Evaluation —
  Setup-Beschreibung (Azubi-Pool SHK, Wärmepumpen-Demonstrator,
  verwendeter Guide, AR-Devices), die generierten Artefakte, und die
  Headline-Resultate die für dieses Paper freigegeben sind
- **Sorgfalt mit dem Folgepaper koordinieren**: was hier gezeigt wird
  (Outcome-Headlines, Setup, Lessons Learned) vs. was dort neu ist
  (TK-Transfer-Instrument, volle Auswertung, ECIS-Komplement-Framing).
  Dieses Paper: 1–2 Absätze + ggf. eine Deployment-Figur — kein
  Methoden-Detail, das dem Folgepaper die Novelty nimmt
- Der Wärmepumpen-Case deckt sich mit `kiara_heatpump_guide`/
  `kiara_guide_two_pipes` in der Eval-Suite → dieselbe Assembly kann als
  technischer Durchlauf UND als Studie-Kontext dienen

**C. Vergleichs-Tabelle** (für Related Work / Discussion)
System × Intake × Geometrie-Verifikation × Missing-Assets ×
Lifecycle × Lokal-fähig × TK-Layer — KIARA einzige Zeile mit
Geometrie-Verifikation = ja.

### 4.6 Figuren-Liste (früh bauen — Screenshots existieren im System)

1. System-Übersicht (Pipeline-Missionen + Gates, Architektur-Diagramm)
2. Verifikationsvertrag (Sequence: LLM wählt candidate_id → Solver-Math
   → Gates) — die Schlüsselfigur
3. Beispiel-Lauf: Manual-Seite → extrahierte Steps → placed Assembly
   (Render) → AR-Device-View (4 Panels)
4. Missing-Part-Case: unvollständiges Set → generierter Part → Mate
5. Eval-Dashboard: Gate-Matrix Corpus × Metrik (Heatmap)
6. Deployment: Azubi am Demonstrator mit Brille (SHK-Studie-Kontext,
   freigegebenes Foto/Render) — optional mit Headline-Metrik
7. Edit-Lifecycle: Instruktor-Edit → Republish → Device-Diff

### 4.7 Venue-Optionen (strategisch)

| Venue | Fit | Timing | Note |
|---|---|---|---|
| **IEEE ISMAR 2027** | beste AR-Systems-Heimat; Technik-Paper passt exakt | ~März 2027 Submission | Hauptziel |
| **IEEE VR 2027** | Systems+Eval; hohes Prestige | ~Sept 2026 (Papers) | ambitioniert, zeitlich knapp |
| **J. of Manufacturing Systems** | Lin/ARAIAG dort → direkte Positionierung, längere Arbeit möglich, Deployment-Case zählt | rolling | starkes Ziel / Vollversion |
| **Advanced Engineering Informatics** | Engineering-AI-Framing; Verification-Contracts zählen | rolling | Alternative zu JMS |
| **VRST 2027 Full Paper** | Fortsetzung des Demos; akzeptabler aber weniger Impact | ~Juli 2027 | Fallback |
| IEEE TVCG | Journal-Track, ISMAR-kompatibel | rolling | wenn ISMAR-Journal-Route |

**Empfehlung:** Keine Studie nötig → das Timing entspannt sich.
**ISMAR-Hauptziel** (Systems Paper, Deployment-Case als Stärke), JMS
als parallele Option wenn ein längeres Journal gewollt ist (dort sitzt
die direkte Vergleichsarbeit — Reviewer-Kreis kennt das Feld).
Folgepaper (Studie) separat auf CHI/iLRN/EDUCON zielen.

### 4.8 Ehrliche Selbst-Abgrenzung zum eigenen VRST-Demo

Der Demo-Text darf nicht wiederverwertet werden. Überschneidung ist OK
bei: System-Motivation, Workflow-Bild. NEU muss sein: alles Methodische
(Gates, Solver-Vertrag, Review-Repair, Blender-Modus, Missing-Part-
Codegen, Versionierung/Sync, Eval). In der Arbeit explizit zitieren:
"an interactive demo of the workflow appeared at VRST'26 [x]; this
paper presents the architecture, verification contracts and evaluation
in full." — Reviewer sehen Self-Plagiarism sonst.

---

## 5. Arbeitsplan

**Phase 1 — Evidenz sichern (1–2 Wochen)**
- [x] Interner Korpus: 8 Guide-Cases × N=3 auf kiara-dev gestartet
      (2026-12-06, Label `paperv1`, serial, tmux `corpus`)
- [x] Externer Korpus (Teil 1): 6 IKEA3DassemblyDataset-Manuals
      (LACK, 2×BEKVÄM, DALFRED, 2×EKET) als Suite-Cases `kiara_ikea_*` —
      Commits 689e5cca + 29f06054, Assets via `evals/tools/ikea_corpus.py`
      reproduzierbar; läuft nach dem internen Korpus
      (tmux `ikea-corpus` + `ikea-extra`)
- [x] Externer Korpus (Teil 2): 6 AssemblyBench-Objekte (MERL, Test-Split,
      4–15 Parts, industrielle Baugruppen mit Pose-GT) als
      `kiara_abench_*` — Commit 16437516, reproduzierbar via
      `evals/tools/assemblybench_corpus.py` (HF-Parquet → GLB + komponiertes
      Manual-PDF). Läuft unter paperv2 (Post-Fix, tmux `paperv2b`).
      Hinweis: Manual-Diagramme synthetisch — dokumentierte Adaption.
- [x] Lint/self-check-Divergenz gefixt (58a7081d): Coverage-Lint auto-covert
      signatur-konsistente Singleton-Bindings (Kategorie + dn/l + Endtypen-
      Multiset pro Quelle); `match_required_parts` meldet fuzzy-only als
      `inferred` + alias_part-Hint; Endtypen-Lexikon (muffe↔socket etc.).
      paperv1 = Pre-Fix-Friction-Baseline, paperv2 = Post-Fix-Korpus
      (Rebuild nach Corpus-Ende, tmux `paperv2`)
- [x] Crash-Fix aus Baseline-Evidenz (4ac78fab): `_kind_pool` crashte bei
      schritt-gepinnter Referenz ohne auflösbaren Pool
      (`produced & None`) — two_pipes r1 Crash → Fallback auf
      `produced`-Set + Regressionstest; fließt in den paperv2-Rebuild ein
- [ ] Ground-Truth-Mate-Graphen für IKEA-Cases vertiefen (aktuelle GT
      deckt Teile/Mengen/Topologie-Logik; Joint-Graphen pro Schritt
      nachziehen sobald erste Läufe zeigen was der Solver findet)
- [ ] evalkit-Report/Baseline speichern → Zahlen für Tabellen
      (`make eval-baseline save paperv1`)
- [ ] Ablations-Runs (lokales vs. stärkeres Modell; ohne Review-Loop)
- [ ] Alle Gate-Metriken + Timings + LLM-Call-Counts pro Lauf exportieren
      (evalkit metrics.py Auswertung)

**Phase 2 — Deployment-Evidenz konsolidieren (parallel, 1 Woche)**
- [ ] Klären welche SHK-Studien-Ergebnisse dieses Paper zitieren darf
      (Koordination mit Folgepaper-Autor:innen — Freigabe-Matrix)
- [ ] Deployment-Artefakte sichern: verwendeter Guide + unity_guide.json
      + Device-Fotos/Screenshots aus der Studie
- [x] AR-Sync-Endpunkte deployt+verifiziert (Pull-Flow API→Device
      läuft auf kiara-dev); offen: welche Brille der Studien-Pfad
      konkret nutzte + Screenshots davon sichern
- [x] Deployment-Guide = Wärmepumpen-`Montageanleitung` (User bestätigt),
      identisch mit Eval-Case `kiara_heatpump_guide`. Konkrete Instanz:
      `guide-5f699118-b0a8-4273-b808-ea8c0b9818f1` (+ `-en`-Variante) —
      einziger Guide mit Übersetzung, emittiert 2026-12-03 23:46/23:48
      (DE+EN direkt hintereinander, Abend vor Studienstart), 10 Steps,
      unity_guide.json 33.5/34.1 KB. Artefakt-Pfad:
      `~/cadx/data/guides/guide-5f699118-*/output/ar_guide_generation/`

**Phase 3 — Schreiben (2–3 Wochen)**
- [ ] Related-Work-Tabelle (G-Vergleich) + Bibliographie aus §2 kuratieren
      (~40–55 Refs; alle oben verlinkten + ASP-Klassiker + CLT)
- [ ] §4 Verification Contracts als Kern ausformulieren (Formeln für
      Solver-Gates + Kandidatenraum)
- [ ] Figuren 1–5 produzieren
- [ ] Internal review: 2 Runden (Kolleg:innen + Self-Review gegen Claims)

**Phase 4 — Submission**
- [ ] Venue-Pick nach Study-Status (Studie fertig → ISMAR/VR; nicht →
      Systems-Paper für ISMAR Systems-Track oder JMS)
- [ ] Artefakt-Paket: Repo-Snapshot, Eval-Suite, Beispiel-Guide-Artefakte,
      Docker-Compose-Repro (anonymisierte Review-Variante entscheiden)

## 6. Risiken & offene Fragen

1. **Scope-Überlappung mit Folgepaper** — das größte verbleibende Risiko:
   was zitiert dieses Paper aus der SHK-Studie ohne dem Folgepaper die
   Novelty zu nehmen? → Freigabe-Matrix in Phase 2 klären (Setup +
   Headline-Outcome hier; TK-Instrument + Auswertung dort).
2. **Externes Manual-Corpus fehlt** — External Validity leidet, wenn nur
   eigene Suite-Cases evaluiert werden. IKEA-Manual-Subset ist der
   schnellste legale Fix.
3. **LLM-Variabilität** — N=3+ Runs zwingend; sonst ist jede Zahl
   anfechtbar. Evalkit macht das billig.
4. **"Novelty vs. eigenes Demo"** — Reviewer-Risiko; mit §4.8-Framing
   kontrollierbar.
5. **FEM/TopOpt-Rolle**: als eine Zeile "die Codegen-Pipeline trägt
   verifizierte Nachbearbeitung (verifyspec-Konformität, optional
   strukturelle Verifikation)" — mehr nicht; sonst verwässert die Story.
6. **Offene Frage an dich:** Welche Studien-Headlines sind für dieses
   Paper freigegeben (Zeit-/Fehler-Zahlen? Anzahl Teilnehmende?
   Device-Typ)? Und: Soll das Folgepaper-Titel/Registrierung bereits
   referenziert werden ("companion study [in prep.]")?

---

## Anhang: Kernaussagen für den Abstract (Rohling)

*"Creating AR work instructions from existing manuals remains an
authoring bottleneck: LLM-based pipelines extract procedural content but
cannot be trusted with geometry, while geometrically correct systems
require complete CAD data or recorded demonstrations. We present
[NAME], a neuro-symbolic pipeline that turns image-text PDF manuals
into verified, editable AR assembly instructions. An LLM works through
missions on a typed blackboard — extracting steps, matching parts,
selecting among solver-computed placement candidates — while every
geometric consequence is adjudicated by deterministic gates (mate
closure <0.05 mm, antiparallel normals, volumetric collision and
entombment audits). Missing CAD parts are generated by a verified
parametric codegen pipeline. Across N manuals × 3 runs, the system
reaches X% gate-pass and places Y/Z mates correctly. Deployed in a
vocational training study with plumbing/HVAC apprentices assembling a
heat-pump demonstrator [companion study], the pipeline produced the
guide used by trainees end-to-end — technical details, gate metrics and
the authoring lifecycle are the subject of this paper."*
