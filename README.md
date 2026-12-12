# SLR Assistant

Evidence-first systematic literature review engine for ML/AI research. Every number, rating
and claim it exports traces back to a PDF (by SHA-256), a page, a table cell and a verbatim
snippet, with a verification status. It runs fully locally; a local model (Ollama) is optional.

## What it does

| Stage | What you get | Key rules it enforces |
|---|---|---|
| Protocol | Versioned protocol (RQs, criteria, concept blocks, resources). Exploration or Formal mode | Formal mode refuses searches until the protocol is frozen; any later change is a logged deviation |
| Search terms | Automatic expansion of every concept block: spelling/compound/acronym variants, a thesaurus, vocabulary mined from relevant papers the query misses, optional local-model proposals; PRESS-style lint | Every candidate is tested live (records it adds, topicality, explosion) and known-paper recall is measured before/after; each decision is logged for the PRISMA-S appendix |
| Search | OpenAlex, Semantic Scholar (bulk), arXiv, OpenAlex semantic search, Semantic Scholar "similar papers" from your seeds, RIS/BibTeX import (Zotero, Scopus, WoS, IEEE, ACM), backward/forward snowballing | The exact query sent to each source is logged (PRISMA-S); long queries are split into logged parts; failed sources are logged too |
| Dedup | Record → Report → Study | DOI / arXiv-id merges are automatic; preprint and published version become two reports of one study; ambiguous title matches go to a human |
| Rank | Five separate dimensions: relevance per RQ, recency, novelty, evidence strength, project potential | No combined score; every score has reasons; unappraised papers get no number |
| Screen | Machine suggestions, human decisions, dual review, Cohen's kappa, adjudication, bottom-of-ranking audit sample, suggestion recall | Suggestions never count as decisions; full-text exclusions need a reason |
| Read | Structure-aware PDF reader: sections, ruled / booktabs / borderless tables, tables split across pages, two-column layout | Hidden text (white, tiny, off-page) and instruction-like passages are flagged and kept out of extraction |
| Extract | Metrics from tables and text, each with a result passport (task, dataset, split, unit, test independence, metric definition, threshold, system); methodological facts; optional local-LLM facts | Every entry is re-located at its locator; a model's item is dropped unless its quote is found verbatim on the cited page |
| Appraise | 12-aspect peer-review checklist (research novelty, literature review, methodological validity, data leakage, dataset bias, baseline selection, experimental design, ablation studies, statistical significance, reproducibility, evaluation metrics, generalisability), with questions this paper raises and standing questions for a reviewer to investigate independently | Not reported (read, not stated) vs Not assessable (not readable); substantive ratings need evidence ids |
| Compare | Comparability blocks, pair verdicts (direct / conditional / narrative only), conflicts with recorded explanations, coverage map | Results are compared only inside blocks (no all-pairs explosion) |
| Gaps | Gap cards (population, condition, comparator, outcome; nearest studies; counter-evidence; search coverage; minimum experiment; closure condition; status) and the opportunity map (pursue now / quick win / partner or fund / skip) | Counter-evidence search before a gap is believed; placements show their reasons |
| Export | Evidence-linked HTML report, SLR matrix CSV, BibTeX, PRISMA 2020 flow (SVG + counts with consistency checks), PRISMA-S search log, synthesis with `[E12]` links, AI-use statement, open-data bundle | A reviewer correction flags every claim and gap card that depends on the entry |
| Gate | Eight submission-ready checks: protocol registered, search breadth, gold-set recall, dual-screening kappa, every study appraised with locators, every claim human-verified, fresh search, open data package | Never blocks a draft export; it withholds the "submission-ready" label and lists what is missing |

## Install (Windows, Anaconda)

```powershell
conda create -n slr python=3.11 -y
conda activate slr
git clone https://github.com/alimuddinmllg/SLR_assistant.git
cd SLR_assistant
pip install -e ".[dev]"
pytest                      # 147 tests, about 40 s
python examples\demo.py demo_out
start demo_out\export\report.html
```

Optional:

* If Windows prints encoding errors for symbols such as ±, run `setx PYTHONUTF8 1` once and reopen the terminal.

* Local model: install [Ollama](https://ollama.com), pull a model that fits 16 GB (the default is `qwen3.5:9b`: `ollama pull qwen3.5:9b`). `slr topic` uses it by default; add `--llm qwen3.5:9b` to `slr extract` or `slr explore`. Set `SLR_LLM_MODEL` to change the default. Reasoning models run with thinking off (much faster, same JSON); `SLR_LLM_THINK=1` turns it on.
* Antivirus or company proxy that inspects HTTPS (AVG, Avast, Zscaler): the tool uses the Windows certificate store through `truststore`, so searches work without extra setup.
* OCR for scanned PDFs: install Tesseract and pass `--ocr`.
* OpenAlex API key (free, strongly recommended since 2026: about 10x the daily budget without one): get it at openalex.org, then `setx OPENALEX_API_KEY yourkey`. Semantic Scholar key: `setx S2_API_KEY yourkey`. The keys are sent but never logged.
* Live API checks from your machine: `pytest -m live`.

## Where to find the results

| What | In `slr web` | In the report |
|---|---|---|
| Summary of included studies with the 12-aspect checklist | **Findings & checklist** → Included studies (click a study for its checklist) | Included studies (summary), and one card per study |
| Critical questions for a human reviewer | each study's page, under every aspect | per study, and the full checklist section |
| Comparison of results | Findings → Comparison | Comparison, Coverage map |
| Research gaps, solution directions and opportunity map | Findings → Research gaps (press **Find research gaps**) | Gaps and opportunity map |
| What each paper leaves open (limitations, future work) | Findings → What each paper leaves open | quotes linked from each gap |
| Gaps compared across papers (which papers raise or may answer each gap) | Findings → Gaps compared across papers | Gaps compared across papers |
| Research agenda for a Q1/Q2 paper (ranked directions, research questions, method, datasets, journals) | Findings → Research agenda (built by **Find research gaps**) | Research agenda; `research_agenda.md` |

These sections fill from full texts. A review started from a topic has titles and abstracts only: press **Fetch open-access PDFs & appraise** on the Findings page (or `slr fetch-pdfs`), or upload PDFs, and screen papers so they count as included. When a section is empty, the report and the Findings page say what fills it.

## Web interface

```powershell
slr web
```

Opens `http://127.0.0.1:8765/` for the reviews in the current folder (or `--workspace D:\reviews`). From the browser you can:

* **Start a review from a topic**: the whole review (`slr auto`), or only the search (`slr topic`) with "Run the whole review" unticked, in the background with a live log.
* **Start a review from your PDFs**: upload PDFs; title, DOI and year are read and checked, evidence is extracted, papers are appraised, ranked and pre-screened.
* **Screen papers**: ranked by relevance to any research question, with the machine suggestion and its reasons, abstract, venue and authors. Include, exclude or mark unclear with a click or the keyboard (`j`/`k` move, `i`/`e`/`u` decide, `r` reason). Several reviewers can screen under their own names; disagreements show as conflicts. Filter by not screened, included, excluded, unclear or conflicts; switch to full-text screening (exclusions need a reason there).
* **Edit the protocol** (saved as a new version; a frozen protocol logs a deviation).
* **Build and read the report**, and download the matrix CSV, BibTeX, PRISMA flow and search log, plus the journal supplements (PRISMA 2020 checklist, characteristics table for Word or LaTeX, risk-of-bias figure, search appendix, data availability statement).

The browser and the `slr` command work on the same `.slr.sqlite` files. The server listens on 127.0.0.1 only and refuses requests from other hosts or web pages.

## The whole review in one run

```powershell
slr --db fake_news_health.slr.sqlite auto "fake news health detection"
```

One command, or the **Start** button in `slr web` with "Run the whole review" ticked, does every step: drafts the protocol, expands the terms, searches, removes duplicates, ranks, suggests screening decisions (rules, then the local model for the unclear records), downloads and reads up to `--papers` open-access papers (default 60, suggested includes first, never suggested excludes), extracts evidence, rates each paper on the 12-aspect checklist, finds and compares research gaps, ranks the research agenda, and writes the report and journal files to `<name>_export`. PDFs go to `<name>_pdfs`.

Nothing in the run counts as a human decision. `next_steps.md` in the export folder lists what a person still has to do: confirm the screening, get the papers that could not be downloaded, review the gap cards, rate the judgement aspects, confirm the cited evidence and check journal quartiles.

## SLR paper draft

```powershell
slr --db prompt_injection_detection.slr.sqlite paper
```

Or press **Write the SLR paper draft** on a review page. Writes `paper_draft.docx`, `.md`, `.tex` + `.bib` and `paper_evidence_sheet.csv` to the export folder. Facts about the review (counts, sources, dates, appraisal) come from the database. Sentences about the literature are written by the local model from numbered, verified quotes; each must cite the quotes it rests on. A sentence with no valid citation, or whose evidence no longer verifies at its PDF page, is removed; one whose numbers or wording are not clearly in its quotes is kept and marked [CHECK] (highlighted in Word). Citations and references are added by the application, never by the model. [AUTHORS: ...] marks what only you can write (registration, human screening, conclusion). `missing_papers.md` (also `slr missing-papers`) lists every relevant paper with no open full text, with authors, year, venue, DOI and a link to find it.

## Research paper draft for one direction

On the findings page, each research agenda direction has **Write paper draft for this direction** (or `slr direction-paper 1`). It writes a starting draft of a research paper: introduction, related work, the research gap and prior building blocks are written by the local model only from verified quotes of the downloaded papers, and each sentence is checked like the SLR draft (removed without valid evidence, [CHECK] when its numbers or wording are not in its quotes). The research questions, contribution, method and evaluation from the agenda are marked [PLAN] for you to confirm; experiments, results, discussion and conclusion are left for you. Files: `directionN_draft.docx/.md/.tex/.bib` and `directionN_evidence_sheet.csv`.

## Polish and check a draft (your writing rules)

After a draft exists (SLR paper or a research direction), the review page shows **Polish and check a draft** (or `slr refine paper_draft --steps refine,audit,journal --venue "Computers & Security" --url <author guidelines>`). It uses your Academic Writing Refiner rules (`src/slr_assistant/refine_rules/`; point `SLR_REFINE_RULES` at a folder with your own `core.md`/`modules.md` to override):

- **Refine** edits each paragraph in your voice. The code then verifies every edit: numbers and identifiers (0.943, RQ1, F1), author names, negations and hedges must be unchanged, every original sentence must be covered, and a cited sentence must still match its quotes at least as well as before. Anything that fails keeps its original wording. Citations are re-attached from the original sentences, so a reference can't be added or lost. Outputs: `*_refined.docx/.md/.tex/.bib`, `*_refined_verify.md` (what changed, what was kept and why, up to 8 notes), `*_refined_changes.csv` (each edit side by side).
- **Audit** rates each cited sentence supported, partial, contradicted or unverified against its quotes (code overrides: evidence that no longer verifies is unverified; a [CHECK] sentence is never "supported") and adds a prose audit whose excerpts must exist in the draft (`*_audit.md/.csv`).
- **Journal check** lists measurable checks (placeholders, [CHECK] sentences, residue, sections, AI-use and data availability statements) and, with the official guidelines link, the requirements quoted from that page (abstract and word limits compared); without a link the venue rules are marked unverified. No quartile or acceptance rate is ever given.

## Local model

The assistant uses [Strata](https://github.com/Niko1221/Strata) (OpenAI-compatible, default `http://127.0.0.1:8081/v1`), otherwise Ollama. Save a key once (`setx SLR_LLM_API_KEY "sk-strata-…"`) and the assistant starts Strata by itself when it is not running, like Ollama: `slr web` starts it in the background and its home page shows the model in use; other commands wait for it to load (a few minutes). `SLR_STRATA_AUTOSTART=0` turns that off. `SLR_LLM_BACKEND` forces one (`strata`, `openai` for another OpenAI-compatible server at `SLR_LLM_BASE_URL`, or `ollama`); `slr llm` shows which one will be used.

## Quick start from a topic

```powershell
slr --db fake_reviews.slr.sqlite topic "fake review detection" --out-dir fake_reviews_export
start fake_reviews_export\report.html
```

The local model drafts a protocol (title, research questions, criteria, concept blocks), the terms are expanded and checked live on OpenAlex, then OpenAlex, Semantic Scholar, arXiv and OpenAlex semantic search are queried, records are deduplicated, ranked and given screening suggestions, and the report is written. Without Ollama (or with `--no-llm`) the protocol is drafted by rules. Everything runs in exploration mode; edit the protocol (`slr protocol show` / `slr protocol set`) and freeze it for a formal review.

## Quick start on your own seed papers

```powershell
slr --db pi.slr.sqlite explore examples\papers examples\protocol_prompt_injection.json --out-dir pi_export
```

Put your seed PDFs in `examples\papers\` first (they stay out of git). This ingests every PDF in the folder, extracts and verifies evidence, appraises, ranks and writes `pi_export\report.html`.

Title, authors, DOI, year, venue, type and abstract are read from page 1 (the largest text block that is not a banner such as "Research Article", a degree statement or a licence notice; DOIs marked `doi:`/`doi.org`; the year from the issue line, published or award date, copyright, then the page footer), then checked against OpenAlex and Crossref by DOI, or by exact title when no DOI is printed. Online values fill gaps; a record whose title disagrees with the page is ignored, and a printed volume or award year is kept over an index's deposit year. Each value records its source. Use `--no-lookup` (or `SLR_OFFLINE=1`) to stay offline.

## Search terms: automatic expansion

You write the concept blocks once (for example `prompt injection` / `PDF` / `detection`). `slr terms expand` then finds the other ways papers name each concept and adds the ones that pass the checks:

1. **Variants**: British/American spelling (defence/defense, sanitisation/sanitization), compounds (dataset/data set), acronyms in both directions (LLM/large language model).
2. **Thesaurus**: synonyms, narrower and related terms for common ML/AI and LLM-security concepts (`src/slr_assistant/terms/thesaurus.json`; add your own with `--thesaurus my.json`).
3. **Vocabulary mining**: it collects relevant papers (your known papers, papers citing them and cited by them, OpenAlex semantic search on each research question, the pilot query) and finds the phrases that papers missing one concept block use instead (for example `goal hijacking`, `hidden instructions`). It also reads acronyms the papers define.
4. **Local model** (`--llm`, Ollama): proposes further terms and labels the mined phrases as synonym / narrower / related / unrelated.
5. **Live validation**: for each candidate, one OpenAlex request counts the records it adds beyond the current block and scores a sample of them against the review topic. Synonyms and narrower terms are accepted when they add on-topic records; related and mined terms need a stricter topicality score; broader terms and terms that would flood screening are rejected with the reason.
6. **Recall**: with known papers recorded (`slr gate gold`), it reports how many the query finds before and after expansion.

Accepted terms become a new protocol version. Do this **before** freezing a formal protocol; after freezing, `slr terms apply --note "..."` records a deviation.

```powershell
slr gate gold gold_papers.txt        # 10-20 DOIs you know must be found (strongly recommended)
slr terms lint                       # PRESS-style checks of the current strategy
slr terms expand --llm               # everything automatic; prints progress
slr terms list --status proposed     # terms that need your decision
slr terms accept 14 15 --reviewer alim ; slr terms reject 16 --reviewer alim --reason "off topic"
slr terms add 0 "instruction hijacking" --reviewer alim
slr terms apply                      # write accepted terms into the protocol
slr terms report -o search_strategy.md   # appendix for the paper: every term, origin, evidence, decision
```

Beyond keywords, `slr search everything` also runs OpenAlex semantic search (meaning, not words) and Semantic Scholar recommendations from your known and included papers, so papers with unusual wording are still found.

## Formal review workflow

```powershell
$env:SLR_DB = "review.slr.sqlite"
slr init "PDF prompt-injection SLR" --mode formal
slr protocol set examples\protocol_prompt_injection.json
slr gate gold gold_papers.txt             # known papers: used for term mining and recall
slr terms expand --llm                    # expand and validate search terms (before freezing)
slr protocol queries                      # exact strings each source will receive
slr protocol freeze --registration https://osf.io/XXXXX
slr search everything --max 500           # 3 databases + semantic search + similar papers
slr import scopus_export.ris
slr dedup ; slr merges                    # resolve with: slr merge-resolve ID --accept --reviewer you
slr rank ; slr ranked --dimension relevance --rq 1
slr screen suggest
slr screen decide 12 include --reviewer alim
slr screen kappa alim rina
slr snowball 12 --direction backward ; slr snowball 12 --direction forward
slr ingest 12 paper12.pdf ; slr extract ; slr appraise
slr questions 3                           # reviewer questions for study 3
slr evidence list --study 3 ; slr evidence confirm 41 --reviewer alim
slr rate 3 leakage not_met --reviewer alim --evidence 41
slr compare --metric f1 ; slr conflicts ; slr coverage
slr gap create --rq 2 --population "..." --condition "..." --comparator "..." --outcome "false positive rate" --min-experiment "..." --closure "..."
slr gap investigate 1 ; slr gap map
slr claim add "..." --evidence 41,57 ; slr claim approve 1 --reviewer alim
slr gate gold gold_papers.txt ; slr gate check
slr export all out ; slr export bundle out\open_data.zip --doi 10.5281/zenodo.XXXX
slr export journal out\journal          # supplements for the manuscript (below)
```

## Journal-ready exports

`slr export journal out\journal` (also written by **Build report** in the web interface) produces the files a journal asks for with a systematic review:

| File | Use |
|---|---|
| `prisma_2020_checklist.md` | All 42 PRISMA 2020 items. Items the tool can document point to the file and give the count it found (sources searched, studies included, deviations); items only the authors can write (rationale, effect measures, certainty, funding) are marked **author** |
| `characteristics.docx` / `.tex` / `.md` / `.csv` | Table 1, characteristics of included studies: study, venue, type, datasets, metrics, appraisal summary. The Word file is landscape A4 with a repeating header row; the LaTeX file is a `booktabs` `longtable` ready for `\input{}` |
| `appraisal_traffic_light.svg` | Risk-of-bias figure, studies by the 12 appraisal aspects. Colour plus a symbol (+ ~ − ?), so it prints in greyscale and reads for colour-blind readers; machine ratings not yet confirmed by a reviewer are hollow |
| `search_appendix.md` | Supplementary file S1: concept blocks, limits, then for each database every exact string as sent, date, parameters and hits, and the protocol amendments |
| `data_availability.txt` | Data availability statement; it cites the DOI of the open-data bundle once you pass `--doi` to `slr export bundle` |

The PRISMA flow diagram (`prisma_flow.svg`), the BibTeX file and the AI-use statement come from `slr export all`.

## Accuracy benchmarks

`slr bench metadata` and `slr bench screening` measure the tool on public data; results and method are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

* **PDF metadata** on 60 open-access PDFs (arXiv, ACL Anthology, PLOS ONE), page only: title 100 %, first author 88 %, year 93 %, venue 98 %, DOI 67 % (ACL PDFs print none; the online check finds them by title).
* **Ranking and screening suggestions** on 8 SYNERGY+ reviews, with the protocol drafted by the local model from the review title only (no hand-written terms, no expansion): mean AUC 0.82 and WSS@95 0.51 on 7 reviews; the suggestions kept 97 % of included papers out of "exclude" while setting aside 19 % of records. One review whose title does not name its topic fails, as expected.

```powershell
pip install -e ".[bench]"            # synergy-dataset, only for the screening benchmark
slr bench metadata -o benchmarks\metadata.json
slr bench screening -o benchmarks\screening_rules.json
slr bench screening --llm -o benchmarks\screening_llm.json
```

## Layout

```
src/slr_assistant/
  models.py      vocabulary: statuses, ratings, 12 aspects, result passport, protocol, gap claim
  db.py          SQLite store, schema, audit log
  protocol.py    versions, freeze, deviations, query builders
  search/        connectors, polite HTTP, RIS/BibTeX importers, logged runs, snowballing, semantic + similar
  terms/         search-term expansion: variants, thesaurus, mining, model, live validation, lint
  dedup.py       Record -> Report -> Study, merge candidates, reconciliation
  pdf/parser.py  sections, tables, hidden-text and injection flags, parse report
  pdf/metadata.py title, authors, DOI, year, venue, type, abstract from page 1 + OpenAlex/Crossref check
  topic.py       topic -> drafted protocol -> expanded terms -> searches -> ranked, screened set
  web/           FastAPI app + Jinja templates: topic/PDF jobs, screening, protocol, report (`slr web`)
  ingest.py      hash-cached ingestion, stale marking on new versions
  extract/       metrics + passport, facts, pipeline
  llm/           Ollama backend, guarded extraction (verified quotes only)
  registry.py    add / verify / confirm / correct evidence, dependency propagation
  appraisal.py   12-aspect ratings, reviewer questions, kappa
  ranking.py     five dimensions with reasons
  screening.py   suggestions, decisions, kappa, adjudication, audit sample
  compare.py     comparability, conflicts, coverage map
  gaps.py        gap cards, counter-evidence, feasibility, opportunity map
  claims.py      synthesis claims and traceability
  gate.py        submission-ready gate
  export/        PRISMA, HTML report, matrix, BibTeX, bundle; journal.py: checklist, Table 1, figure, appendix
  bench/         accuracy benchmarks: PDF metadata (arXiv, ACL, PLOS) and screening (SYNERGY+)
  cli.py         `slr` command
```

## Known limits (v1.0)

* Accuracy figures come from `benchmarks/RESULTS.md`, which also lists the remaining failure cases (authors set in parallel columns, PDFs without a printed year, review titles that do not name the topic).
* Journal exports document what the tool did; the PRISMA items marked **author** (rationale, effect measures, certainty of evidence, funding) still need writing.
* The web interface covers starting a review, screening, protocol edits and the report. Evidence confirmation, appraisal ratings, gap cards and claims are still done with the `slr` command. Background jobs live in the server process: restarting `slr web` forgets the job log (the review database keeps everything).
* Tested live on 2026-12-09 with `qwen3.5:9b` on Ollama: `slr topic "fake review detection"` drafted the protocol in about 15 s and found 449 records (390 papers after duplicates). The model's term proposals can drift (for example "astroturfing" also brings in Twitter-bot papers) and vocabulary mining can accept fragments; review `slr terms list` before a formal search.
* Page-1 metadata was checked on seven real PDFs (ACL-style proceedings, a Word-made journal article, a repository thesis cover, an Indonesian journal): all titles, DOIs, years and venues correct. Unusual layouts (title set smaller than the journal banner, scanned first pages) can still need `--title` / `--doi` / `--year` on `slr add-pdf`.
* Live API calls were tested with recorded responses; run `pytest -m live` on a machine with internet access. The OpenAlex query syntax used by term validation (Boolean `NOT`, semantic search with year filters) was checked against the live API on 2026-12-09.
* Term mining reads titles and abstracts only; Scopus/WoS/IEEE/ACM have no free API here, so their query strings are printed by `slr protocol queries` for you to run and import.
* Without an OpenAlex API key the free daily budget covers roughly one full expansion run (about 70 search requests); set `OPENALEX_API_KEY` for more.
* PDF parsing uses PyMuPDF heuristics. Complex multi-level headers and figure-embedded results may need a reviewer correction; the verifier rejects anything it cannot re-locate.
* The 12-aspect checklist and its critical questions live in `models.py` (`APPRAISAL_ASPECTS`, `ASPECT_FACTS`, `CRITICAL_QUESTIONS`). Machine ratings only report what the text states; novelty, literature review and methodological validity are never rated better than "partly" by the machine. Reviews made before v1.1 are migrated when opened: human ratings move to the new aspect names, machine ratings are regenerated by `slr appraise`.
* `slr gap suggest` (**Find research gaps** in `slr web`) reads every full text for the limitations, future work and shortcomings of earlier methods it states (rules, plus the local model when Ollama runs; each quote is re-found on its page), compares them across papers by theme, adds method weaknesses most papers share, and writes gap cards with the quotes behind them, a research question, a solution direction, a minimum experiment and a closure condition. The model may only cite evidence ids it was given; cards without them are dropped. Each card is marked needs review, and running it again replaces suggestions nobody has reviewed (`--keep` to add instead). Feasibility on the opportunity map uses the datasets and GPU you record in the protocol's `project_resources`.
* `slr agenda` ranks the open gap cards (strength, how many papers raise it, impact, feasibility) into research directions: novelty argument against the closest papers, research questions, method, evaluation plan, risks, datasets (checked against those named in the read papers) and candidate journals from `venues.json` (edit it or pass `--venues`). Quartiles change every year: each journal links to SCImago to check.
* `slr fetch-pdfs` downloads only open-access PDFs (arXiv and links the sources mark as open); publisher sites that block automated downloads are skipped and listed.
* Gate thresholds (kappa 0.6, recall 0.95, 3 databases, 90-day search freshness) are proposals; change them with `gate_config` in the `meta` table.
