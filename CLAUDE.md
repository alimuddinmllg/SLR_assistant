# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```powershell
# Install (editable + dev deps)
pip install -e ".[dev]"

# Run all tests (~25 s)
pytest

# Run a single test file
pytest tests/test_protocol_db.py -v

# Run a single test by name
pytest tests/test_cli_e2e.py -k "test_full_workflow" -v

# Run live API tests (requires internet)
pytest -m live

# Lint
ruff check src tests

# Type-check
mypy src

# Run the demo (writes to demo_out/)
python examples\demo.py demo_out
```

Environment variables that affect behaviour:

| Var | Purpose |
|---|---|
| `SLR_DB` | Default database path (overridden by `--db`; default `review.slr.sqlite`) |
| `SLR_LLM_MODEL` | Ollama model name (default `qwen3.5:9b`) |
| `SLR_LLM_THINK` | `1` lets reasoning models think before answering (slower; default off) |
| `SLR_OFFLINE` | Set to skip online metadata lookups for local PDFs (tests set it) |
| `SLR_TLS` | `certifi` forces the bundled CA list instead of the OS store (truststore) |
| `SLR_LLM_BACKEND` | `auto` (default: Strata if it answers, else Ollama), `strata`, `openai` or `ollama` |
| `SLR_LLM_BASE_URL` | OpenAI-compatible server URL (default Strata, `http://127.0.0.1:8081/v1`) |
| `SLR_STRATA_AUTOSTART` | `0` stops the assistant starting Strata itself (default: starts it when the key is saved) |
| `SLR_STRATA_MODEL_PACK` / `SLR_STRATA_CONTEXT` | What Strata loads when started (default `Compact`, `64k`) |
| `SLR_LLM_API_KEY` | API key for that server, if it has one (also reads `STRATA_API_KEY`) |
| `OLLAMA_HOST` | Ollama base URL (default `http://127.0.0.1:11434`) |
| `OPENALEX_API_KEY` | OpenAlex API key (~10× daily budget; free at openalex.org) |
| `S2_API_KEY` | Semantic Scholar API key |
| `SLR_CONTACT_EMAIL` | Polite-pool email added to API requests (never logged) |
| `PYTHONUTF8` | Set to `1` on Windows to avoid encoding errors for ± symbols |

## Architecture

### Data model and persistence (`db.py`, `models.py`)

Each review lives in a single SQLite file (`*.slr.sqlite`). The `Store` class wraps all SQL access and appends every change to an `audit_log` table. The hierarchy is **Record → Report → Study**: raw search hits are records, deduplicated publications are reports, and merged preprint+journal pairs are studies. Every schema change requires bumping `SCHEMA_VERSION`.

`models.py` is the shared vocabulary module — all enums (`EvidenceStatus`, `Decision`, `Rating`, `GapStatus`, `Comparability`) and Pydantic models (`Protocol`, `ResultPassport`, `GapClaim`) live there so the CLI, store, and exporters agree on exact string values.

### Pipeline flow

`auto.py` (`slr auto`, web topic form with "whole review") runs `run_topic`, then `model_screen` (local model on rule-'unclear' records, still `reviewer='auto'` suggestions), `fetch_and_read` on `to_read` (never suggested excludes), `suggest_gaps`, `build_agenda`, both exports and `next_steps.md`. `paper.py` (`slr paper`, review-page button) writes the SLR paper draft: database facts + model sentences that must cite verified evidence ids; `Checker` removes uncited/unverifiable sentences and marks [CHECK] on numbers or wording not in the quotes; outputs docx/md/tex/bib, evidence sheet, `missing_papers.md`. `direction_paper.py` (`slr direction-paper N`, "Write paper draft" button per agenda direction on the findings page) writes a research-paper starting draft for one agenda direction with the same `paper.Checker` grounding: literature sections from verified quotes, agenda text shown as [PLAN], experiments/results left as [AUTHORS]; files `directionN_draft.*` and `directionN_evidence_sheet.csv`. `refine.py` (`slr refine`, "Polish and check a draft" on the review page) loads a draft's saved structure (`*_draft.json`, written by `paper.save_structure`) and, with the author's Academic Writing Refiner rules in `refine_rules/` (`core.md` always, modules from `modules.md` only when a step needs them; `SLR_REFINE_RULES` folder overrides), refines paragraph by paragraph (the model maps each revised sentence to the original sentences; code re-checks numbers/identifiers, author names, negations, hedges, residue and `Checker` support, restores any failing group, and re-attaches citations from the originals), writes `*_refined.*`, `_verify.md`, `_changes.csv`; audits claims (supported/partial/contradicted/unverified with code overrides) and prose (excerpts must exist in the draft); journal check (code checks + requirements quoted from the official guideline URL, otherwise unverified). `topic.py` (`slr topic`) chains steps 1–6 from a plain-language topic: the local model (or rules) drafts the protocol, then terms are expanded, all sources searched, deduplicated, ranked and screening suggestions written.

The stages run in this order; each writes to the SQLite store:

1. **Protocol** (`protocol.py`) — versioned `Protocol` object, freeze for formal mode, logged deviations
2. **Search terms** (`terms/`) — variant generation, thesaurus lookup, vocabulary mining from papers, live OpenAlex validation, PRESS lint, PRISMA-S report
3. **Search** (`search/connectors.py`, `search/run.py`) — OpenAlex, Semantic Scholar, arXiv, RIS/BibTeX import, snowballing; exact query strings are logged verbatim
4. **Dedup** (`dedup.py`) — DOI/arXiv auto-merge, fuzzy title candidates queued for human review
5. **Rank** (`ranking.py`) — five dimensions (relevance per RQ, recency, novelty, evidence strength, project potential), no combined score
6. **Screen** (`screening.py`) — machine suggestions + human decisions stored separately; Cohen's kappa via `kappa()`
7. **Ingest / PDF parse** (`ingest.py`, `pdf/parser.py`) — SHA-256-cached, section detection, table extraction, hidden-text and injection-pattern flagging; `pdf/metadata.py` reads title/authors/DOI/year/venue/type/abstract from page 1 (layout + text rules, then an OpenAlex/Crossref check that only fills gaps) for `slr add-pdf` / `slr explore`
8. **Extract** (`extract/pipeline.py`) — table metrics + text metrics → `evidence` table; every entry is re-verified at its locator before export
9. **LLM extraction** (`llm/`) — optional local model: `make_backend` picks Strata (OpenAI-compatible, `OpenAICompatBackend`) when it runs, else Ollama; model returns JSON only; application verifies every quoted snippet before accepting it
10. **Evidence Registry** (`registry.py`) — `add_evidence`, `verify_evidence`, `confirm_evidence`, `correct_evidence`; staleness propagates to all dependent claims/gaps/appraisals via the `dependency` table
11. **Appraisal** (`appraisal.py`) — the review team's 12-aspect checklist in `models.APPRAISAL_ASPECTS`; each aspect is rated from extracted facts (`models.ASPECT_FACTS`, fact names = `extract/facts.py` cue fields), judgement aspects capped at "partly"; `critical_questions()` adds `models.CRITICAL_QUESTIONS` plus paper-specific `reviewer_question` rows. Schema v2 migrates old aspect keys (`models.LEGACY_ASPECTS`). `fetch.py` (`slr fetch-pdfs`) downloads open-access PDFs then ingests/extracts/appraises; `gaps.suggest_gaps` calls `research_gaps.find_research_gaps`: per-paper limitation/future-work statements (evidence fields `limitation`, `future_work`, `prior_limitation`), cross-paper themes and appraisal weaknesses, then gap cards (schema v3 adds `gap_card.title` and `gap_card.detail`) drafted by the local model (evidence ids validated) or by rules; `agenda.py` (`slr agenda`) builds the gap × paper matrix and the ranked research agenda (stored in `meta` under `research_agenda`, exported as `research_agenda.md`; journals from `venues.json`)
12. **Compare / Gaps / Claims** (`compare.py`, `gaps.py`, `claims.py`) — comparability blocks, gap cards (PICO-style), synthesis claims with `[E…]` locators
13. **Gate** (`gate.py`) — 8 submission-ready checks; never blocks a draft export, only withholds the "submission-ready" label
14. **Export** (`export/`) — Jinja2 HTML report, CSV matrix, BibTeX, PRISMA 2020 SVG flow, PRISMA-S search log, AI-use statement, open-data bundle; `export/journal.py` (`slr export journal`, also run by the web report button) adds the PRISMA 2020 checklist, the characteristics table (LaTeX/Word/Markdown/CSV; the .docx is written by a small built-in writer, no python-docx), the risk-of-bias traffic-light SVG, the per-database search appendix and the data availability statement. It is kept apart from `report.py` on purpose

### Evidence integrity invariant

An evidence entry is only included in a final export if its `status` is `auto_verified` or `human_confirmed`. The verifier re-locates the value and snippet at the stored page/table/row/col coordinates; a mismatch (including a document SHA-256 change) sets status to `stale`. The `dependency` table prevents auto-delete of any evidence cited by a claim, gap card, or human appraisal.

### Formal vs Exploration mode

`Mode.FORMAL` enforces that a protocol is frozen before any `slr search` command runs, and that any subsequent protocol change is recorded as a deviation. `Mode.EXPLORATION` allows free iteration. Gate checks only issue a "submission-ready" verdict in formal mode with a registered protocol.

### Search term expansion (`terms/`)

Concept blocks are OR-within / AND-between. `slr terms expand` runs in order: (1) spelling/compound/acronym variants, (2) thesaurus (`terms/thesaurus.json`), (3) vocabulary mining from known+related papers, (4) optional Ollama proposals, (5) live OpenAlex validation of each candidate. Only terms that add on-topic records within budget are accepted. The full decision log is written by `slr terms report` for the PRISMA-S appendix.

### Web interface (`web/`)

`slr web` serves `web/app.py:create_app(workspace)` with uvicorn on 127.0.0.1. Each `*.slr.sqlite` in the workspace is a review (name = file stem, must be a slug). Long steps run as in-process background `Job`s (`run_jobs_inline=True` in tests). A middleware rejects non-local Host/Origin headers. Every page shares the menu in `base.html.j2` (pass `name` and `active`); the exported report is served at `/r/{name}/report` with `menu_bar.html.j2` injected. `/r/{name}/findings` and `/r/{name}/study/{sid}` show studies, comparison, gaps and the per-paper checklist with a rating form. Templates are in `web/templates/*.j2` (autoescaped; use the `tojson` filter for values inside `<script>`). Tests use FastAPI's TestClient with respx-mocked APIs and `StaticBackend`.

### CLI structure (`cli.py`)

Built with Typer. Sub-commands are grouped into sub-typers (`protocol`, `terms`, `screen`, `evidence`, `gap`, `claim`, `gate`, `export`). The database path comes from `--db` or `SLR_DB`; the `store()` helper reads whichever is set.

### Benchmarks (`bench/`)

`slr bench metadata` downloads open-access PDFs (arXiv, ACL Anthology, PLOS ONE via Crossref) with reference metadata into `.bench_cache/` (gitignored) and scores page-1 extraction with and without the online check. `slr bench screening` loads SYNERGY+ reviews through the `synergy-dataset` package (`pip install -e ".[bench]"`), drafts a protocol from each review title (rules, or `--llm`), then runs dedup, `rank_all` and `suggest` in scratch databases and reports AUC, WSS@95, recall@k and how many includes the suggestions would exclude. Results live in `benchmarks/` (`RESULTS.md` + json). Novelty in `ranking.py` uses an inverted index (`_nearest_prior`), pruning very common terms above 600 reports, so 7k-record reviews finish.

### Testing

`tests/conftest.py` defines session-scoped `pdfs` fixture (synthetic PDFs generated by `tests/pdfgen.py` using ReportLab) and a function-scoped `store` fixture with a pre-loaded protocol. Live API tests are marked `@pytest.mark.live` and excluded from the default run. HTTP calls to OpenAlex/S2/arXiv are mocked with `respx` in non-live tests.

Gate thresholds (kappa ≥ 0.6, recall ≥ 0.95, ≥ 3 sources, search freshness 90 days) are stored in the `meta` table under `gate_config` and can be changed per-review without editing code.
