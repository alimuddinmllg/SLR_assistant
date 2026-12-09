# Accuracy benchmarks (v1.0, run 2026-12-09)

Two benchmarks on public data, both reproducible with the `slr bench` commands. Raw per-item results are in the
JSON files next to this one.

## 1. PDF metadata from page 1

**Data.** 60 open-access PDFs with reference metadata from the publisher or index:
20 arXiv cs.CL preprints (January 2024, arXiv API), 20 ACL Anthology papers (RANLP 2023 and ACL 2022 long papers,
Anthology BibTeX), 20 PLOS ONE articles (January 2023, Crossref). A field is scored only when the reference has it
(ACL RANLP papers and arXiv preprints have no DOI; arXiv has no venue).

**Scoring.** Title: normalised edit similarity ≥ 95. First author: same surname. Year and DOI: exact.
Venue: token-set similarity ≥ 80.

```powershell
slr bench metadata -o benchmarks\metadata.json            # page only, then with the online check
```

### Page only (`--no-lookup`), before and after the v1.0 fixes

| Field | Before (v0.4) | v1.0 |
|---|---|---|
| Title | 98.3 % | **100 %** (60/60) |
| First author | 83.3 % | **88.3 %** (53/60) |
| Year | 93.3 % | **93.3 %** (56/60) |
| DOI | 66.7 % | **66.7 %** (20/30) |
| Venue | 47.5 % | **97.5 %** (39/40) |

| Set | Title | First author | Year | DOI | Venue |
|---|---|---|---|---|---|
| ACL | 100 % | 85 % | 95 % | 0 % (0/10) | 95 % |
| arXiv | 100 % | 80 % | 85 % | – | – |
| PLOS ONE | 100 % | 100 % | 100 % | 100 % | 100 % |

What the v1.0 fixes addressed (found by this benchmark): the venue in a "Citation: … PLoS ONE 18(1): e…" line
(PLOS venue 0 % → 100 %); a title containing the word "Copyright" being taken for a licence notice; author marks
such as ∗ and ☯ left on names; the "c⃝2022" copyright form; arXiv preprints dated by an unrelated date on the page
instead of the arXiv identifier.

Remaining misses, page only:
* **ACL 2022 DOIs (0/10)**: the PDFs do not print a DOI. The online check finds them by title (10/10 in the v0.4
  run below).
* **First author (7 misses)**: authors set side by side in several columns are not read (4), a superscript letter
  merged into a name ("Voraa"), and two papers whose equal-contribution order differs from the reference.
* **Year (4 misses)**: two arXiv PDFs without the arXiv stamp, one ACL PDF without its proceedings footer (the file's
  creation year 2025 was used), and one arXiv paper that prints its later journal date (2023 ACM TOSEM) while the
  reference has the preprint year.

### With the OpenAlex/Crossref check (default)

| Run | Title | First author | Year | DOI | Venue |
|---|---|---|---|---|---|
| v0.4 code, OpenAlex available | 98.3 % | 90.0 % | 95.0 % | **100 %** | **100 %** |
| v1.0 code, today | 100 % | 91.7 % | 93.3 % | 70.0 % | 97.5 % |

The second run is not a fair measure of the online check: OpenAlex's free daily budget (no API key) ran out during
it, so title lookups for the ACL papers failed (DOI lookups at Crossref still worked). v1.0 now stops at once on a
spent budget and says to set `OPENALEX_API_KEY`, instead of retrying. Rerun with a key for a clean number.

## 2. Ranking and screening suggestions (SYNERGY+)

**Data.** 8 reviews from the SYNERGY+ dataset (De Bruin et al.; title/abstract records with the reviewers' final
inclusion labels), chosen to mix software engineering, medicine and a methods review: 288 to 6,947 records each.

**Setup.** The hardest case for the tool: the protocol is drafted **from the review's title only**, without
hand-written terms, term expansion or seed papers. Records go through dedup, the five-dimension ranking and the
screening suggestions exactly as in a real review. Two runs: protocol drafted by rules, and by the local model
(`qwen3.5:9b` on Ollama, `--llm`).

**Metrics.** AUC of the relevance ranking; WSS@95 (share of screening saved at 95 % recall, minus 5 %);
recall after screening the top 10 % / 20 %; "includes kept": share of truly included papers that the suggestions
did *not* mark exclude; "suggested to exclude": share of all records marked exclude.

```powershell
pip install -e ".[bench]"
slr bench screening -o benchmarks\screening_rules.json
slr bench screening --llm -o benchmarks\screening_llm.json
```

| Review | Records | Incl. | AUC rules / LLM | WSS@95 rules / LLM | Includes kept rules / LLM | Suggested exclude rules / LLM |
|---|---|---|---|---|---|---|
| Abgaz 2023 (microservices) | 288 | 11 | 0.67 / **0.77** | 0.03 / **0.44** | 73 % / **100 %** | 20 % / 5 % |
| Lewowski 2021 (code smells) | 329 | 9 | **0.92** / 0.89 | **0.69** / 0.66 | 100 % / 100 % | 31 % / 11 % |
| Zakeri-Nasrabadi 2023 (smell datasets) | 627 | 9 | 0.92 / **0.93** | 0.61 / **0.71** | 100 % / 100 % | 42 % / 37 % |
| Adamo 2021 (process models) | 1,151 | 16 | **0.69** / 0.63 | **0.31** / 0.14 | **100 %** / 81 % | 20 % / 32 % |
| Dornauer 2023 (mobile web energy) | 259 | 5 | **0.94** / 0.92 | **0.81** / 0.73 | 100 % / 100 % | 36 % / 32 % |
| Appenzeller-Herzog 2019 (Wilson disease) | 582 | 8 | 0.71 / **0.81** | 0.04 / **0.49** | 75 % / **100 %** | 48 % / 8 % |
| Donners 2021 (emicizumab) | 119 | 14 | 0.65 / **0.80** | 0.06 / **0.37** | 100 % / 100 % | 9 % / 4 % |
| **Mean of these 7** | | | 0.78 / **0.82** | 0.36 / **0.51** | 92.5 % / **97.3 %** | 30 % / 19 % |
| van de Schoot 2025 (see below) | 6,947 | 100 | 0.44 / 0.40 | 0.02 / −0.01 | 30 % / 11 % | 58 % / 77 % |

**Reading the results.**
* With the local model drafting the protocol, the ranking puts included papers clearly above the rest (mean AUC
  0.82) and saves about half of the screening at 95 % recall (WSS@95 0.51), from a title alone.
* The suggestions are tuned to be safe: with model-drafted protocols they never marked an included paper "exclude"
  in 6 of 7 reviews, while taking 19 % of records off the pile on average. They are suggestions; a reviewer still
  decides, and `slr screen audit-sample` draws a sample from the bottom of the ranking for checking.
* Rule-drafted protocols are weaker when the title words are not the words the papers use (Abgaz, Appenzeller,
  Donners): run `slr terms expand` before screening, which this benchmark deliberately skips.
* **van de Schoot 2025 is a failure case, kept on purpose.** Its title ("The hunt for the last relevant paper:
  blending the best of humans and AI") describes the method of the review, not the topic its records were screened
  for, so a protocol drafted from it cannot work and the suggestions excluded most includes. Write the protocol by
  hand (or from the research questions) when the title does not name the topic. It also showed that novelty ranking
  was quadratic; v1.0 uses an inverted index, and the whole 8-review run (dedup, ranking, suggestions) now finishes in about 14 minutes.

## Limits of these benchmarks

* 60 PDFs from three publishers; scanned PDFs and non-English layouts are not covered here (the v0.3 check on
  seven real PDFs, including an Indonesian journal and a thesis cover, is described in the README).
* SYNERGY+ labels are final inclusions (after full text), so title/abstract screening tools are judged against a
  stricter target than they face in practice.
* Protocols drafted from titles only; real reviews add research questions, criteria, expanded terms and seed papers.
