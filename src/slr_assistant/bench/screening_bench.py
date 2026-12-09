"""How well relevance ranking and screening suggestions recover the studies real reviews included.

Data: SYNERGY+ (asreview/synergy-dataset, CC0 metadata from OpenAlex): title/abstract records
of published systematic reviews, labelled with the reviewers' final inclusion decision.
Abstracts are rebuilt from OpenAlex inverted indexes on this machine for evaluation only.

For each review the protocol is drafted from the review's title the same way `slr topic` does
(rules, or the local model with ``backend``), the records are loaded into a scratch review
database, ranked and given suggestions. Reported per review:

* ``auc``           probability an included study ranks above an excluded one (best RQ score),
* ``recall_at_10/20pct``  share of included studies in the top 10 % / 20 % of the ranking,
* ``wss_at_95``     work saved over sampling at 95 % recall (Cohen et al. 2006),
* ``suggest_*``     how the include / unclear / exclude suggestions treat included studies; the key
                    safety number is ``included_suggested_exclude`` (studies the tool would drop).
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..db import Store, now
from ..llm.backend import LLMBackend

Progress = Callable[[str], None]

DEFAULT_REVIEWS = ("Abgaz_2023", "Lewowski_2021", "Zakeri-Nasrabadi_2023a", "Adamo_2021", "Dornauer_2023",
                   "Appenzeller-Herzog_2019", "Donners_2021", "van_de_Schoot_2025")


def load_synergy(name: str) -> tuple[str, list[dict[str, Any]]]:
    """(review title, records with title/abstract/year/label) via the synergy-dataset package."""
    try:
        import truststore

        truststore.inject_into_ssl()  # the package uses `requests`; trust the OS store like the rest of the tool
    except ImportError:
        pass
    try:
        from synergy_dataset.base import Dataset, download_raw_subset
    except ImportError as e:  # optional dependency
        raise RuntimeError("install the benchmark extra: pip install -e \".[bench]\"") from e
    d = Dataset(name)
    try:
        recs = d.to_dict(vars=["title", "abstract", "publication_year"])
    except (FileNotFoundError, OSError):
        download_raw_subset(name)
        d = Dataset(name)
        recs = d.to_dict(vars=["title", "abstract", "publication_year"])
    meta = d.metadata if isinstance(d.metadata, dict) else {}
    title = (meta.get("publication") or {}).get("title") or name.replace("_", " ")
    out = []
    for oid, r in recs.items():
        if not r.get("title") or r.get("title") == "None":
            continue
        y = str(r.get("publication_year") or "")
        out.append({"openalex_id": oid, "title": r["title"], "abstract": None if r.get("abstract") in (None, "None")
                    else r["abstract"], "year": int(y) if y.isdigit() else None,
                    "label": str(r.get("label_included")) == "1"})
    return title, out


def _auc(scores: list[float], labels: list[bool]) -> float | None:
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    # rank-sum (Mann-Whitney) with ties counted half
    allv = sorted((s, y) for s, y in zip(scores, labels, strict=True))
    ranks: dict[float, float] = {}
    i = 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        ranks[allv[i][0]] = (i + j + 1) / 2
        i = j
    r_pos = sum(ranks[s] for s in pos)
    return round((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 4)


def ranking_metrics(scores: list[float], labels: list[bool]) -> dict[str, Any]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    n, n_pos = len(scores), sum(labels)
    found, needed95 = 0, None
    target = math.ceil(0.95 * n_pos)
    for k, i in enumerate(order, start=1):
        found += labels[i]
        if needed95 is None and found >= target:
            needed95 = k

    def recall_at(frac: float) -> float:
        k = max(1, int(round(frac * n)))
        return round(sum(labels[i] for i in order[:k]) / n_pos, 3) if n_pos else 0.0

    return {
        "auc": _auc(scores, labels),
        "recall_at_10pct": recall_at(0.10), "recall_at_20pct": recall_at(0.20), "recall_at_50pct": recall_at(0.50),
        "wss_at_95": round((n - (needed95 or n)) / n - 0.05, 3) if n_pos else None,
        "screened_for_95pct_recall": needed95,
    }


def evaluate_review(name: str, backend: LLMBackend | None = None, workdir: str | Path | None = None,
                    log: Progress = lambda s: None) -> dict[str, Any]:
    from .. import ranking as R
    from .. import screening as S
    from ..dedup import dedup
    from ..models import Mode
    from ..protocol import save_protocol
    from ..topic import draft_protocol

    title, recs = load_synergy(name)
    log(f"{name}: {len(recs)} records, {sum(r['label'] for r in recs)} included; review: {title[:80]}")
    tmp = Path(workdir or tempfile.mkdtemp(prefix="slr_bench_"))
    tmp.mkdir(parents=True, exist_ok=True)
    db = tmp / f"{name}.slr.sqlite"
    for f in tmp.glob(f"{name}.slr.sqlite*"):
        f.unlink()
    s = Store(db)
    try:
        s.init_project(name, Mode.EXPLORATION.value)
        proto, by = draft_protocol(title, backend, log=log)
        save_protocol(s, proto, note=f"benchmark: drafted from the review title by {by}")
        run = s.insert("search_run", source="synergy", query_sent=name, executed_at=now(), status="ok", kind="import",
                       n_results=len(recs))
        label_of: dict[str, bool] = {}
        with s.tx():
            for r in recs:
                s.conn.execute(
                    "INSERT INTO record(search_run_id, source, source_id, title, abstract, year, created_at) "
                    "VALUES (?,?,?,?,?,?,?)", (run, "synergy", r["openalex_id"], r["title"], r["abstract"], r["year"], now()))
                label_of[r["openalex_id"]] = r["label"]
        dedup(s)
        R.rank_all(s)
        sug = S.suggest(s)
        rows = s.query(
            "SELECT rec.source_id, rec.report_id, max(rs.score) AS score FROM record rec "
            "LEFT JOIN rank_score rs ON rs.report_id=rec.report_id AND rs.dimension='relevance' GROUP BY rec.id")
        scores = [max(0.0, r["score"] or 0.0) for r in rows]
        labels = [label_of[r["source_id"]] for r in rows]
        decisions = {r["report_id"]: r["decision"] for r in s.query(
            "SELECT report_id, decision FROM screening WHERE is_suggestion=1")}
        inc = [r for r, y in zip(rows, labels, strict=True) if y]
        out = {"review": name, "review_title": title, "protocol_by": by, "search_terms": proto.search_terms,
               "n": len(rows), "n_included": sum(labels), **ranking_metrics(scores, labels),
               "suggestions": sug,
               "included_suggested_include": sum(decisions.get(r["report_id"]) == "include" for r in inc),
               "included_suggested_unclear": sum(decisions.get(r["report_id"]) == "unclear" for r in inc),
               "included_suggested_exclude": sum(decisions.get(r["report_id"]) == "exclude" for r in inc)}
        out["suggestion_recall"] = round((out["included_suggested_include"] + out["included_suggested_unclear"])
                                         / max(1, out["n_included"]), 3)
        out["workload_cut"] = round(sug.get("exclude", 0) / max(1, len(rows)), 3)
        log(f"  AUC {out['auc']}  WSS@95 {out['wss_at_95']}  recall@20% {out['recall_at_20pct']}  "
            f"kept {out['suggestion_recall']:.0%} of includes while suggesting to exclude {out['workload_cut']:.0%}")
        return out
    finally:
        s.close()


def run(reviews: tuple[str, ...] = DEFAULT_REVIEWS, backend: LLMBackend | None = None,
        workdir: str | Path | None = None, log: Progress = lambda s: None) -> dict[str, Any]:
    per = []
    for name in reviews:
        try:
            per.append(evaluate_review(name, backend, workdir, log))
        except Exception as e:
            log(f"{name}: failed ({str(e)[:150]})")
            per.append({"review": name, "error": str(e)[:300]})
    ok = [p for p in per if "error" not in p and p.get("auc") is not None]

    def mean(k: str) -> float | None:
        vals = [p[k] for p in ok if p.get(k) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {"reviews": per, "mean": {k: mean(k) for k in ("auc", "wss_at_95", "recall_at_10pct", "recall_at_20pct",
                                                           "recall_at_50pct", "suggestion_recall", "workload_cut")}}
