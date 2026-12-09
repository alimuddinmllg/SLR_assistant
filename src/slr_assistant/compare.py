"""Cross-study comparison: result passports, comparability verdicts, coverage maps, conflicts.

To cover a large corpus without comparing every pair (1,000 papers = 499,500 pairs), results
are blocked by (task, metric, evaluation unit, test independence, dataset); only results inside
a block are compared, and results outside any shared block are reported as narrative-only.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

from .db import Store
from .models import Comparability, ResultPassport

USABLE = ("auto_verified", "human_confirmed")
CORE = ("task", "metric", "eval_unit", "test_independence")
CONDITIONAL_FIELDS = ("dataset_version", "split_level", "metric_definition", "threshold", "split")


def _norm(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    return s or None


def passport(e: dict[str, Any]) -> ResultPassport:
    c = dict(e.get("conditions") or {})
    data = {k: c.get(k) for k in ResultPassport.model_fields}
    data["metric"] = data.get("metric") or e.get("field")
    data["model"] = data.get("model") or e.get("row_header")
    if not data.get("dataset") and c.get("column_context"):
        data["dataset"] = c["column_context"]
    return ResultPassport(**{k: (None if v is None else str(v)) for k, v in data.items()})


def fraction(e: dict[str, Any]) -> float | None:
    try:
        v = float(e["value"])
    except (TypeError, ValueError):
        return None
    return v / 100.0 if e.get("unit") == "percent" else v


def compare(a: ResultPassport, b: ResultPassport) -> tuple[Comparability, list[str]]:
    reasons: list[str] = []
    for f in CORE:
        va, vb = _norm(getattr(a, f)), _norm(getattr(b, f))
        if va and vb and va != vb:
            reasons.append(f"{f} differs: {va} vs {vb}")
    da, db = _norm(a.dataset), _norm(b.dataset)
    if da and db and da != db:
        reasons.append(f"dataset differs: {da} vs {db}")
    if reasons:
        return Comparability.NARRATIVE, reasons
    conds: list[str] = []
    for f in (*CORE, "dataset"):
        va, vb = _norm(getattr(a, f)), _norm(getattr(b, f))
        if not va or not vb:
            conds.append(f"{f} not reported for {'both' if not va and not vb else ('A' if not va else 'B')}")
    for f in CONDITIONAL_FIELDS:
        va, vb = _norm(getattr(a, f)), _norm(getattr(b, f))
        if va != vb:
            conds.append(f"{f}: {va or 'not reported'} vs {vb or 'not reported'}")
    if conds:
        return Comparability.CONDITIONAL, conds
    return Comparability.DIRECT, ["same task, metric, unit, test independence, dataset, version, split and threshold"]


def metric_evidence(store: Store, study_ids: list[int] | None = None, metric: str | None = None) -> list[dict[str, Any]]:
    sql = f"SELECT * FROM evidence WHERE kind='metric' AND status IN {USABLE}"
    params: list[Any] = []
    if study_ids:
        sql += f" AND study_id IN ({','.join('?' * len(study_ids))})"
        params += study_ids
    if metric:
        sql += " AND field=?"
        params.append(metric)
    return store.query(sql + " ORDER BY study_id, id", params)


def block_key(p: ResultPassport) -> tuple[str, ...]:
    return tuple(_norm(getattr(p, f)) or "?" for f in (*CORE, "dataset"))


def comparison_blocks(store: Store, study_ids: list[int] | None = None, metric: str | None = None) -> list[dict[str, Any]]:
    """Group results into comparable blocks and give a verdict for each cross-study pair inside a block."""
    ev = metric_evidence(store, study_ids, metric)
    blocks: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for e in ev:
        blocks[block_key(passport(e))].append(e)
    out = []
    for key, items in blocks.items():
        studies = sorted({e["study_id"] for e in items})
        pairs = []
        if len(studies) > 1:
            # compare each study's entries to other studies' entries; bounded by block size, not corpus size
            for a, b in combinations(items, 2):
                if a["study_id"] == b["study_id"]:
                    continue
                verdict, why = compare(passport(a), passport(b))
                pairs.append({"a": a["id"], "b": b["id"], "verdict": verdict.value, "reasons": why})
        out.append({"key": dict(zip((*CORE, "dataset"), key, strict=True)), "studies": studies, "evidence_ids": [e["id"] for e in items],
                    "pairs": pairs})
    out.sort(key=lambda b: (-len(b["studies"]), str(b["key"])))
    return out


def conflicts(store: Store, min_spread: float = 0.10) -> list[dict[str, Any]]:
    """Same task/metric/dataset, clearly different results across studies, with recorded possible explanations."""
    ev = metric_evidence(store)
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for e in ev:
        p = passport(e)
        if not p.dataset or not p.metric:
            continue
        groups[(_norm(p.task) or "?", _norm(p.metric) or "?", _norm(p.dataset) or "?")].append(e)
    out = []
    for key, items in groups.items():
        by_study: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in items:
            by_study[e["study_id"]].append(e)
        if len(by_study) < 2:
            continue
        best = {s: max(es, key=lambda x: fraction(x) or -1) for s, es in by_study.items()}
        vals: dict[int, float] = {s: v for s, e in best.items() if (v := fraction(e)) is not None}
        if len(vals) < 2 or max(vals.values()) - min(vals.values()) < min_spread:
            continue
        explanations = []
        for f in ("dataset_version", "split", "split_level", "threshold", "metric_definition", "eval_unit",
                  "test_independence"):
            seen = {s: _norm(getattr(passport(e), f)) for s, e in best.items()}
            if len(set(seen.values())) > 1:
                explanations.append(f"{f}: " + ", ".join(f"study {s}={v or 'not reported'}" for s, v in seen.items()))
        if not explanations:
            explanations.append("no recorded difference in conditions: check labelling criteria and dataset preprocessing")
        out.append({"task": key[0], "metric": key[1], "dataset": key[2],
                    "values": {s: round(v, 4) for s, v in vals.items()},
                    "evidence_ids": [best[s]["id"] for s in vals], "explanations": explanations})
    return out


def coverage_map(store: Store, study_ids: list[int] | None = None) -> dict[str, Any]:
    """dataset x evaluation unit x evaluation condition (test independence) x task -> studies."""
    ev = metric_evidence(store, study_ids)
    cells: dict[tuple[str, str, str, str], set[int]] = defaultdict(set)
    for e in ev:
        p = passport(e)
        cells[(p.dataset or "unspecified", p.eval_unit or "unspecified", p.test_independence or "unspecified",
               p.task or "unspecified")].add(e["study_id"])
    rows = [{"dataset": k[0], "eval_unit": k[1], "condition": k[2], "task": k[3], "studies": sorted(v), "n": len(v)}
            for k, v in sorted(cells.items())]
    dims = {d: sorted({str(r[d]) for r in rows}) for d in ("dataset", "eval_unit", "condition", "task")}
    empty = []
    for cond in ("internal", "cross_dataset", "ood"):
        for unit in dims["eval_unit"] or ["unspecified"]:
            if not any(r["condition"] == cond and r["eval_unit"] == unit for r in rows):
                empty.append({"eval_unit": unit, "condition": cond})
    return {"cells": rows, "dimensions": dims, "uncovered": empty}
