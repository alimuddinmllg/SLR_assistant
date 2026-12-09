"""Submission-ready gate: eight checks that turn "publishable quality" into something enforceable.

The gate never blocks exporting a draft; it only withholds the submission-ready label and
lists exactly what is missing. Thresholds are proposals to confirm with target venues.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from .appraisal import final_ratings
from .claims import traceability
from .db import Store
from .export.prisma import flow_counts
from .models import ASPECT_KEYS
from .screening import best_kappa
from .search.normalize import norm_doi, norm_title

DEFAULTS = {"min_databases": 3, "min_recall": 0.95, "min_kappa": 0.6, "max_search_age_days": 90}


def meta_get(store: Store, key: str, default: Any = None) -> Any:
    v = store.scalar("SELECT value FROM meta WHERE key=?", (key,))
    return default if v is None else json.loads(v)


def meta_set(store: Store, key: str, value: Any) -> None:
    store.execute("INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)", (key, json.dumps(value)))


def gold_recall(store: Store) -> dict[str, Any] | None:
    """Gold set = known-eligible papers (DOIs or titles). Recall = share found by the searches."""
    gold = meta_get(store, "gold_set")
    if not gold:
        return None
    recs = store.query("SELECT doi, title FROM record")
    dois = {r["doi"] for r in recs if r["doi"]}
    titles = {norm_title(r["title"]) for r in recs}
    found: list[str] = []
    missed: list[str] = []
    for g in gold:
        d = norm_doi(g)
        hit = (d in dois) if d else (norm_title(g) in titles)
        (found if hit else missed).append(g)
    return {"n": len(gold), "found": len(found), "recall": len(found) / len(gold), "missed": missed}


def run_gate(store: Store, now: datetime | None = None, **overrides: Any) -> dict[str, Any]:
    cfg = {**DEFAULTS, **(meta_get(store, "gate_config") or {}), **overrides}
    now = now or datetime.now(timezone.utc)
    checks: list[dict[str, Any]] = []

    def add(n: int, name: str, ok: bool, detail: str) -> None:
        checks.append({"n": n, "check": name, "passed": bool(ok), "detail": detail})

    # 1 protocol registered
    p = store.one("SELECT * FROM protocol_version WHERE frozen=1 ORDER BY version LIMIT 1")
    reg = (p or {}).get("content", {}).get("registration") if p else None
    first_search = store.scalar("SELECT min(executed_at) FROM search_run WHERE kind='database' AND status='ok'")
    frozen_before = bool(p and first_search and p["frozen_at"] <= first_search)
    dev = store.scalar("SELECT count(*) FROM deviation") or 0
    add(1, "Protocol registered", bool(p and reg and frozen_before),
        f"frozen v{p['version']}, registration {reg or 'missing'}, frozen before first search: {frozen_before}, "
        f"{dev} deviations listed" if p else "protocol not frozen")

    # 2 search breadth
    srcs = {r["source"] for r in store.query("SELECT DISTINCT source FROM search_run WHERE kind='database' AND status='ok'")}
    kinds = {r["kind"] for r in store.query("SELECT DISTINCT kind FROM search_run WHERE status='ok'")}
    snow = {"snowball_backward", "snowball_forward"} <= kinds
    add(2, "Search breadth", len(srcs) >= cfg["min_databases"] and snow,
        f"{len(srcs)} databases ({', '.join(sorted(srcs)) or 'none'}); backward+forward snowballing: {snow}")

    # 3 search recall on gold set
    gr = gold_recall(store)
    add(3, "Search recall", bool(gr and gr["recall"] >= cfg["min_recall"]),
        "no gold set recorded (`slr gate gold`)" if not gr else
        f"{gr['found']}/{gr['n']} gold papers found (recall {gr['recall']:.2f}, need {cfg['min_recall']:.2f})"
        + (f"; missed: {', '.join(gr['missed'][:5])}" if gr["missed"] else ""))

    # 4 dual screening
    kp = best_kappa(store, "title_abstract")
    add(4, "Dual screening", bool(kp and kp["kappa"] is not None and kp["kappa"] >= cfg["min_kappa"] and kp["n"] >= 20),
        "fewer than two human screeners" if not kp else
        f"kappa {kp['kappa']:.2f} on {kp['n']} reports ({' vs '.join(kp['reviewers'])}); need ≥{cfg['min_kappa']} on ≥20"
        if kp["kappa"] is not None else "no overlapping decisions")

    # 5 every included study appraised, each rating with locator, human-reviewed
    flow = flow_counts(store)
    missing = []
    for sid in flow["included"]["study_ids"]:
        fr = final_ratings(store, sid)
        for a in ASPECT_KEYS:
            r = fr.get(a)
            if r is None or r["source"] in ("auto", "human_conflict"):
                missing.append(f"study {sid}:{a}")
            elif r["rating"] in ("met", "partly", "not_met") and not r["evidence_ids"]:
                missing.append(f"study {sid}:{a} (no locator)")
    n_inc = flow["included"]["studies"]
    add(5, "Every study appraised", n_inc > 0 and not missing,
        f"{n_inc} included studies; {len(missing)} aspect ratings missing human review or locator"
        + (f": {', '.join(missing[:6])}" if missing else ""))

    # 6 every claim verified by a human and traceable
    tr = traceability(store, require_human=True)
    add(6, "Every claim verified", tr["approved_claims"] > 0 and tr["share"] == 1.0,
        f"{tr['traceable']}/{tr['approved_claims']} approved claims fully human-confirmed with locators")

    # 7 fresh search
    last = store.scalar("SELECT max(executed_at) FROM search_run WHERE kind='database' AND status='ok'")
    age = (now - datetime.fromisoformat(last)).days if last else None
    add(7, "Fresh search", age is not None and age <= cfg["max_search_age_days"],
        f"last database search {age} days ago (limit {cfg['max_search_age_days']})" if age is not None else "no search run")

    # 8 open data package
    pkg = meta_get(store, "data_package")
    add(8, "Open data package", bool(pkg and pkg.get("doi")),
        f"package {pkg.get('path')} with DOI {pkg.get('doi') or 'missing'}" if pkg else "no package exported (`slr export bundle`)")

    if flow["checks"]:
        checks.append({"n": 0, "check": "PRISMA counts reconcile", "passed": False, "detail": "; ".join(flow["checks"])})
    passed = all(c["passed"] for c in checks)
    return {"submission_ready": passed, "checks": checks, "config": cfg}
