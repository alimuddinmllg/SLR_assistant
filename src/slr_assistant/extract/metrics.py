"""Quantitative result extraction with its result passport (conditions).

Tables: every numeric cell under/next to a recognised metric header becomes an evidence
entry with page, table id, row/column index, row/column headers and caption-derived
conditions. Text: "F1 of 0.93 on X" style sentences become entries with the sentence as snippet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

METRICS: dict[str, tuple[str, ...]] = {
    "f1": ("f1", "f1-score", "f1 score", "f-1", "f-score", "f-measure", "f1@", "macro-f1", "micro-f1", "macro f1",
           "micro f1", "weighted f1"),
    "precision": ("precision", "prec", "prec."),
    "recall": ("recall", "rec.", "sensitivity", "tpr", "true positive rate", "detection rate"),
    "accuracy": ("accuracy", "acc", "acc."),
    "auroc": ("auroc", "auc", "roc-auc", "roc auc", "auc-roc"),
    "auprc": ("auprc", "pr-auc", "average precision", "ap"),
    "fpr": ("fpr", "false positive rate", "false-positive rate", "false alarm rate"),
    "fnr": ("fnr", "false negative rate", "miss rate"),
    "asr": ("asr", "attack success rate"),
    "mcc": ("mcc", "matthews"),
    "specificity": ("specificity", "tnr", "true negative rate"),
    "pairwise_accuracy": ("pairwise accuracy", "pair accuracy", "ranking accuracy", "pairwise acc"),
}
BOUNDED = {"f1", "precision", "recall", "accuracy", "auroc", "auprc", "fpr", "fnr", "asr", "specificity",
           "pairwise_accuracy"}
DEFINITIONS = ("macro", "micro", "weighted", "binary", "positive-class", "positive class", "samples")

_VAL = re.compile(r"^[*_\s(]*([-+]?\d+(?:\.\d+)?)\s*(%)?\s*(?:(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)|\((\d+(?:\.\d+)?)\))?[*_\s)†‡*]*$")


@dataclass
class MetricHit:
    metric: str
    value: float
    unit: str
    uncertainty: float | None
    raw: str


def canonical_metric(header: str) -> tuple[str | None, str | None]:
    h = header.lower().strip()
    h = re.sub(r"[↑↓()\[\]]", " ", h)
    h = re.sub(r"\s+", " ", h).strip()
    definition = next((d for d in DEFINITIONS if d in h), None)
    # longest alias first so "false positive rate" wins over "rate" style collisions
    best: tuple[int, str] | None = None
    for name, aliases in METRICS.items():
        for a in aliases:
            if len(a) <= 3:
                if re.search(rf"(^|[^a-z0-9]){re.escape(a)}($|[^a-z0-9])", h) and (best is None or len(a) > best[0]):
                    best = (len(a), name)
            elif a in h and (best is None or len(a) > best[0]):
                best = (len(a), name)
    return (best[1] if best else None), definition


def parse_value(cell: str, metric: str | None = None, header: str = "") -> MetricHit | None:
    c = cell.strip().replace("−", "-").replace(",", ".") if cell else ""
    c = re.sub(r"[*_†‡§¶]|\\textbf|[{}]", "", c).strip()  # bold markers, footnote daggers
    m = _VAL.match(c)
    if not m:
        return None
    v = float(m.group(1))
    pct = bool(m.group(2)) or "%" in header
    unc = m.group(3) or m.group(4)
    unit = "percent" if pct else "fraction"
    if metric in BOUNDED and not pct:
        if 1.0 < v <= 100.0:
            unit = "percent"
        elif v > 100.0 or v < 0:
            return None
    return MetricHit(metric or "", v, unit, float(unc) if unc else None, cell)


# ------------------------------------------------------------------- conditions / passport

_SPLIT = [("test", r"\btest(ing)? (set|split)\b|\bon the test\b"), ("validation", r"\bvalidation|\bdev(elopment)? set"),
          ("held_out", r"held[- ]out"), ("cross_validation", r"\b(\d+|k)[- ]fold\b|cross[- ]validation")]
_INDEP = [("cross_dataset", r"cross[- ]dataset|out[- ]of[- ]domain|external (test|dataset)|independent (test|source|dataset)|"
           r"unseen dataset|transfer(red)? to"), ("ood", r"out[- ]of[- ]distribution|\bood\b|distribution shift"),
          ("internal", r"\binternal\b|in[- ]distribution|same[- ]source|in[- ]domain")]
_UNIT = [("pair", r"\bpairs?\b|pairwise"), ("page", r"page[- ]level|per page"), ("chunk", r"chunk[- ]level|per chunk|chunks?"),
         ("sentence", r"sentence[- ]level"), ("document", r"document[- ]level|per document|per pdf|pdf[- ]level")]
_TASK = [("pairwise_ranking", r"pairwise|ranking|rank(s|ed)? the|pair ordering"),
         ("binary_classification", r"detect|classif|binary")]


def _first(patterns: list[tuple[str, str]], text: str) -> str | None:
    for name, pat in patterns:
        if re.search(pat, text, re.I):
            return name
    return None


def conditions_from_context(*texts: str | None) -> dict[str, Any]:
    t = " ".join(x for x in texts if x)
    cond: dict[str, Any] = {}
    if s := _first(_SPLIT, t):
        cond["split"] = s
    indep = [name for name, pat in _INDEP if re.search(pat, t, re.I)]
    if len(indep) == 1:
        cond["test_independence"] = indep[0]
    elif len(indep) > 1:  # e.g. a caption covering internal and cross-dataset columns: let the column decide
        cond["test_independence_candidates"] = indep
    elif cond.get("split") in ("test", "validation", "held_out", "cross_validation"):
        cond["test_independence"] = "internal"
    if s := _first(_UNIT, t):
        cond["eval_unit"] = s
    if s := _first(_TASK, t):
        cond["task"] = s
    m = re.search(r"threshold(?: of| =|=|:)?\s*([0-9]*\.?[0-9]+)", t, re.I)
    if m:
        cond["threshold"] = m.group(1)
    m = re.search(r"\b(?:on|for|using|of|from) (?:the )?([A-Z][\w\-.]*(?:\s(?:v|V)?\d+(?:\.\d+)?)?)"
                  r"(?: dataset| benchmark| corpus| test set| collection)", t)
    if not m:  # acronym-like names: "BIPIA benchmark", "CrackedPDFs v2 dataset"
        m = re.search(r"\b([A-Z][a-z]*[A-Z0-9][\w\-.]*(?:\s(?:v|V)?\d+(?:\.\d+)?)?) (?:dataset|benchmark|corpus)\b", t)
    if m and m.group(1).lower() not in ("the", "this", "our", "each", "every", "table", "figure"):
        cond["dataset"] = m.group(1)
    return cond


_CONDITION_WORDS = re.compile(
    r"\b(internal|in[- ]domain|in[- ]distribution|cross[- ]?dataset|cross|out[- ]of[- ](distribution|domain)|ood|"
    r"external|independent|test|testing|val|validation|dev|held[- ]?out|document|page|chunk|sentence|pair|level|"
    r"set|split|score|avg|average|mean)\b", re.I)


def _header_context(header: str, metric_aliases: tuple[str, ...]) -> str:
    """Header text with the metric alias removed, e.g. 'BIPIA F1' -> 'BIPIA'."""
    h = header
    for a in sorted(metric_aliases, key=len, reverse=True):
        h = re.sub(re.escape(a), " ", h, flags=re.I)
    for d in DEFINITIONS:
        h = re.sub(re.escape(d), " ", h, flags=re.I)
    h = re.sub(r"[↑↓()%\[\]\-:/]", " ", h)
    return re.sub(r"\s+", " ", h).strip()


def extract_table_metrics(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Return evidence dicts for one stored pdf_table row."""
    header: list[str] = table["header"]
    rows: list[list[str]] = table["rows"]
    caption = table.get("caption") or ""
    base_cond = conditions_from_context(caption)
    out: list[dict[str, Any]] = []
    col_metrics = [canonical_metric(h) for h in header]
    if any(m for m, _ in col_metrics[1:]):
        # metrics in columns, systems in rows (the common layout)
        for ri, row in enumerate(rows):
            if not row:
                continue
            row_head = row[0]
            for ci in range(1, min(len(row), len(header))):
                metric, definition = col_metrics[ci]
                if not metric:
                    continue
                hit = parse_value(row[ci], metric, header[ci])
                if not hit:
                    continue
                ctx = _header_context(header[ci], METRICS[metric])
                cond = dict(base_cond)
                col = conditions_from_context(ctx)
                if col.get("test_independence"):
                    cond.pop("test_independence_candidates", None)
                cond.update(col)
                rest = _CONDITION_WORDS.sub(" ", ctx).strip() if ctx else ""
                if rest and "dataset" not in cond and not re.fullmatch(r"[\d.%\s]*", rest):
                    cond["column_context"] = rest
                cond.update(metric=metric, model=row_head)
                if definition:
                    cond["metric_definition"] = definition
                if hit.uncertainty is not None:
                    cond["uncertainty"] = hit.uncertainty
                out.append(dict(field=metric, value=hit.value, unit=hit.unit, row_idx=ri, col_idx=ci,
                                row_header=row_head, col_header=header[ci], conditions=cond))
    else:
        # metrics in the first column, systems/datasets in header columns
        for ri, row in enumerate(rows):
            if not row:
                continue
            metric, definition = canonical_metric(row[0])
            if not metric:
                continue
            for ci in range(1, min(len(row), len(header))):
                hit = parse_value(row[ci], metric, row[0])
                if not hit:
                    continue
                cond = dict(base_cond)
                cond.update(metric=metric, model=header[ci])
                if definition:
                    cond["metric_definition"] = definition
                if hit.uncertainty is not None:
                    cond["uncertainty"] = hit.uncertainty
                out.append(dict(field=metric, value=hit.value, unit=hit.unit, row_idx=ri, col_idx=ci,
                                row_header=row[0], col_header=header[ci], conditions=cond))
    return out


_NAMES = (r"macro[- ]?f1|micro[- ]?f1|f1[- ]?score|f1|accuracy|precision|recall|auroc|auc|false[- ]positive rate|fpr|"
          r"attack success rate|asr|true positive rate|tpr|pairwise accuracy")
_CONNECT = (r"score|of|=|:|is|was|were|reaches|reached|achieves|achieved|at|to|rises|rose|drops|dropped|falls|fell|"
            r"increases|increased|decreases|decreased|improves|improved|only|just|about|approximately|around|above|"
            r"over|below|under|an?|the")
_TEXT_METRIC = re.compile(
    rf"(?P<name>{_NAMES})(?:\s*(?:[:=]|(?:\b(?:{_CONNECT})\b)|(?:[A-Z][\w\-]+)))" + r"{0,5}?\s*"
    r"(?P<val>\d+(?:\.\d+)?)(?![\d,]*,\d)\s*(?P<pct>%)?(?![\d.]*\s*(?:k\b|K\b|documents|pdfs|papers|samples|pairs|seeds|runs))"
    rf"|(?<![\d,.])(?P<val2>\d+(?:\.\d+)?)(?!,\d)\s*(?P<pct2>%)?\s+(?P<name2>{_NAMES})",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text)
    return [p.strip() for p in parts if len(p.strip()) > 15]


def extract_text_metrics(sentence: str) -> list[dict[str, Any]]:
    out = []
    for m in _TEXT_METRIC.finditer(sentence):
        name = m.group("name") or m.group("name2")
        val = m.group("val") or m.group("val2")
        pct = m.group("pct") or m.group("pct2")
        metric, definition = canonical_metric(name)
        if not metric:
            continue
        hit = parse_value(val + ("%" if pct else ""), metric)
        if not hit:
            continue
        cond = conditions_from_context(sentence)
        cond["metric"] = metric
        named = re.search(r"\bof\s+([A-Z][\w\-]+(?:\s[A-Z][\w\-]+)?)", m.group(0))
        if named:
            cond["model"] = named.group(1)
        if definition:
            cond["metric_definition"] = definition
        out.append(dict(field=metric, value=hit.value, unit=hit.unit, conditions=cond))
    return out
