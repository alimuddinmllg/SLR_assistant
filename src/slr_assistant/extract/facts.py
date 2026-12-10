"""Task-specific fact extraction from the sections where each fact normally lives.

Split and leakage cues come from data/experiment sections, novelty claims from the
introduction/related work, artefact links from anywhere. Every fact keeps the verbatim
sentence and page as its locator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .metrics import split_sentences

ANY = ("abstract", "introduction", "related_work", "method", "data", "experiments", "results", "discussion",
       "limitations", "conclusion", "appendix", "other", "front_matter")


@dataclass(frozen=True)
class Cue:
    field: str  # fact field, usually an appraisal aspect key or a passport key
    polarity: str  # "positive" | "partial" | "negative" | "info"
    pattern: str
    sections: tuple[str, ...] = ANY


CUES: list[Cue] = [
    # claim / scope
    Cue("claim_scope", "positive", r"\b(we (propose|present|introduce)|this (paper|work) (proposes|presents|introduces)|"
        r"our (main )?contributions? (are|is|include))", ("abstract", "introduction")),
    Cue("novelty_claim", "info", r"\b(first (to|work|study|approach)|novel|state[- ]of[- ]the[- ]art|outperform|"
        r"to the best of our knowledge|unlike (prior|previous|existing))", ("abstract", "introduction", "related_work")),
    # positioning in the literature
    Cue("related_work", "positive", r"\b(prior|previous|earlier|existing) (work|studies|approaches|methods) (have|has|"
        r"focus|propose|use|rely|address)|\bin contrast to \w+ et al\.|\bunlike \w+ et al\.|\b\w+ et al\. \(\d{4}\) "
        r"(propose|present|introduce|use|show)", ("related_work", "introduction")),
    # data provenance
    Cue("data_provenance", "positive", r"\b(collected (from|via)|crawled|sourced from|obtained from|downloaded from|"
        r"version \d|v\d+\.\d+|released (in|on) \d{4}|snapshot|dataset consists of|corpus of)",
        ("data", "method", "experiments", "appendix")),
    Cue("dataset_bias", "positive", r"\b(class (im)?balance|imbalanced (data|classes|dataset)|class distribution|"
        r"(inter-?annotator|annotator) agreement|cohen'?s kappa|label(ling|ing)? noise|sampling bias|selection bias|"
        r"demographic|under-?represent|stratified (by|sampling))", ("data", "method", "experiments", "limitations",
                                                                       "discussion", "appendix")),
    Cue("dataset_size", "info", r"\b\d[\d,.]*\s?(k|K|M|thousand|million)?\s+(pdfs?|pdf files|documents|papers|samples|"
        r"examples|instances|files|prompts|pages)\b", ("abstract", "data", "method", "experiments", "appendix")),
    Cue("derived_variants", "info", r"\b(generated|created|derived|constructed|synthesi[sz]ed|produced|augmented) "
        r"(from|using|based on) (\d[\d,.]*\s?(k|K)?|the) (base|benign|seed|original|source|clean)?\s*"
        r"(documents|pdfs|papers|files|samples)", ("abstract", "data", "method", "experiments", "appendix")),
    # split
    Cue("split_unit", "positive", r"\bsplit (at|by|on) the (\w+[- ])?(document|paper|source|base|author|template|group|"
        r"family|domain|time)[- ]?(level)?|split (is|was|are|were) (made|performed|done|created) (at|on|by) the (\w+[- ])?"
        r"(document|paper|source|base|author|template|group|family|domain)|at the (base[- ])?(document|paper|source|"
        r"author|template) level|grouped split|group[- ]?k[- ]?fold|(no|without) (overlap|shared)\b.{0,60}"
        r"(between|across) (train|training)|splits? (are|were) (made|performed|done) (per|by|at)",
        ("data", "method", "experiments", "appendix")),
    Cue("split_ratio", "partial", r"\b(\d{2})\s*/\s*(\d{2})(\s*/\s*(\d{2}))?\s*(train|split|ratio|%)|train(ing)?[ /,-]+"
        r"(validation[ /,-]+)?test split|randomly (split|divided|partitioned)|\b(\d+|k)[- ]fold cross[- ]validation|"
        r"held[- ]out (test )?set", ("data", "method", "experiments", "appendix")),
    Cue("random_split", "negative", r"\brandom(ly)? (split|divided|partitioned|shuffled)", ("data", "method",
                                                                                              "experiments")),
    # leakage
    Cue("leakage", "positive", r"\b(near[- ]duplicate|de-?duplicat|leakage|contaminat|data overlap|no overlap|disjoint|"
        r"(fit|fitted|trained) (only )?on (the )?train(ing)? (set|split|data) only|minhash|simhash)",
        ("data", "method", "experiments", "appendix", "limitations", "discussion")),
    # independent test
    Cue("independent_test", "positive", r"\b(cross[- ]dataset|out[- ]of[- ](distribution|domain)|external (test|dataset|"
        r"validation)|independent (test|source|dataset|collection)|unseen (dataset|domain|sources?)|zero[- ]shot transfer|"
        r"held[- ]out (dataset|domain|source))", ("experiments", "results", "data", "discussion", "abstract")),
    # baselines
    Cue("baseline_fairness", "positive", r"\b(same (hyper-?parameter|training|tuning) (budget|protocol|setup)|tuned (all|each|"
        r"the) baselines?|re-?(implemented|trained|tuned) (the |all )?baselines?|baselines? (were|are) (re)?(tuned|trained) "
        r"(with|using|under) the same)", ("experiments", "results", "method", "appendix")),
    Cue("baselines_present", "partial", r"\b(baselines?|compared? (against|with|to)|competing (methods|approaches)|"
        r"prior (methods|detectors))", ("experiments", "results")),
    # metric/threshold
    Cue("metric_threshold", "positive", r"\b(threshold (of|=|is|was|set to|at)|decision threshold|operating point|"
        r"(macro|micro|weighted)[- ]averag|positive class (is|was)|we (define|report) (the )?(f1|precision|recall|"
        r"accuracy|metrics?) as)", ("experiments", "results", "method", "appendix")),
    # uncertainty
    Cue("uncertainty", "positive", r"(±|\+/-|standard deviation|std\.? dev|confidence interval|\b95% ci\b|bootstrap|"
        r"\b\d+ (random )?seeds\b|(averaged|mean) (over|across) \d+ (runs|seeds|folds)|p\s?[<=]\s?0?\.\d+|"
        r"statistically significant|significance test|mcnemar|wilcoxon|t-test)",
        ("results", "experiments", "appendix", "method")),
    # ablation
    Cue("ablations", "positive", r"\b(ablation|ablate|we remove (the|each)|without (the|our) \w+ (module|component|"
        r"feature|stage))", ("results", "experiments", "discussion", "appendix")),
    # robustness
    Cue("robustness", "positive", r"\b(adaptive (attack|adversar)|robust(ness)? (to|against|under|evaluation)|"
        r"distribution shift|perturbation|adversarial (example|attack|evaluation)|evasion|obfuscat)",
        ("results", "experiments", "discussion", "appendix")),
    # artefacts
    Cue("artifacts", "positive", r"(github\.com/[\w\-./]+|gitlab\.com/[\w\-./]+|huggingface\.co/[\w\-./]+|zenodo\.org/"
        r"[\w\-./]+|osf\.io/[\w\-./]+|code (and data )?(is|are) (publicly )?available|we release (our|the) (code|data|"
        r"dataset|models?))"),
    Cue("artifacts_promised", "partial", r"\b(will be (made )?(publicly )?(released|available)|upon (reasonable )?request|"
        r"available on request)"),
    # limitations
    Cue("generalisability", "positive", r"\b(limitations?|threats? to validity|may not generali[sz]e|does not generali[sz]e|"
        r"we leave .{0,40} (to|for) future work|is limited to|restricted to|our (study|evaluation) (only|is limited))",
        ("limitations", "discussion", "conclusion", "experiments", "results")),
    # passport hints
    Cue("eval_unit", "info", r"\b(document|page|chunk|sentence|pair|token)[- ]level (detection|classification|evaluation|"
        r"labels?|metrics?)", ("method", "data", "experiments", "results")),
    Cue("task_pairwise", "info", r"\b(pairwise|which of the two|pair of (documents|pdfs)|ranking (the|two))",
        ("method", "experiments", "results", "data")),
]

_COMPILED = [(c, re.compile(c.pattern, re.I)) for c in CUES]

_NUM_WORD = re.compile(r"(\d[\d,.]*)\s?(k|K|thousand|M|million)?")


def to_number(s: str) -> float | None:
    m = _NUM_WORD.match(s.strip())
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    mult = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6}.get(m.group(2) or "", 1)
    return v * mult


def extract_facts(sections: list[dict[str, Any]], pages: dict[int, str]) -> list[dict[str, Any]]:
    """sections: rows from the `section` table; pages: page_no -> page text. Returns fact dicts."""
    from ..registry import normalize_ws

    norm_pages = {p: normalize_ws(t) for p, t in pages.items()}
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for sec in sections:
        if sec["name"] == "references":
            continue
        for sent in split_sentences(sec["text"]):
            for cue, rx in _COMPILED:
                if sec["name"] not in cue.sections:
                    continue
                m = rx.search(sent)
                if not m:
                    continue
                key = (cue.field, sent)
                if key in seen:
                    continue
                seen.add(key)
                page = _locate(sent, norm_pages, sec["page_start"], sec["page_end"])
                fact: dict[str, Any] = dict(field=cue.field, value=m.group(0)[:200], snippet=sent[:600], page=page,
                                            conditions={"polarity": cue.polarity, "section": sec["name"]})
                if cue.field == "dataset_size":
                    n = to_number(m.group(0))
                    if n is not None:
                        fact["value"] = n
                        fact["conditions"]["unit_noun"] = m.group(0).split()[-1].lower()
                if cue.field == "derived_variants":
                    fact["conditions"].update(_variant_numbers(sent))
                out.append(fact)
    return out


def _variant_numbers(sent: str) -> dict[str, Any]:
    """'30,000 PDFs generated from 5,000 base documents' -> {'n_variants': 30000, 'n_base': 5000}."""
    m = re.search(r"(\d[\d,.]*\s?(?:k|K)?)\s+(?:\w+\s){0,3}?(?:pdfs?|documents|files|samples|variants)\b.{0,80}?"
                  r"(?:from|using|based on)\s+(\d[\d,.]*\s?(?:k|K)?)", sent, re.I)
    if not m:
        m2 = re.search(r"(?:from|using|based on)\s+(\d[\d,.]*\s?(?:k|K)?)", sent, re.I)
        return {"n_base": to_number(m2.group(1))} if m2 else {}
    return {"n_variants": to_number(m.group(1)), "n_base": to_number(m.group(2))}


def _locate(sentence: str, norm_pages: dict[int, str], start: int, end: int) -> int | None:
    from ..registry import normalize_ws

    s = normalize_ws(sentence)
    probe = s[:80]
    for p in range(start, end + 1):
        if p in norm_pages and probe in norm_pages[p]:
            return p
    # sentence crossing a page break: use its tail
    tail = s[-60:]
    for p in range(start, end + 1):
        if p in norm_pages and tail in norm_pages[p]:
            return p
    # spaces may differ around line breaks
    nospace = probe.replace(" ", "")
    for p in range(start, end + 1):
        if p in norm_pages and nospace in norm_pages[p].replace(" ", ""):
            return p
    return None
