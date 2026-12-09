"""Deterministic term variants and matching: spelling, number, compounds, acronyms, redundancy.

Nothing here needs the network or a model, so it is the part of expansion that always runs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

# British <-> American spellings that matter in ML/CS abstracts (whole-word swaps).
SPELLING_PAIRS = [
    ("defence", "defense"), ("defences", "defenses"), ("offence", "offense"), ("behaviour", "behavior"),
    ("behavioural", "behavioral"), ("modelling", "modeling"), ("modelled", "modeled"), ("labelled", "labeled"),
    ("labelling", "labeling"), ("analyse", "analyze"), ("analysed", "analyzed"), ("analysing", "analyzing"),
    ("centre", "center"), ("colour", "color"), ("licence", "license"), ("catalogue", "catalog"),
    ("travelling", "traveling"), ("signalling", "signaling"), ("artefact", "artifact"), ("artefacts", "artifacts"),
    ("favour", "favor"), ("honour", "honor"), ("grey", "gray"),
]
# -ise/-isation stems written with z in American English (whitelist: "noise", "precise" must not change).
_ISE_STEMS = ["optimi", "generali", "regulari", "normali", "tokeni", "characteri", "categori", "summari", "recogni",
              "organi", "minimi", "maximi", "randomi", "visuali", "prioriti", "utili", "anonymi", "saniti",
              "standardi", "parameteri", "personali", "speciali", "authori", "memori", "vectori", "binari",
              "discreti", "quanti", "locali", "customi", "initiali", "seriali", "emphasi", "legitimi",
              "operationali", "conceptuali", "contextuali", "weaponi", "criticis"]
_ISE_RE = re.compile(r"\b(" + "|".join(sorted({s.rstrip("sz") for s in _ISE_STEMS}, key=len, reverse=True))
                     + r")([sz])(e|es|ed|er|ers|ing|ation|ations|ability|able)\b")

# Closed / open / hyphenated compounds that search engines do NOT treat as the same token.
COMPOUNDS = [
    ("dataset", "data set"), ("datasets", "data sets"), ("jailbreak", "jail break"), ("finetuning", "fine-tuning"),
    ("pretraining", "pre-training"), ("pretrained", "pre-trained"), ("multimodal", "multi-modal"),
    ("multiagent", "multi-agent"), ("chatbot", "chat bot"), ("cybersecurity", "cyber security"),
    ("realworld", "real-world"), ("zeroshot", "zero-shot"), ("fewshot", "few-shot"), ("webpage", "web page"),
    ("webpages", "web pages"), ("codebase", "code base"), ("backdoor", "back door"), ("watermarking", "water marking"),
]

# Acronym -> expansions. Short acronyms (<3 letters) are never searched alone: too ambiguous.
ACRONYMS: dict[str, list[str]] = {
    "LLM": ["large language model"], "LLMs": ["large language models"], "NLP": ["natural language processing"],
    "RAG": ["retrieval-augmented generation"], "VLM": ["vision-language model"], "MLLM": ["multimodal large language model"],
    "LVLM": ["large vision-language model"], "CNN": ["convolutional neural network"], "RNN": ["recurrent neural network"],
    "GNN": ["graph neural network"], "LSTM": ["long short-term memory"], "ViT": ["vision transformer"],
    "DNN": ["deep neural network"], "GAN": ["generative adversarial network"], "RLHF": ["reinforcement learning from human feedback"],
    "XAI": ["explainable AI", "explainable artificial intelligence"], "OOD": ["out-of-distribution"],
    "OCR": ["optical character recognition"], "IPI": ["indirect prompt injection"], "XPIA": ["cross-prompt injection attack"],
    "MIA": ["membership inference attack"], "PEFT": ["parameter-efficient fine-tuning"], "DPO": ["direct preference optimization"],
    "SLR": ["systematic literature review"], "IDS": ["intrusion detection system"], "PDF": ["portable document format"],
    "AI": ["artificial intelligence"], "ML": ["machine learning"], "DL": ["deep learning"], "RL": ["reinforcement learning"],
}
SAFE_ACRONYM_MIN = 3


def norm(term: str) -> str:
    """Comparison key: lower case, hyphens/underscores as spaces, single spaces."""
    t = term.lower().replace("-", " ").replace("_", " ").replace("‐", " ").replace("‑", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def singular(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return word[:-3] + "y"
    if len(w) > 4 and re.search(r"(sses|xes|ches|shes)$", w):
        return word[:-2]
    if len(w) > 3 and w.endswith("s") and not re.search(r"(ss|us|is|ics|ous|sis)$", w):
        return word[:-1]
    return word


def plural(word: str) -> str:
    w = word.lower()
    if w.isupper() or not w.isalpha():
        return word
    if re.search(r"[^aeiou]y$", w):
        return word[:-1] + "ies"
    if re.search(r"(s|x|ch|sh)$", w):
        return word + "es"
    return word + "s"


def number_variant(term: str) -> str | None:
    """Singular <-> plural of the last word ('prompt injection' <-> 'prompt injections')."""
    words = term.split(" ")
    last = words[-1]
    if not last.isalpha() or last.isupper() or len(last) < 3:
        return None
    s = singular(last)
    other = s if s != last else plural(last)
    if other == last:
        return None
    return " ".join([*words[:-1], other])


def spelling_variants(term: str) -> list[str]:
    out: set[str] = set()
    low = term.lower()
    for a, b in SPELLING_PAIRS:
        for x, y in ((a, b), (b, a)):
            if re.search(rf"\b{x}\b", low):
                out.add(re.sub(rf"\b{x}\b", y, low))
    m = _ISE_RE.search(low)
    if m:
        swap = "z" if m.group(2) == "s" else "s"
        out.add(_ISE_RE.sub(lambda mm: mm.group(1) + swap + mm.group(3), low))
    return sorted(out - {low})


def compound_variants(term: str) -> list[str]:
    low = term.lower()
    out = set()
    for a, b in COMPOUNDS:
        for x, y in ((a, b), (b, a)):
            if re.search(rf"\b{re.escape(x)}\b", low):
                out.add(re.sub(rf"\b{re.escape(x)}\b", y, low))
    return sorted(out - {low})


def acronym_variants(term: str) -> list[tuple[str, str]]:
    """(variant, kind) pairs: expansion of an acronym, or a safe acronym of an expansion."""
    out: list[tuple[str, str]] = []
    key = term.strip()
    for acro, exps in ACRONYMS.items():
        if key == acro or key.upper() == acro.upper() and key.isupper():
            out += [(e, "acronym_expansion") for e in exps]
        elif norm(key) in {norm(e) for e in exps} and len(acro.rstrip("s")) >= SAFE_ACRONYM_MIN:
            out.append((acro, "acronym"))
    return out


def lexical_variants(term: str) -> list[tuple[str, str]]:
    """All deterministic variants of one term, as (variant, kind)."""
    seen = {norm(term)}
    out: list[tuple[str, str]] = []

    def add(v: str, kind: str) -> None:
        if v and norm(v) not in seen:
            seen.add(norm(v))
            out.append((v, kind))

    for v in spelling_variants(term):
        add(v, "spelling")
    for v in compound_variants(term):
        add(v, "compound")
    for v, k in acronym_variants(term):
        add(v, k)
    # Singular/plural forms are not added: OpenAlex stems, and the local matcher tolerates them.
    # `lint` reports terms whose plural matters for sources that do not stem.
    return out


# ------------------------------------------------------------------ phrase containment

_SUFFIXES = ("izations", "isations", "ization", "isation", "ations", "ation", "ings", "ing", "ions", "ion",
             "ers", "ors", "er", "or", "ies", "ed", "es", "s")


def stem(word: str) -> str:
    """Light suffix stripping so detect/detection/detector/detecting compare equal (like OpenAlex stemming)."""
    w = word.lower()
    for suf in _SUFFIXES:
        if len(w) - len(suf) >= (3 if suf == "s" else 4) and w.endswith(suf) and not w.endswith("ss"):
            w = w[: -len(suf)]
            if suf == "ies":
                w += "y"
            break
    if len(w) > 4 and w.endswith("e"):  # defense/defenses, guide/guides compare equal
        w = w[:-1]
    return w


@lru_cache(maxsize=50000)
def _stemmed(text_norm: str) -> str:
    return " " + " ".join(stem(w) for w in text_norm.split()) + " "


def contains_phrase(text_norm: str, term: str) -> bool:
    """Whole-word phrase match on normalised text after light stemming of every word."""
    t = norm(term)
    if not t:
        return False
    return (" " + " ".join(stem(w) for w in t.split()) + " ") in _stemmed(text_norm)


def covered_by(term: str, block: Iterable[str]) -> str | None:
    """Return the block term that already matches everything `term` matches (phrase containment).

    'indirect prompt injection' is covered by 'prompt injection': every record containing the
    longer phrase also contains the shorter one, so adding it changes nothing.
    """
    t = norm(term)
    for other in block:
        o = norm(other)
        if o and o != t and contains_phrase(t, other) and len(o) < len(t):
            return other
    return None


# ------------------------------------------------------------------ thesaurus

@lru_cache(maxsize=1)
def builtin_thesaurus() -> list[dict[str, Any]]:
    data = json.loads(resources.files("slr_assistant.terms").joinpath("thesaurus.json").read_text(encoding="utf-8"))
    return list(data["concepts"])


def load_thesaurus(extra: str | Path | None = None) -> list[dict[str, Any]]:
    concepts = list(builtin_thesaurus())
    if extra:
        data = json.loads(Path(extra).read_text(encoding="utf-8"))
        concepts = list(data.get("concepts", data if isinstance(data, list) else [])) + concepts
    return concepts


RELATIONS = ("synonyms", "narrower", "related", "broader")


def thesaurus_matches(term: str, concepts: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """(candidate, relation, concept) for every concept whose synonyms include `term`."""
    key = norm(term)
    out: list[tuple[str, str, str]] = []
    for c in concepts:
        syns = {norm(s) for s in c.get("synonyms", [])} | {norm(c.get("concept", ""))}
        if key not in syns:
            continue
        for rel in RELATIONS:
            for cand in c.get(rel, []):
                if norm(cand) != key:
                    out.append((cand, rel.rstrip("s") if rel == "synonyms" else rel, c.get("concept", "")))
    return out
