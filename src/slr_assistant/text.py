"""Small, dependency-free text utilities: tokenisation, BM25, TF-IDF cosine."""

from __future__ import annotations

import math
import re
from collections import Counter

STOP = set(["a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "with", "by", "from", "as", "at", "is", "are", "was", "were", "be", "been", "this", "that", "these", "those", "it", "its", "into", "we", "our", "their", "they", "using", "use", "used", "via", "based", "between", "among", "over", "under", "than", "more", "most", "less", "can", "could", "may", "might", "also", "such", "which", "what", "how", "when", "where", "who", "whom", "do", "does", "did", "not", "no", "paper", "study", "approach", "method", "methods", "results", "result", "propose", "proposed", "show", "shows", "new", "towards", "toward"])


def tokens(text: str | None) -> list[str]:
    if not text:
        return []
    toks = re.findall(r"[a-z0-9][a-z0-9\-]*[a-z0-9]|[a-z0-9]", text.lower())
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        # light stemming: plural / -ing / -ed
        for suf in ("ings", "ing", "ies", "es", "s", "ed"):
            if len(t) > len(suf) + 3 and t.endswith(suf):
                t = t[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(t)
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.avgdl = (sum(len(d) for d in docs) / self.N) if self.N else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(d) for d in docs]

    def score(self, query: list[str], i: int) -> float:
        tf, dl = self.tf[i], len(self.docs[i])
        s = 0.0
        for q in set(query):
            if q not in tf:
                continue
            f = tf[q]
            s += self.idf.get(q, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
        return s


def tfidf_vectors(docs: list[list[str]]) -> list[dict[str, float]]:
    n = len(docs)
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    vecs = []
    for d in docs:
        tf = Counter(d)
        v = {t: (1 + math.log(c)) * math.log((1 + n) / (1 + df[t])) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    return vecs


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())
