"""Lexical retrieval. Pure-python BM25 (Okapi) so the baseline has zero extra deps.

Why BM25 at all: it is the only channel that reliably nails rare proper nouns
(entity names, product codes) that dense vectors smear away.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")

STOPWORDS = set(
    """a an the of in on at to for by with from as is are was were be been being
    and or but if then than that this these those it its his her their our your
    who whom whose which what when where why how did does do not no yes""".split()
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in TOKEN_RE.findall(text.lower()):
        if match[0] >= "\u3400":
            tokens.extend(match[i:i + 2] for i in range(len(match) - 1))
            if len(match) == 1:
                tokens.append(match)
        elif match not in STOPWORDS:
            tokens.append(match)
    return tokens


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs_tokens = [tokenize(d) for d in docs]
        self.n = len(docs)
        self.k1 = k1
        self.b = b
        self.avgdl = sum(len(t) for t in self.docs_tokens) / max(1, self.n)
        self.tf = [Counter(t) for t in self.docs_tokens]
        self.df: Counter = Counter()
        for toks in self.docs_tokens:
            self.df.update(set(toks))
        self.idf = {
            term: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for term, df in self.df.items()
        }

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        out = [0.0] * self.n
        for i in range(self.n):
            tf = self.tf[i]
            dl = len(self.docs_tokens[i])
            s = 0.0
            for term in q_terms:
                f = tf.get(term)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl))
                s += self.idf.get(term, 0.0) * f * (self.k1 + 1) / denom
            out[i] = s
        return out
