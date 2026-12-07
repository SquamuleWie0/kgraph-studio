"""L2: phrase graph construction from extracted triples.

Node space (string ids):
    "p:<pid>"     paragraph node
    "q:<norm>"    phrase node (norm = normalized surface form)

Edges (weights feed PPR directly — unweighted edges would degenerate the walk):
    contains      para -> phrase 1.0, phrase -> para 0.5   (derived, not LLM)
    title         para -> its own title phrase, same as contains; guarantees every
                  paragraph is reachable even if extraction found nothing
    triple        phrase <-> phrase, weight = number of *distinct chunks* that
                  produced the pair (independent confirmations, not raw counts)
    synonym       phrase <-> phrase when embedding cosine >= 0.90, capped at 3
                  neighbours per phrase (merges surface variants like "(Film)")

Saved to data/index/graph.json. Rebuildable at any time; the expensive part
(triple extraction) is cached separately.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np


def norm_phrase(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().strip()
    s = re.sub(r"\((?:film|movie|song|album|novel|book|tv series|series|band)\)", "", s)
    # Python's Unicode-aware \w preserves CJK letters as well as Latin names.
    s = re.sub(r"[^\w' ]+", " ", s, flags=re.UNICODE)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build(chunks_path: Path, paragraphs_path: Path, extract_cache: Path, out_path: Path,
          embed_model: str, synonym_threshold: float = 0.90, synonym_cap: int = 3,
          extract_version: str | None = None, min_cache_hit: float = 0.90) -> dict:
    from .extract import VERSION as EXTRACT_VERSION

    version = extract_version or EXTRACT_VERSION
    chunks = [json.loads(l) for l in chunks_path.open(encoding="utf-8")]
    titles = {r["pid"]: r["title"] for r in map(json.loads, paragraphs_path.open(encoding="utf-8"))}
    triples_by_chunk: dict[str, list] = {}
    if extract_cache.exists():
        for line in extract_cache.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                triples_by_chunk[row["k"]] = row["triples"]

    import hashlib

    def key(text: str) -> str:
        # Must match Extractor._key exactly, including the version prefix.
        return hashlib.sha1(f"{version}|{text}".encode()).hexdigest()[:16]

    # A version mismatch used to be silent: every lookup missed, every chunk fell
    # back to [], and the build wrote a 9k-node graph with no triples at all.
    hits = sum(1 for c in chunks if key(c["text"]) in triples_by_chunk)
    hit_rate = hits / max(1, len(chunks))
    if hit_rate < min_cache_hit:
        raise ValueError(
            f"extract cache coverage {hits}/{len(chunks)} = {hit_rate:.1%} is below "
            f"{min_cache_hit:.0%}. Cache {extract_cache} was probably built with a "
            f"different prompt version than {version!r}. Re-run `kgrag extract "
            f"--extract-version {version}` or pass the matching --extract-version."
        )

    # ---- phrase registry ----
    phrase_ids: dict[str, str] = {}          # norm -> node id (display form kept)
    display: dict[str, str] = {}
    chunk_phrases: dict[str, set[str]] = {}  # chunk_id -> set of norm phrases
    triple_weight: dict[tuple[str, str], float] = {}  # (norm_s, norm_o) -> distinct chunks
    # labelled triples are kept alongside the unlabelled edges: PPR needs the
    # undirected weight, but relation-constrained seeding needs the predicate
    relations: set[tuple[str, str, str]] = set()
    evidence: dict[tuple[str, str, str], dict[str, object]] = {}

    for c in chunks:
        found: set[str] = set()
        for s, r, o in triples_by_chunk.get(key(c["text"]), []):
            ns, no = norm_phrase(s), norm_phrase(o)
            nr = norm_phrase(r)
            if not ns or not no or ns == no:
                continue
            for n, disp in ((ns, s), (no, o)):
                if n not in phrase_ids:
                    phrase_ids[n] = f"q:{n}"
                    display[n] = disp
                found.add(n)
            if nr:
                relations.add((ns, nr, no))
                item = evidence.setdefault((ns, nr, no), {"chunks": [], "pids": []})
                item["chunks"].append(c["chunk_id"])
                if c["pid"] not in item["pids"]:
                    item["pids"].append(c["pid"])
            pair = (ns, no) if ns < no else (no, ns)
            triple_weight[pair] = triple_weight.get(pair, 0.0) + 1.0
        chunk_phrases[c["chunk_id"]] = found

    # paragraph -> its chunks (pid may own several chunks after splitting)
    para_chunks: dict[str, list[str]] = {}
    for c in chunks:
        para_chunks.setdefault(c["pid"], []).append(c["chunk_id"])

    # ---- edges ----
    adj: dict[str, dict[str, float]] = {}

    def edge(u: str, v: str, w: float) -> None:
        adj.setdefault(u, {})
        adj[u][v] = max(adj[u].get(v, 0.0), w)

    pids = sorted(para_chunks)
    for pid in pids:
        pnode = f"p:{pid}"
        phrase_nodes = {phrase_ids[n] for cid in para_chunks[pid] for n in chunk_phrases.get(cid, set())}
        for qnode in phrase_nodes:
            edge(pnode, qnode, 1.0)   # para mentions phrase
            edge(qnode, pnode, 0.5)   # phrase back-pointer, weaker
        # title keeps every paragraph reachable
        tnorm = norm_phrase(titles.get(pid, ""))
        if tnorm:
            edge(pnode, f"q:{tnorm}", 1.0)
            edge(f"q:{tnorm}", pnode, 0.5)

    for (ns, no), w in triple_weight.items():
        edge(phrase_ids[ns], phrase_ids[no], w)
        edge(phrase_ids[no], phrase_ids[ns], w)

    try:
        if os.getenv("KG_WEB_DISABLE_DENSE", "").lower() in {"1", "true", "yes"}:
            n_syn = 0
        else:
            n_syn = _synonym_edges(adj, phrase_ids, display, embed_model, synonym_threshold, synonym_cap)
    except Exception:
        # Entity/relation extraction remains useful when the optional local
        # embedding model is unavailable. Synonym edges can be rebuilt later.
        n_syn = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"adjacency": adj, "display": display,
                    "relations": sorted(relations),
                    "tripleEvidence": [
                        {"subject": s, "relation": r, "object": o,
                         "chunkIds": list(item["chunks"]), "pids": list(item["pids"]),
                         "supportCount": len(item["chunks"]),
                         "confidence": round(min(0.99, 0.55 + 0.1 * min(4, len(item["chunks"]))), 2)}
                        for (s, r, o), item in sorted(evidence.items())
                    ]}, ensure_ascii=False),
        encoding="utf-8")
    return {
        "extract_version": version,
        "cache_hit_rate": round(hit_rate, 4),
        "paragraphs": len(pids),
        "phrases": len(phrase_ids),
        "triple_edges": len(triple_weight),
        "synonym_edges": n_syn,
        "labelled_triples": len(relations),
        "total_nodes": len({**adj, **{v: {} for nbrs in adj.values() for v in nbrs}}),
        "file": str(out_path),
    }


def _synonym_edges(adj: dict, phrase_ids: dict, display: dict, embed_model: str,
                   threshold: float, cap: int) -> int:
    """Cosine >= threshold pairs become undirected edges. Blockwise matmul; the
    cap keeps high-degree hubs (dates, generic nouns) from swallowing the walk."""
    from ..dense import DenseIndex

    norms = list(phrase_ids)
    if len(norms) < 2:
        return 0
    dense = DenseIndex(embed_model)
    mat = dense.encode_docs([display[n] for n in norms])
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)

    best: dict[int, list[tuple[float, int]]] = {}
    B = 2048
    for i0 in range(0, len(norms), B):
        block = mat[i0 : i0 + B] @ mat.T
        for r in range(block.shape[0]):
            i = i0 + r
            row = block[r]
            row[i] = -1.0
            js = np.argwhere(row >= threshold).ravel()
            for j in js:
                best.setdefault(i, []).append((float(row[j]), int(j)))
    added = 0
    for i, pairs in best.items():
        pairs.sort(reverse=True)
        for _, j in pairs[:cap]:
            u, v = phrase_ids[norms[i]], phrase_ids[norms[j]]
            adj.setdefault(u, {})
            adj[u][v] = max(adj[u].get(v, 0.0), 1.0)
            adj.setdefault(v, {})
            adj[v][u] = max(adj[v].get(u, 0.0), 1.0)
            added += 1
    return added


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
