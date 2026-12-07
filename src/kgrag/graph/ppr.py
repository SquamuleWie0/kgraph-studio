"""L3: Personalized PageRank over the phrase graph.

p <- alpha * M @ p + (1 - alpha) * s

Implemented over adjacency dicts (not a dense matrix): the graph is sparse and
a 100k-node dense matrix costs 80GB. Two design notes that matter:

1. Edge weights must be the *fused* weights. Passing unweighted edges degenerates
   PPR into a uniform random walk and throws away the three-edge design.
2. Seeds carry (1 - alpha) mass every iteration, which is what makes it
   "personalized": the walker keeps being teleported back to the query anchors.
"""

from __future__ import annotations

import numpy as np
from collections import defaultdict


def personalize(
    adjacency: dict[str, dict[str, float]],
    seeds: dict[str, float],
    alpha: float = 0.85,
    iters: int = 50,
    tol: float = 1e-8,
) -> dict[str, float]:
    """Return a probability distribution over nodes.

    adjacency: node -> {neighbor: weight}  (out-edges, directed)
    seeds:     node -> weight (will be normalised to sum 1)
    """
    total_seed = sum(w for w in seeds.values() if w > 0)
    if total_seed <= 0:
        return {}
    seed_dist = {n: w / total_seed for n, w in seeds.items() if w > 0}

    nodes = set(adjacency) | set(seed_dist)
    for nbrs in adjacency.values():
        nodes.update(nbrs)

    out_weight = {n: sum(adjacency.get(n, {}).values()) for n in nodes}
    p = dict(seed_dist)
    for n in nodes:
        p.setdefault(n, 0.0)

    for _ in range(iters):
        nxt = defaultdict(float)
        for u, pu in p.items():
            if pu <= 0:
                continue
            nbrs = adjacency.get(u)
            if not nbrs:
                continue
            denom = out_weight[u]
            if denom <= 0:
                continue
            scale = alpha * pu / denom
            for v, w in nbrs.items():
                nxt[v] += scale * w
        for s, w in seed_dist.items():
            nxt[s] += (1 - alpha) * w

        # dangling mass (nodes with no out-edges) is redistributed to seeds,
        # otherwise the distribution silently loses probability every iteration
        deficit = 1.0 - sum(nxt.values())
        if deficit > 0:
            for s, w in seed_dist.items():
                nxt[s] += deficit * w

        delta = sum(abs(nxt.get(n, 0.0) - p.get(n, 0.0)) for n in nodes)
        p = dict(nxt)
        if delta < tol:
            break

    return dict(p)


def prune(scores: dict[str, float], rel_cut: float = 0.10, top_k: int | None = None) -> list[tuple[str, float]]:
    """Keep nodes above rel_cut * max_energy, then optionally cap by count."""
    if not scores:
        return []
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    floor = ranked[0][1] * rel_cut
    kept = [(n, s) for n, s in ranked if s >= floor]
    return kept[:top_k] if top_k else kept


class PPRIndex:
    """Vectorised PPR over a fixed graph (numpy, no scipy).

    The scalar version above is fine for tests but unusable in a loop: it
    rebuilds a dict every iteration and touches all nodes in Python. Here the
    graph is compiled once into (u, v, w) arrays and each iteration is two
    numpy ops — bincount scatter + seed teleport. ~2ms per iteration on 44k
    nodes vs ~50ms for the dict version, and no per-query graph rebuilding.
    """

    def __init__(self, adjacency: dict[str, dict[str, float]], alpha: float = 0.85,
                 iters: int = 50, tol: float = 1e-7):
        nodes = list(adjacency)
        index = {n: i for i, n in enumerate(nodes)}
        for nbrs in adjacency.values():
            for v in nbrs:
                if v not in index:
                    index[v] = len(nodes)
                    nodes.append(v)
        us, vs, ws = [], [], []
        for u, nbrs in adjacency.items():
            iu = index[u]
            for v, w in nbrs.items():
                us.append(iu)
                vs.append(index[v])
                ws.append(float(w))
        self.nodes = nodes
        self.index = index
        self.u = np.asarray(us, dtype=np.int64)
        self.v = np.asarray(vs, dtype=np.int64)
        self.w = np.asarray(ws, dtype=np.float64)
        self.N = len(nodes)
        self.out = np.zeros(self.N, dtype=np.float64)
        np.add.at(self.out, self.u, self.w)
        self.alpha = alpha
        self.iters = iters
        self.tol = tol
        self.para_idx = np.array([i for i, n in enumerate(nodes) if n.startswith("p:")], dtype=np.int64)

    def run(self, seeds: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (paragraph_indices, scores) — already filtered to paragraphs,
        which is all downstream needs and avoids materialising a 44k dict."""
        p = self.distribution(seeds)
        if p is None:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
        return self.para_idx, p[self.para_idx]

    def distribution(self, seeds: dict[str, float]) -> np.ndarray | None:
        """Full stationary distribution over all nodes (needed by the iterative
        retriever: it reads phrase energies to pick bridge entities)."""
        keep = {self.index[n]: w for n, w in seeds.items() if w > 0 and n in self.index}
        total = sum(keep.values())
        if total <= 0:
            return None
        sidx = np.asarray(list(keep), dtype=np.int64)
        sw = np.asarray(list(keep.values()), dtype=np.float64) / total

        p = np.zeros(self.N, dtype=np.float64)
        p[sidx] = sw
        scale = self.w / np.maximum(self.out[self.u], 1e-12)

        for _ in range(self.iters):
            contrib = self.alpha * p[self.u] * scale
            nxt = np.bincount(self.v, weights=contrib, minlength=self.N)
            nxt[sidx] += (1.0 - self.alpha) * sw
            deficit = 1.0 - nxt.sum()          # dangling nodes leak mass
            if deficit > 0:
                nxt[sidx] += deficit * sw
            delta = np.abs(nxt - p).sum()
            p = nxt
            if delta < self.tol:
                break
        return p

    def neighbors(self, i: int) -> np.ndarray:
        """Node indices reachable from i in one step (CSR built lazily)."""
        if not hasattr(self, "_order"):
            order = np.argsort(self.u, kind="stable")
            indptr = np.zeros(self.N + 1, dtype=np.int64)
            np.add.at(indptr, self.u + 1, 1)
            self._order = order
            self._indptr = np.cumsum(indptr)
        return self.v[self._order[self._indptr[i]:self._indptr[i + 1]]]
