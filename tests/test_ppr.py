import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kgrag.graph.ppr import personalize, prune


def test_mass_is_conserved_on_dangling_graph():
    adj = {"a": {"b": 1.0}, "b": {"c": 1.0}, "c": {}}
    p = personalize(adj, {"a": 1.0}, alpha=0.85, iters=100)
    assert abs(sum(p.values()) - 1.0) < 1e-6


def test_energy_decays_with_hops():
    adj = {"a": {"b": 1.0}, "b": {"c": 1.0}, "c": {"d": 1.0}, "d": {}}
    p = personalize(adj, {"a": 1.0}, alpha=0.85, iters=100)
    assert p["a"] > p["b"] > p["c"] > p["d"]


def test_multi_path_beats_single_path():
    # e is reached by two short paths, d by one longer path
    adj = {
        "s": {"a": 1.0, "b": 1.0},
        "a": {"e": 1.0},
        "b": {"e": 1.0},
        "e": {"d": 1.0},
        "d": {},
    }
    p = personalize(adj, {"s": 1.0}, alpha=0.85, iters=100)
    assert p["e"] > p["d"]


def test_edge_weights_matter():
    adj = {"s": {"strong": 9.0, "weak": 1.0}, "strong": {}, "weak": {}}
    p = personalize(adj, {"s": 1.0}, alpha=0.85, iters=100)
    assert p["strong"] > 4 * p["weak"]


def test_prune_cuts_below_relative_floor():
    kept = prune({"a": 1.0, "b": 0.5, "c": 0.05}, rel_cut=0.10)
    assert [n for n, _ in kept] == ["a", "b"]


def test_vectorised_matches_scalar():
    """The numpy path must agree with the reference dict implementation."""
    import numpy as np
    from kgrag.graph.ppr import PPRIndex, personalize

    adj = {
        "p:a": {"q:x": 1.0},
        "q:x": {"p:a": 0.5, "q:y": 2.0},
        "q:y": {"p:b": 0.5, "q:x": 2.0},
        "p:b": {"q:y": 1.0},
    }
    seeds = {"q:x": 1.0}
    scalar = personalize(adj, seeds, alpha=0.85, iters=50, tol=1e-12)
    idx, scores = PPRIndex(adj, alpha=0.85, iters=50, tol=1e-12).run(seeds)
    fast = {PPRIndex(adj).nodes[i]: s for i, s in zip(idx, scores)}
    for node in ("p:a", "p:b"):
        assert abs(fast[node] - scalar[node]) < 1e-6, (node, fast[node], scalar[node])
