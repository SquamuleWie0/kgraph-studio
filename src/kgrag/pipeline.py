"""One retrieval implementation, three callers (eval / search / answer).

Why this exists: the same pipeline had drifted into two implementations once
already — `search` used equal RRF weights while `eval` used 2:1, so the CLI
displayed a system that was never measured. Everything that can rank now goes
through `Pipeline.candidates`, and callers only choose which configs they want.

`want` is a set of config names. Only the work a requested config actually needs
is done: no cross-encoder when nothing asks for rerank (that mistake alone cost
1.5 s/query and made latency numbers meaningless).
"""

from __future__ import annotations

import re
import threading

import numpy as np
from pathlib import Path

from .bm25 import BM25
from .config import Config
from .dense import DenseIndex
from .fusion import interleave, rrf
from .rerank import Reranker
from .router import GRAPH_ARM, IRCOT_ARM, choose

GRAPH_CONFIGS = {"ppr", "hybrid+ppr", "hybrid+ppr2", "hybrid+ppr+rerank",
                 "ppr_dual", "hybrid+ppr_dual", "ppr_dual_fill",
                 "hybrid+ppr_w2", "hybrid+ppr_dual_w2",
                 "ppr_iter", "ppr_iter_fill", "g6_adaptive", "ircot_graph"}
RERANK_CONFIGS = {"hybrid+rerank", "hybrid+ppr+rerank", "hybrid+decompose+rerank"}

# Every name `candidates()` can produce, plus the two arms the CLI builds itself
# (oracle feeds gold paragraphs; fed needs a decomposer). A typo used to surface
# as a silent "(skipped)" row — a config that measured nothing but still looked
# like part of the table.
IRCoT_CONFIGS = {"ircot", "ircot+ppr", "ircot_dual", "ircot_graph", "ircot_path",
                 "ircot_path_fuse", "ircot_path_dualquery", "ircot_softgraph"}
# ircot_graph injects graph candidates *inside* each IRCoT round, seeded from the
# entities that round just read. ircot+ppr instead merges the graph once, at the
# end, seeded only from the first-hop hybrid pool — so it cannot use the
# bridging entity that round 2 discovered, which is exactly the 3-4 hop signal.
# ircot+ppr also needs the graph built, otherwise it silently degrades to plain
# ircot and reports the same numbers under a different name (it did exactly
# that: 0.570/0.872/0.544, identical to the ircot row, because _make_pipeline
# only enables the graph for names in GRAPH_CONFIGS).
GRAPH_CONFIGS = GRAPH_CONFIGS | {"ircot+ppr", "ircot_graph", "ircot_path",
                                "ircot_path_fuse", "ircot_path_dualquery", "ircot_softgraph"}

# route is neither a pure graph arm nor a pure IRCoT arm: it runs the walk
# first and only then decides whether to pay for IRCoT. It must not sit in
# either set, or whichever block matched it would run unconditionally.
ROUTE_CONFIGS = {"route"}
# same for the adaptive-stop arm: it runs IRCoT but truncates the context per
# question (k = stop_k(rounds)), so the caller must not feed it top_k blindly
STOP_CONFIGS = {"ircot_stop"}

KNOWN_CONFIGS = (GRAPH_CONFIGS | RERANK_CONFIGS | IRCoT_CONFIGS | ROUTE_CONFIGS |
                 STOP_CONFIGS |
                 {"dense", "bm25", "hybrid", "hybrid+decompose", "fed", "oracle"})


class Pipeline:
    def __init__(self, cfg: Config, chunks, ids, mat, chunk_text, chunk_to_pid,
                 graph_path=None, rerank: bool = False, graph: bool = False,
                 decomposer=None, use_rel: bool = True, titles=None):
        self.cfg = cfg
        self.ids = ids
        self.mat = mat
        self.chunk_text = chunk_text
        self.chunk_to_pid = chunk_to_pid
        # real paragraph titles, needed by the IRCoT v2 round prompt: v1 fed the
        # model a 10-char pid prefix in the "title" slot, so it could neither
        # recognise an article it had already read nor name the missing one
        self.titles = titles or {}
        self.dense = DenseIndex(cfg.retrieval.embed_model) if mat is not None else None
        self.bm25 = BM25([chunk_text[i] for i in ids], cfg.retrieval.bm25_k1, cfg.retrieval.bm25_b)
        self.decomposer = decomposer
        self.reranker = Reranker(cfg.retrieval.rerank_model) if rerank else None
        self.ppr_idx = None
        # filled only when the graph loads; empty dicts keep the in-round
        # expansion a no-op instead of an AttributeError on graph-free runs
        self.pid_phrases: dict[str, list[str]] = {}
        self.phrase_pids: dict[str, list[str]] = {}
        # how many questions each arm was chosen for; printed by eval/answer so
        # a route row can never be confused with "it just ran one arm"
        self.route_counts: dict[str, int] = {}
        self.last_route: str | None = None
        # per-question truncation for the *_stop arms; set by candidates()
        self.last_stop_k: int | None = None
        # set by _graph_candidates: did the two-sided walk find both anchors?
        self._dual_fired = False
        self._last_graph_round_trace: list[dict[str, object]] = []
        if graph:
            from .graph import build as graph_build
            from .graph import ppr as ppr_mod
            from .graph import relations as rel_mod
            from .graph import seed as seed_mod

            self._seed_mod = seed_mod
            self._rel_mod = rel_mod
            graph = graph_build.load(graph_path)
            self.phrase_display = graph.get("display", {})
            self._display_phrase = {
                shown.casefold(): key for key, shown in self.phrase_display.items()
                if isinstance(shown, str)
            }
            # use_rel=False is the ablation arm: same graph, same walk, but the
            # question's asked relation is ignored. Without it the +0.30 all@5
            # could not be attributed to the mechanism rather than the graph.
            self.rel = rel_mod.RelationIndex.from_graph(graph) if use_rel else None
            adjacency = graph["adjacency"]
            self.ppr_idx = ppr_mod.PPRIndex(adjacency, alpha=cfg.graph.ppr_alpha,
                                            iters=cfg.graph.ppr_iters)
            # the dict form is ~200MB of Python objects and PPRIndex already
            # holds the arrays; dropping it keeps the cross-encoder loadable
            self.vocab = seed_mod.phrase_vocab(self.ppr_idx.nodes)
            # in-round graph expansion only needs these two directions, and they
            # are two orders of magnitude smaller than the adjacency dict:
            # paragraph -> the phrases it mentions, phrase -> paragraphs holding it
            self.pid_phrases: dict[str, list[str]] = {}
            self.phrase_pids: dict[str, list[str]] = {}
            for node, nbrs in adjacency.items():
                if not node.startswith("p:"):
                    continue
                pid = node[2:]
                qs = [n[2:] for n, w in nbrs.items() if n.startswith("q:") and w >= 1.0]
                if not qs:
                    continue
                self.pid_phrases[pid] = qs
                for qn in qs:
                    self.phrase_pids.setdefault(qn, []).append(pid)
            adjacency = None
            self.para_chunks: dict[str, list[str]] = {}
            for cid in ids:
                self.para_chunks.setdefault(chunk_to_pid[cid], []).append(cid)
            # title -> pid, for the iterative retriever: an intermediate hop is
            # almost always an entity that owns its own paragraph
            self._title_pids: dict[str, str] = {}
            self._pid_title_keys: dict[str, str] = {}
            paras_path = Path(cfg.data_dir) / "corpus" / "paragraphs.jsonl"
            if paras_path.exists():
                import json as _json
                for line in paras_path.open(encoding="utf-8"):
                    para = _json.loads(line)
                    # Relation endpoints live in graph-build's phrase space,
                    # which strips punctuation and disambiguation suffixes.
                    # data.norm_title only lowercases, so using it here makes
                    # valid graph targets look articleless and v7 stops after
                    # its initial retrieval round.
                    title_key = graph_build.norm_phrase(para["title"])
                    if title_key:
                        self._title_pids[title_key] = para["pid"]
                        self._pid_title_keys[para["pid"]] = title_key

    # ---------------- ranks ----------------
    def _rank(self, scores: np.ndarray, k: int) -> list[str]:
        order = np.argsort(-scores)[:k]
        return [self.ids[i] for i in order]

    def _dense_rank(self, query: str, k: int) -> list[str]:
        if self.mat is None or self.dense is None:
            return []
        return self._rank(self.mat @ self.dense.encode_query(query), k)

    def candidates(self, qtext: str, want: set[str]) -> dict[str, list[str]]:
        cfg = self.cfg
        want = set(want)
        self._last_plan_trace_by_config = {}
        self._last_adaptive_trace = {}
        self.last_route = None
        self.last_stop_k = None
        pool = cfg.retrieval.recall_pool
        dense_rank = self._dense_rank(qtext, pool)
        bm_rank = self._rank(np.asarray(self.bm25.scores(qtext)), pool)
        fused_ids = ([cid for cid, _ in rrf([dense_rank, bm_rank], k=cfg.retrieval.rrf_k,
                                            weights=list(cfg.retrieval.rrf_weights))]
                     if dense_rank else bm_rank)
        cand: dict[str, list[str]] = {"dense": dense_rank, "bm25": bm_rank, "hybrid": fused_ids}

        if want & RERANK_CONFIGS and self.reranker is not None:
            head = fused_ids[: cfg.retrieval.rerank_input]
            rr = self.reranker.rerank(qtext, head, [self.chunk_text[c] for c in head])
            cand["hybrid+rerank"] = [cid for cid, _ in rr] + fused_ids[cfg.retrieval.rerank_input:]

        # L1.5 decomposition: each sub-query adds its own retriever list rather
        # than replacing the original, so a bad split can only add noise.
        if want & {"hybrid+decompose", "hybrid+decompose+rerank"} and self.decomposer is not None:
            subs = self.decomposer.get(qtext)
            lists, weights = ([dense_rank, bm_rank], list(cfg.retrieval.rrf_weights)) if dense_rank \
                else ([bm_rank], [cfg.retrieval.decomp_bm25_weight])
            for s in subs:
                sub_dense = self._dense_rank(s, pool)
                if sub_dense:
                    lists.append(sub_dense)
                    weights.append(cfg.retrieval.decomp_dense_weight)
                lists.append(self._rank(np.asarray(self.bm25.scores(s)), pool))
                weights.append(cfg.retrieval.decomp_bm25_weight)
            dfused = [cid for cid, _ in rrf(lists, k=cfg.retrieval.rrf_k, weights=weights)]
            cand["hybrid+decompose"] = dfused
            if self.reranker is not None:
                head = dfused[: cfg.retrieval.rerank_input]
                rr = self.reranker.rerank(qtext, head, [self.chunk_text[c] for c in head])
                cand["hybrid+decompose+rerank"] = [cid for cid, _ in rr] + dfused[cfg.retrieval.rerank_input:]

        if want & {"fed"} and self.decomposer is not None:
            subs = self.decomposer.get(qtext)
            base = cand.get("hybrid+rerank") or fused_ids
            per_sub: list[list[str]] = []
            for s in subs:
                s_dense = self._dense_rank(s, pool)
                s_bm = self._rank(np.asarray(self.bm25.scores(s)), pool)
                s_fused = ([cid for cid, _ in rrf([s_dense, s_bm], k=cfg.retrieval.rrf_k,
                                                  weights=list(cfg.retrieval.rrf_weights))]
                           if s_dense else s_bm)
                if self.reranker is not None:
                    h = s_fused[: cfg.retrieval.rerank_input]
                    s_fused = [cid for cid, _ in self.reranker.rerank(s, h, [self.chunk_text[c] for c in h])] + \
                              s_fused[cfg.retrieval.rerank_input:]
                per_sub.append(s_fused[: cfg.retrieval.top_k])
            cand["fed"] = interleave(base, per_sub)

        # ircot+ppr is in GRAPH_CONFIGS only so the pipeline builds the graph;
        # the walk it needs is a specific one (ppr_dual_fill), run below.
        # route needs the same walk before it can decide, hence the extra term.
        if want & ((GRAPH_CONFIGS - IRCoT_CONFIGS) | ROUTE_CONFIGS) and self.ppr_idx is not None:
            cand.update(self._graph_candidates(qtext, fused_ids, want | ROUTE_CONFIGS))
        if "route" in want:
            # only now is the decision informed: _dual_fired is a fact about
            # the index, not a guess from the wording
            arm = self._route_arm(qtext)
            if arm == IRCOT_ARM:
                cand.update(self._ircot_candidates(qtext, fused_ids, {IRCOT_ARM}))
            cand["route"] = cand[arm]
            self.last_route = arm
            self.route_counts[arm] = self.route_counts.get(arm, 0) + 1
        if "ircot_stop" in want:
            want = want | {IRCOT_ARM}          # the stop arm reuses the ircot run
        # Run graph-assisted retrieval separately.  If it shares a call with
        # plain IRCoT, `graph_rounds` changes the common retrieve() closure and
        # both table columns become the graph arm, destroying the control.
        regular_ircot = want & (IRCoT_CONFIGS - {
            "ircot_path", "ircot_path_fuse", "ircot_path_dualquery", "ircot_softgraph",
            "ircot_graph"})
        if regular_ircot:
            cand.update(self._ircot_candidates(qtext, fused_ids, regular_ircot))
        if "ircot_graph" in want:
            cand.update(self._ircot_candidates(qtext, fused_ids, {"ircot_graph"}))
        if "ircot_path" in want:
            cand.update(self._ircot_candidates(qtext, fused_ids, {"ircot_path"},
                                               planner_style="v7"))
        if "ircot_path_fuse" in want:
            cand.update(self._ircot_candidates(qtext, fused_ids, {"ircot_path_fuse"},
                                               planner_style="v7"))
        if "ircot_path_dualquery" in want:
            cand.update(self._ircot_candidates(qtext, fused_ids, {"ircot_path_dualquery"},
                                               planner_style="v8"))
        if "ircot_softgraph" in want:
            cand.update(self._ircot_candidates(qtext, fused_ids, {"ircot_softgraph"},
                                               planner_style="v7"))
        if "ircot_stop" in want:
            # measured rule (see ircot.stop_k): the model's DONE count is the
            # per-question "enough" signal; same base list, shorter read
            from .ircot import stop_k
            k = stop_k(getattr(self, "_last_rounds", 0) or 1, cap=cfg.retrieval.top_k)
            # same candidate list; the cut happens at context assembly
            # (context.build's top_k), NOT here — truncating chunks would
            # shred the k-th paragraph mid-text instead of dropping it
            cand["ircot_stop"] = cand[IRCOT_ARM]
            self.last_stop_k = k
        return cand

    def _route_arm(self, qtext: str) -> str:
        families = self._rel_mod.asked_families(qtext) if self.rel is not None else []
        arm = choose(self._dual_fired, families)
        if arm == GRAPH_ARM and self.ppr_idx is None:
            return IRCOT_ARM                  # no graph built: never crash a route row
        return arm

    def route_note(self) -> str:
        if not self.route_counts:
            return ""
        total = sum(self.route_counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.route_counts.items(), key=lambda kv: -kv[1]))
        return f"route: {total} 题 → {parts}"

    def _get_ircot(self, style: str):
        """Lazily create (and keep) one IRCoT per prompt style.

        Per style, because the style is part of the round-query cache key: a
        shared object would either serve chain A's queries to chain B or re-bill
        every cached round. Keyed on the style so `--ircot-dual` gets two objects
        while a plain run still pays for one.
        """
        pool = getattr(self, "_ircot_by_style", None)
        if pool is None:
            pool = self._ircot_by_style = {}
        if style in pool:
            return pool[style]
        if getattr(self, "_ircot_lock", None) is None:
            self._ircot_lock = threading.Lock()
        with self._ircot_lock:
            if style not in pool:
                from . import ircot as ircot_mod
                cfg = self.cfg
                planner_factory = getattr(cfg, "_web_planner_factory", None)
                planner_llm = planner_factory() if planner_factory is not None else None
                if planner_llm is None and (getattr(cfg, "planner_model", "") or
                                            getattr(cfg, "planner_base_url", "")):
                    if getattr(cfg, "planner_batch", False):
                        from .openrouter_batch import OpenRouterBatch
                        planner_llm = OpenRouterBatch(
                            model=cfg.planner_model,
                            base_url=cfg.planner_base_url or "https://openrouter.ai/api/v1",
                            api_key=cfg.planner_api_key or "",
                            state_dir=Path(cfg.data_dir) / "cache" / "planner_batches",
                            poll_seconds=cfg.planner_batch_poll_seconds,
                            timeout_seconds=cfg.planner_batch_timeout_seconds,
                            proxy_url=cfg.planner_proxy_url,
                            event_callback=cfg.planner_event_callback,
                            batch_workers=4,
                            max_requests_per_batch=cfg.planner_batch_max_requests,
                            stall_timeout_seconds=cfg.planner_batch_stall_timeout_seconds,
                            stalled_sync_fallback_workers=cfg.planner_batch_sync_fallback_workers,
                            allow_unresolved_fallbacks=getattr(
                                cfg, "planner_batch_allow_unresolved_fallbacks", False),
                        )
                    else:
                        from .llm import LLM
                        planner_llm = LLM(
                            provider="openai",
                            model=cfg.planner_model or None,
                            base_url=cfg.planner_base_url or None,
                            api_key=cfg.planner_api_key or None,
                            # Planner failures invalidate the entire retrieval
                            # chain.  Give transient proxy/rate-limit failures
                            # two more chances while LLM.complete still exits
                            # immediately for permanent 4xx responses.
                            retries=5,
                            proxy_url=cfg.planner_proxy_url,
                        )
                pool[style] = ircot_mod.IRCoT(
                    llm=planner_llm,
                    cache_path=Path(cfg.planner_cache_path) if getattr(cfg, "planner_cache_path", "")
                    else Path(cfg.data_dir) / "cache" / "ircot.jsonl",
                    max_rounds=cfg.retrieval.ircot_rounds,
                    style=style,
                    snippet_chars=cfg.retrieval.ircot_snippet_chars,
                    max_tokens=getattr(cfg, "planner_max_tokens", 0) or 40,
                )
            return pool[style]

    def ircot_candidates_many(self, questions: list[str], k_per_round: int = 5,
                              progress=None) -> list[dict]:
        """Run plain IRCoT in cross-question, round-synchronous Batch waves.

        Retrieval and ranking are byte-for-byte the plain IRCoT path; only the
        remote planner scheduling changes.  Keeping this method plain-v3-only
        prevents experimental graph/path arms from silently changing semantics.
        """
        cfg = self.cfg
        style = cfg.retrieval.ircot_prompt
        if style != "v3":
            raise ValueError("planner Batch currently supports only IRCoT v3")
        engine = self._get_ircot(style)
        if not hasattr(engine.llm, "complete_many"):
            raise ValueError("planner Batch requires a complete_many transport")
        pool = cfg.retrieval.recall_pool

        def retrieve(query: str, k: int) -> list[str]:
            d = self._dense_rank(query, pool)
            b = self._rank(np.asarray(self.bm25.scores(query)), pool)
            fused = ([cid for cid, _ in rrf(
                [d, b], k=cfg.retrieval.rrf_k,
                weights=list(cfg.retrieval.rrf_weights),
            )] if d else b)
            out, seen_pid = [], set()
            for cid in fused:
                pid = self.chunk_to_pid[cid]
                if pid in seen_pid:
                    continue
                seen_pid.add(pid)
                out.append(cid)
                if len(out) >= k:
                    break
            return out

        def describe(cid: str) -> tuple[str, str]:
            text = " ".join(self.chunk_text[cid].split())
            pid = self.chunk_to_pid[cid]
            return (self.titles.get(pid, pid)[:60],
                    text[:cfg.retrieval.ircot_snippet_chars])

        expanded = engine.expand_many(
            questions, retrieve, describe, k_per_round=k_per_round,
            progress=progress,
        )
        return [
            {
                "ranking": interleave([], item["rounds"]),
                "rounds": item["rounds"],
                "planner_trace": item["planner_trace"],
                "retrieval_ms": item["retrieval_ms"],
            }
            for item in expanded
        ]

    def _round_graph_expand(self, pids: list[str], families: list[str],
                            seen_pids: set[str], budget: int = 1) -> list[str]:
        """One relation-constrained hop from the entities this round just read.

        Pure PPR loses on 3-4 hop evidence (0.153 / 0.009 all-gold@5 in the
        1000q graph-arm run): energy spreads over the whole neighbourhood, so
        the bridging paragraph ranks below the distractors. A round's own text
        is a much sharper seed — it names the entity the next hop must resolve.

        Only predicates the question asks about are followed, and both triple
        directions are tried, because the question may name either end. Nothing
        is returned when no such predicate matches, which leaves the caller's
        retrieval byte-identical to plain IRCoT on that round.
        """
        if self.rel is None or not families or budget <= 0:
            return []
        ents: list[str] = []
        for pid in pids[:6]:          # the round's tail is usually the noise
            ents.extend(self.pid_phrases.get(pid, []))
        if not ents:
            return []
        seeds = self.rel.expand(ents, families, cap=max(4, budget * 4))
        out: list[str] = []
        for qnode in sorted(seeds, key=lambda n: (-seeds[n], n)):
            for pid in self.phrase_pids.get(qnode[2:], []):
                if pid in seen_pids or pid in out:
                    continue
                out.append(pid)
                if len(out) >= budget:
                    return out
        return out

    def _graph_plan_hints(self, recent_pids: list[str], question: str,
                          seen_pids: set[str], budget: int = 6,
                          preferred_source: str | None = None) -> list[str]:
        """Rank legal next-hop graph edges for the planner, without adding context.

        Targets must own an unread paragraph.  Asked-relation matches receive a
        bonus, but are not mandatory: intermediate edges in a 3/4-hop chain often
        use a relation that is not stated in the final question.
        """
        if self.rel is None or budget <= 0:
            return []
        families = self._rel_mod.asked_families(question)
        candidates: dict[tuple[str, str, str], float] = {}
        qwords = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) >= 4}
        display = getattr(self, "phrase_display", {})
        preferred_key = None
        if preferred_source:
            wanted = preferred_source.casefold()
            reverse_display = getattr(self, "_display_phrase", None)
            if reverse_display is not None:
                preferred_key = reverse_display.get(wanted)
            else:
                preferred_key = next(
                    (key for key, shown in display.items()
                     if isinstance(shown, str) and shown.casefold() == wanted), None)
            if preferred_key is None and preferred_source in getattr(self, "_title_pids", {}):
                preferred_key = preferred_source
        preferred_pid = (getattr(self, "_title_pids", {}).get(preferred_key)
                         if preferred_key else None)
        for pid_rank, pid in enumerate(recent_pids[:6]):
            title_key = getattr(self, "_pid_title_keys", {}).get(pid)
            sources = list(self.pid_phrases.get(pid, []))
            # The selected target should now own the paragraph retrieved by the
            # planner query. Keep it in the beam even when extraction omitted it.
            if preferred_key and pid == preferred_pid and preferred_key not in sources:
                sources.insert(0, preferred_key)
            for source in sources:
                source_words = set(re.findall(r"[a-z0-9]+", source))
                # Years and quantities are high-degree graph hubs.  They yield
                # plausible but useless paths ("1932 -> Bob Elkins") and used
                # to occupy nearly every planner option.
                if not any(any(ch.isalpha() for ch in word) for word in source_words):
                    continue
                relation_matched = {
                    n[2:] for n in self.rel.expand([source], families, cap=100)
                }
                for table, direction in ((self.rel.fwd, "forward"), (self.rel.bwd, "reverse")):
                    for predicate, target in table.get(source, ()):
                        target_pid = self._title_pids.get(target)
                        if target_pid is None or target_pid in seen_pids or target == source:
                            continue
                        # A path target becomes the next round's source. Do not
                        # offer an edge that immediately selects the same target
                        # again: this produced loops such as Germany -> Germany
                        # and let one wrong choice consume the remaining rounds.
                        if preferred_key is not None and target == preferred_key:
                            continue
                        predicate_words = set(re.findall(r"[a-z0-9]+", predicate))
                        target_words = set(re.findall(r"[a-z0-9]+", target))
                        score = 1.0 + 0.2 * (6 - pid_rank)
                        # Intermediate-hop wording is often explicit in the
                        # question ("second largest city", "was formed"). It
                        # is more discriminative than the final asked family,
                        # which previously over-selected generic location edges.
                        score += 1.5 * len(qwords & predicate_words)
                        score += 0.5 * len(qwords & source_words)
                        score += 0.25 * len(qwords & target_words)
                        if source == title_key:
                            score += 1.5
                        if source == preferred_key:
                            # Continuity is the defining constraint of this arm:
                            # advance the chosen path before considering a fresh
                            # entity mentioned by an unrelated top-k paragraph.
                            score += 12.0
                        if target in relation_matched:
                            score += 0.5
                        key = (source, f"--[{predicate}; {direction}]-->", target)
                        candidates[key] = max(candidates.get(key, 0.0), score)
        ranked_all = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))
        ranked = []
        per_source: dict[str, int] = {}
        for item in ranked_all:
            source = item[0][0]
            if per_source.get(source, 0) >= 2:
                continue
            ranked.append(item)
            per_source[source] = per_source.get(source, 0) + 1
            if len(ranked) >= budget:
                break
        return [
            f"P{i}: {display.get(source, source)} {edge} {display.get(target, target)}"
            for i, ((source, edge, target), _) in enumerate(ranked, start=1)
        ]

    def _ircot_candidates(self, qtext: str, fused_ids: list[str], want: set[str],
                          k_per_round: int = 5, *, planner_style: str | None = None) -> dict[str, list[str]]:
        """IRCoT: each round the LLM names the missing entity, then we retrieve it.

        The rounds are interleaved rather than concatenated: a round-3 paragraph
        found by a hallucinated sub-question must not outrank a round-1 hit.

        `--ircot-dual` runs a second chain with the other of {v1, v3} and unions
        the two round by round (P12). The two prompts ask for different things
        (v3 forbids rephrasing a hop, v1 lets the model re-ask it), so the pools
        are nearly disjoint; the union is what recovers the 3-4 hop evidence
        neither chain finds alone.
        """
        cfg = self.cfg
        if not hasattr(self, "_last_plan_trace_by_config"):
            self._last_plan_trace_by_config = {}
        style = planner_style or cfg.retrieval.ircot_prompt
        engine = self._get_ircot(style)
        alt_style = "v3" if style != "v3" else "v1"
        # the *config name* is the switch, not a separate flag: the first version
        # gated this on a `--ircot-dual` boolean and a run of `--configs ircot_dual`
        # without that flag silently produced the plain v1 chain and wrote it into
        # the table under the dual name (identical evid to `ircot` was the tell).
        alt_engine = self._get_ircot(alt_style) if "ircot_dual" in want else None
        # in-round graph assist: each round may append at most one paragraph that
        # the round's own entities point at through a relation the question asks
        # about. Appended, never substituted — a wrong hop costs one trailing
        # slot, while plain ircot+ppr re-fuses everything at equal weight and can
        # push a real hit out of the context entirely.
        graph_rounds = "ircot_graph" in want
        self._last_graph_round_trace = []
        path_name = next((name for name in (
            "ircot_path", "ircot_path_fuse", "ircot_path_dualquery", "ircot_softgraph")
            if name in want), None)
        graph_plans = path_name is not None
        fallback_engine = self._get_ircot("v3") if graph_plans else None
        families = self._rel_mod.asked_families(qtext) if graph_rounds else []
        gseen: set[str] = set()
        pool = cfg.retrieval.recall_pool

        def retrieve(query: str, k: int) -> list[str]:
            d = self._dense_rank(query, pool)
            b = self._rank(np.asarray(self.bm25.scores(query)), pool)
            fused = ([cid for cid, _ in rrf([d, b], k=cfg.retrieval.rrf_k,
                                            weights=list(cfg.retrieval.rrf_weights))]
                     if d else b)
            out, seen_pid = [], set()
            for cid in fused:
                pid = self.chunk_to_pid[cid]
                if pid in seen_pid:
                    continue
                seen_pid.add(pid)
                out.append(cid)
                if len(out) >= k:
                    break
            if graph_rounds:
                base_pids = list(dict.fromkeys(self.chunk_to_pid[c] for c in out))
                extra = self._round_graph_expand([self.chunk_to_pid[c] for c in out],
                                                 families, gseen, budget=1)
                added_pids: list[str] = []
                for pid in extra:
                    gseen.add(pid)
                    for cid in self.para_chunks.get(pid, [])[:1]:
                        if cid not in out:
                            out.append(cid)
                            added_pids.append(pid)
                self._last_graph_round_trace.append({
                    "round": len(self._last_graph_round_trace) + 1,
                    "textPids": base_pids,
                    "graphCandidatePids": list(extra),
                    "graphAddedPids": added_pids,
                })
            return out

        def describe(cid: str, for_style: str) -> tuple[str, str]:
            text = " ".join(self.chunk_text[cid].split())
            pid = self.chunk_to_pid[cid]
            if for_style != "v1":
                return (self.titles.get(pid, pid)[:60], text[:cfg.retrieval.ircot_snippet_chars])
            # v1 keeps the pid prefix: its round prompts are cached under these
            # titles, and changing them would re-bill every v1 rerun
            return (pid[:10], text[:cfg.retrieval.ircot_snippet_chars])

        plan_trace: list[list[str]] = []
        plan_gate_trace: list[dict[str, object]] = []

        def guide(seen_ids: list[str], fresh: list[str], _rnd: int,
                  selected_target: str | None) -> list[str]:
            recent_pids = list(dict.fromkeys(self.chunk_to_pid[c] for c in fresh))
            seen_pids = {self.chunk_to_pid[c] for c in seen_ids}
            # Continue a selected graph path only when retrieval actually
            # reached that target's article. Previously preferred_source was
            # injected into every fresh paragraph and received a +12 bonus even
            # when its article was absent. That fabricated continuity and made
            # wrong 4-hop choices self-reinforcing. An unconfirmed path now
            # yields no guidance, which makes IRCoT.expand use its v3 fallback.
            target_key = None
            if selected_target:
                target_key = getattr(self, "_display_phrase", {}).get(
                    selected_target.casefold(), selected_target.casefold())
            target_pid = self._title_pids.get(target_key) if target_key else None
            if selected_target and target_pid not in recent_pids:
                plan_trace.append([])
                plan_gate_trace.append({
                    "status": "TARGET_NOT_RETRIEVED",
                    "target": selected_target,
                    "target_pid": target_pid,
                })
                return []
            hints = self._graph_plan_hints(
                recent_pids, qtext, seen_pids, preferred_source=selected_target)
            plan_trace.append(hints)
            plan_gate_trace.append({
                "status": "CONFIRMED" if selected_target else "OPEN",
                "target": selected_target,
                "target_pid": target_pid,
            })
            return hints

        rounds = engine.expand(qtext, retrieve, lambda cid: describe(cid, style),
                               k_per_round=k_per_round,
                               guide=guide if graph_plans else None,
                               fallback=(
                                   lambda question, passages, rnd, history:
                                   fallback_engine.next_queries(
                                       question, passages, rnd, history=history)
                               ) if fallback_engine is not None else None)
        primary_trace = [dict(step) for step in getattr(engine, "last_plan_trace", [])]
        self._last_plan_trace_by_config["ircot"] = primary_trace
        if graph_rounds:
            self._last_plan_trace_by_config["ircot_graph"] = primary_trace
        if graph_plans:
            self._last_plan_hints = plan_trace
            self._last_plan_trace = list(getattr(engine, "last_plan_trace", []))
            for step, gate in zip(self._last_plan_trace, plan_gate_trace):
                step["path_gate"] = gate
            self._last_plan_trace_by_config[path_name] = self._last_plan_trace
        # the model's own DONE count — the only per-question "this is enough"
        # signal we already pay for; consumed by the adaptive-stop analysis
        self._last_rounds = len(rounds)
        self._last_rounds_list = rounds     # per-round chunk lists, for offline replay
        base = interleave([], rounds)
        out: dict[str, list[str]] = {}
        if want & {"ircot", "ircot+ppr", "ircot_graph"} or "ircot_stop" in want:
            out["ircot"] = base
            if graph_rounds:
                out["ircot_graph"] = base
        if path_name == "ircot_path":
            out["ircot_path"] = base
        elif path_name == "ircot_path_fuse":
            from .ircot import merge_rounds
            plain = self._get_ircot("v3").expand(
                qtext, retrieve, lambda cid: describe(cid, "v3"),
                k_per_round=k_per_round)
            out["ircot_path_fuse"] = interleave([], merge_rounds(plain, rounds))
        elif path_name == "ircot_path_dualquery":
            out["ircot_path_dualquery"] = base
        elif path_name == "ircot_softgraph":
            # Soft graph prior: v3 is the control and remains the first source.
            # Only graph rounds whose target was actually retrieved are allowed
            # to add candidates; an unconfirmed graph guess cannot displace a
            # text-retrieval hit. This is deliberately separate from the old
            # path_fuse arm, which merged every graph round.
            from .ircot import merge_rounds
            plain_engine = self._get_ircot("v3")
            plain_rounds = plain_engine.expand(
                qtext, retrieve, lambda cid: describe(cid, "v3"),
                k_per_round=k_per_round)
            confirmed_rounds = []
            for idx, graph_round in enumerate(rounds):
                trace = self._last_plan_trace[idx] if idx < len(self._last_plan_trace) else {}
                gate = trace.get("path_gate", {})
                if gate.get("status") == "CONFIRMED" and graph_round:
                    confirmed_rounds.append(graph_round)
                else:
                    confirmed_rounds.append([])
            out["ircot_softgraph"] = interleave([], merge_rounds(plain_rounds,
                                                                  confirmed_rounds))
        if "ircot_dual" in want:
            if alt_engine is not None:
                alt_rounds = alt_engine.expand(qtext, retrieve,
                                               lambda cid: describe(cid, alt_style),
                                               k_per_round=k_per_round)
                from .ircot import merge_rounds
                merged = merge_rounds(rounds, alt_rounds)
            else:
                merged = rounds
            out["ircot_dual"] = interleave([], merged)
        if "ircot+ppr" in want:
            if self.ppr_idx is None:
                raise ValueError("ircot+ppr needs the graph; build it or drop the arm")
            extra = self._graph_candidates(qtext, fused_ids, {"ppr_dual_fill"})["ppr_dual_fill"]
            out["ircot+ppr"] = [cid for cid, _ in rrf([base, extra],
                                                      k=cfg.retrieval.rrf_k,
                                                      weights=[1.0, 1.0])]
            self._last_plan_trace_by_config["ircot+ppr"] = primary_trace
        return out

    def _ppr_top(self, idxs, scores) -> list[str]:
        cfg = self.cfg
        if not len(scores):
            return []
        order = np.argsort(-scores)[: cfg.retrieval.recall_pool]
        floor = scores[order[0]] * cfg.graph.ppr_energy_cut
        # idxs[i] is the *global* node id of the i-th paragraph score; using
        # i directly silently returns phrase nodes instead of paragraphs
        keep = [idxs[i] for i in order if scores[i] >= floor]
        return [cid for gi in keep for cid in self.para_chunks.get(self.ppr_idx.nodes[gi][2:], [])]

    def _graph_candidates(self, qtext: str, fused_ids: list[str], want: set[str]) -> dict[str, list[str]]:
        cfg = self.cfg
        fallback: list[str] = []
        for cid in fused_ids:
            pid = self.chunk_to_pid[cid]
            if pid not in fallback:
                fallback.append(pid)
        seeds = self._seed_mod.make_seeds(qtext, self.vocab, fallback,
                                         para_weight=cfg.graph.paragraph_seed_weight,
                                         rel=self.rel)
        idxs, scores = self.ppr_idx.run(seeds)
        # offline routing analysis (P4): how concentrated the walk's mass is.
        # A confident walk (mass on few paragraphs) vs a diffuse one is a
        # candidate per-question signal for "did the graph actually win".
        self._last_ppr_top1 = float(scores[0]) if len(scores) else 0.0
        self._last_ppr_top5 = float(sum(scores[:5])) if len(scores) else 0.0
        self._last_ppr_nseeds = len(seeds)
        ppr_chunks = self._ppr_top(idxs, scores)
        # Web answer jobs persist this separately from the final filled list:
        # the latter also contains BM25 backfill, while this list is evidence
        # that the PPR walk itself contributed graph-derived passages.
        self._last_ppr_candidate_pids = list(dict.fromkeys(
            self.chunk_to_pid[cid] for cid in ppr_chunks if cid in self.chunk_to_pid))
        out = {"ppr": ppr_chunks}
        out["hybrid+ppr"] = [cid for cid, _ in rrf([fused_ids, ppr_chunks], k=cfg.retrieval.rrf_k,
                                                   weights=[1.0, 1.0])]
        out["hybrid+ppr2"] = [cid for cid, _ in rrf([fused_ids, ppr_chunks], k=cfg.retrieval.rrf_k,
                                                    weights=[1.0, 2.0])]
        # the flat list and the walk disagree on ordering, and RRF at 1:1 lets
        # the longer flat list win: all@5 0.525 vs 0.715 for the walk alone.
        # These two variants ask the question "is it the ordering or the walk?"
        out["hybrid+ppr_w2"] = [cid for cid, _ in rrf([fused_ids, ppr_chunks], k=cfg.retrieval.rrf_k,
                                                      weights=[1.0, 2.0])]
        if want & {"ppr_dual", "ppr_dual_fill", "hybrid+ppr_dual", "hybrid+ppr_dual_w2",
                   "ppr_iter", "ppr_iter_fill", "route"}:
            dual = self._dual_anchor(qtext)
            # read by _route_arm on the very next line of candidates(): a stale
            # value from the previous question would route this one on the
            # wrong fact, so it is written unconditionally
            self._dual_fired = bool(dual)
            out["ppr_dual"] = dual if dual else ppr_chunks
            out["hybrid+ppr_dual"] = [cid for cid, _ in rrf([fused_ids, out["ppr_dual"]],
                                                            k=cfg.retrieval.rrf_k, weights=[1.0, 1.0])]
            out["hybrid+ppr_dual_w2"] = [cid for cid, _ in rrf([fused_ids, out["ppr_dual"]],
                                                               k=cfg.retrieval.rrf_k, weights=[1.0, 2.0])]
            # Rank fusion always costs recall here: RRF mixes a 100-deep flat
            # list into the walk's ordering and pulls gold paragraphs down.
            # The flat retriever's real contribution is *coverage* (paragraphs
            # whose extraction was empty), so keep the walk's order and let the
            # flat list only backfill what the walk never reached.
            seen = set(out["ppr_dual"])
            out["ppr_dual_fill"] = out["ppr_dual"] + [c for c in fused_ids if c not in seen]
        if want & {"ppr_iter", "ppr_iter_fill"}:
            out.update(self._iterative(qtext, seeds, idxs, scores, fused_ids,
                                       base=out.get("ppr_dual_fill", ppr_chunks)))
        if "g6_adaptive" in want:
            out["g6_adaptive"] = self._adaptive_candidates(
                qtext, seeds, idxs, scores, fused_ids,
                base=out.get("ppr_dual_fill", ppr_chunks))
        if self.reranker is not None:
            blend = out["hybrid+ppr"]
            head = blend[: cfg.retrieval.rerank_input]
            rr = self.reranker.rerank(qtext, head, [self.chunk_text[c] for c in head])
            out["hybrid+ppr+rerank"] = [cid for cid, _ in rr] + blend[cfg.retrieval.rerank_input:]
        return out

    def _adaptive_candidates(self, qtext: str, seeds: dict[str, float], idxs, scores,
                             fused_ids: list[str], base: list[str]) -> list[str]:
        """G6: degree-aware bridges, lexical passage confirmation, adaptive merge."""
        from .graph.adaptive import adaptive_merge, bridge_scores
        if not len(scores):
            return list(base)
        order = np.argsort(-scores)[:self.cfg.graph.adaptive_top_paras]
        ranked_pids = [self.ppr_idx.nodes[int(idxs[i])][2:] for i in order]
        from .graph.adaptive import tokens as adaptive_tokens
        q_tokens = adaptive_tokens(qtext)
        phrases: list[str] = []
        degree: dict[str, int] = {}
        for i in order:
            node_i = int(idxs[i])
            for nb in self.ppr_idx.neighbors(node_i):
                name = self.ppr_idx.nodes[int(nb)]
                if not name.startswith("q:"):
                    continue
                phrase = name[2:]
                if (name in seeds or adaptive_tokens(phrase).issubset(q_tokens)
                        or phrase not in self._title_pids
                        or self._title_pids[phrase] in ranked_pids):
                    continue
                degree[phrase] = len(self.phrase_pids.get(phrase, []))
                phrases.append(phrase)
        energy = {}
        dist = self.ppr_idx.distribution(seeds)
        if dist is not None:
            for phrase in degree:
                node = "q:" + phrase
                if node in self.ppr_idx.index:
                    energy[phrase] = float(dist[self.ppr_idx.index[node]])
        bridge_ranked = bridge_scores(
            phrases, degree, energy, self.cfg.graph.adaptive_max_bridges)
        bridges = [p for p, _ in bridge_ranked]
        seeds2 = dict(seeds)
        for phrase in bridges:
            seeds2["q:" + phrase] = max(seeds2.get("q:" + phrase, 0.0), 0.5)
        idxs2, scores2 = self.ppr_idx.run(seeds2) if bridges else (np.array([]), np.array([]))
        round2 = self._ppr_top(idxs2, scores2) if bridges else []
        novel_round2 = [cid for cid in round2 if cid not in base]
        stop_reason = ("no_bridge" if not bridges else
                       "no_novel_candidate" if not novel_round2 else "max_rounds")
        bridge_by_pid = {pid: [p for p in bridges if pid in self.phrase_pids.get(p, [])]
                         for pid in ranked_pids + [self.chunk_to_pid[c] for c in round2]}
        merged, trace = adaptive_merge(
            base, round2, self.chunk_text, bridge_by_pid, qtext,
            top_k=self.cfg.retrieval.recall_pool,
            graph_weight=self.cfg.graph.adaptive_graph_weight,
            redundancy_penalty=self.cfg.graph.adaptive_redundancy_penalty)
        self._last_adaptive_trace = {
            "bridges": bridges, "round2_count": len(round2),
            "bridge_scores": [{"phrase": p, "score": s,
                               "degree": degree.get(p, 0),
                               "ppr_energy": energy.get(p, 0.0)}
                              for p, s in bridge_ranked],
            "novel_round2_count": len(novel_round2), "stop_reason": stop_reason,
            "lexical_confirmation": "passage_phrase_overlap", **trace}
        return merged

    def _bridge_phrases(self, qtext: str, seeds: dict[str, float],
                        idxs, scores, top_paras: int = 5,
                        max_bridges: int = 3) -> list[str]:
        """Entities that live in the first walk's paragraphs but not in the
        question — the intermediate hops.

        Filter that matters: the candidate must own a paragraph (its normalized
        form is a title). A first version ranked all high-energy neighbours and
        picked noise — same-surname people, venues — and the second walk went
        nowhere. The intermediate hop of a multi-hop question is, almost by
        construction, an entity that has a document of its own.
        """
        if not len(scores):
            return []
        order = np.argsort(-scores)[:top_paras]
        ranked_pids = [self.ppr_idx.nodes[int(idxs[i])][2:] for i in order]
        qn = " " + " ".join(qtext.lower().split()) + " "
        found: dict[str, int] = {}
        for i in order:
            node_i = int(idxs[i])
            for nb in self.ppr_idx.neighbors(node_i):
                name = self.ppr_idx.nodes[int(nb)]
                if not name.startswith("q:") or name in seeds:
                    continue
                phrase = name[2:]
                pid = self._title_pids.get(phrase)
                if pid is None or pid in ranked_pids:
                    continue                    # no own paragraph, or already here
                if (" " + phrase) in qn:        # the question already names it
                    continue
                found[phrase] = found.get(phrase, 0) + 1
        if not found:
            return []
        p = self.ppr_idx.distribution(seeds)
        index = self.ppr_idx.index

        def energy(ph: str) -> float:
            return float(p[index["q:" + ph]]) if p is not None and ("q:" + ph) in index else 0.0

        ranked = sorted(found.items(), key=lambda kv: (-kv[1], -energy(kv[0])))
        return ["q:" + ph for ph, _ in ranked[:max_bridges]]

    def _iterative(self, qtext: str, seeds: dict[str, float], idxs, scores,
                   fused_ids: list[str], base: list[str]) -> dict[str, list[str]]:
        """Second walk anchored on the bridge entities found in the first walk.

        MuSiQue 4-hop: joint 0.006 vs oracle 0.514 — one walk from the question's
        own entities spends its mass long before the fourth paragraph is reached.
        Round 2 makes the intermediate entity a seed, which is exactly the piece
        of knowledge the first walk has and the question does not.
        """
        bridges = self._bridge_phrases(qtext, seeds, idxs, scores)
        if not bridges:
            return {"ppr_iter": base, "ppr_iter_fill": base}
        seeds2 = dict(seeds)
        for node in bridges:
            seeds2[node] = max(seeds2.get(node, 0.0), 0.5)
        idxs2, scores2 = self.ppr_idx.run(seeds2)
        round2 = self._ppr_top(idxs2, scores2)
        inter = interleave(base, [round2])
        seen = set(inter)
        return {"ppr_iter": inter,
                "ppr_iter_fill": inter + [c for c in base + round2 if c not in seen]}

    def _dual_anchor(self, qtext: str) -> list[str]:
        """Two-sided questions get two independent walks, merged round-robin.

        Measured on 60 bridge_comparison questions: at least one gold paragraph
        appears in 60/60 top-10 contexts, both in only 14/60. One walk from two
        names splits the teleport mass, so the weaker side always loses. Walking
        from each name alone and interleaving gets both hops into the context.
        Returns [] when the question is not two-sided or a side has no anchor,
        in which case the caller keeps the single walk.
        """
        from .decompose import alternatives

        alts = alternatives(qtext)
        if len(alts) != 2:
            return []
        # each side walks with the *question's* relation constraint: from
        # "Auto Driver" + asked family "direct", seed its director directly
        stems = self._rel_mod.asked_families(qtext)
        lists: list[list[str]] = []
        for a in alts:
            s = self._seed_mod.make_seeds(a, self.vocab, [], rel=self.rel, stems=stems)
            if not s:
                return []
            idxs, scores = self.ppr_idx.run(s)
            top = self._ppr_top(idxs, scores)
            if not top:
                return []
            lists.append(top[: self.cfg.retrieval.recall_pool])
        return interleave(lists[0], [lists[1]])
