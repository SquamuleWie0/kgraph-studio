"""Locked knobs for the pipeline. Every value traces back to COMBO.md."""

from dataclasses import dataclass, field


@dataclass
class ChunkConfig:
    # L0: paragraph is the primary unit; split only when a paragraph is too long.
    # 400 whitespace words ~= 512 BPE tokens for English prose.
    max_words: int = 400
    overlap_words: int = 64


@dataclass
class RetrievalConfig:
    # L1 baseline: dense + BM25 -> RRF -> cross-encoder rerank.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    # measured on 2Wiki/200q: equal weights cost 3 points vs dense alone
    # (0.699 vs 0.729 R@5); 2:1 recovers it. BM25 stays for exact-match classes
    # (codes, rare proper nouns) that this corpus under-represents.
    rrf_weights: tuple[float, float] = (2.0, 1.0)
    recall_pool: int = 100      # candidates pulled by each retriever
    rerank_input: int = 50      # candidates entering the cross-encoder
    top_k: int = 10             # what we hand downstream
    # IRCoT: how many times the LLM may ask for a follow-up query. 3 = up to
    # 4 retrieval rounds, which is the deepest MuSiQue chain. Each round costs
    # one short completion; cached on (question, round, already-read titles).
    ircot_rounds: int = 3
    # IRCoT round prompt: "v1" asks for a free-form search query; "v2" asks for
    # the *titles* of the missing articles (the retrieval unit is a titled
    # paragraph, so a question-shaped query just re-finds what we already read —
    # 85.7% of the gold paragraphs missing from the context are never named by
    # any v1 round). Part of the cache key, so v1 reruns stay free.
    ircot_prompt: str = "v1"
    ircot_snippet_chars: int = 240   # per passage in planner input; independent of reader context
    # Dual thought (P12) is selected by the *config name* `ircot_dual`, not by a
    # boolean here: the two chains are created inside the pipeline for the arm
    # that asks for them, so there is no state that a run can forget to set.
    # Rationale: v1 and v3 name different entities (v3 forbids rephrasing a hop,
    # v1 does not), so their candidate pools are nearly disjoint and the union
    # reaches evidence neither chain finds alone (MuSiQue evid 0.391 -> 0.466 at
    # k=20). At k=10 the raw union is *worse* than either chain (0.371), which is
    # why it is meant to be paired with `context_select`.
    # BGEC-lite (P12): one extra call per question picks which <=top_k of the
    # pooled candidates the reader sees.
    context_select: bool = False
    # how many distinct paragraphs the selector is allowed to look at. 25 is
    # the union pool's size on MuSiQue (4 rounds x 5 + the question's own hop).
    select_pool: int = 25
    # A per-question round cap driven by question length was implemented and
    # removed: length predicts hop count on MuSiQue (AUC 0.96 for 4-hop vs
    # 2-hop) but not the rounds a question needs on 2Wiki, whose questions are
    # short *and* compositional. Measured sum over three datasets 1.528 vs
    # 1.533 for a flat 4 rounds — no gain, so `--ircot-rounds` stays a constant.
    # See §P10.

    # L1.5 decomposition. The original question keeps the 2:1 weight; each
    # sub-query enters as its own retriever list (dense 1.0, bm25 0.5) rather
    # than replacing the original, so a bad split can only add noise, not erase
    # the baseline signal.
    decomp_mode: str = "off"           # off | rule | llm
    decomp_dense_weight: float = 1.0
    decomp_bm25_weight: float = 0.5
    decomp_max_hops: int = 3


@dataclass
class GraphConfig:
    # L2/L3, not exercised until the extractor has an LLM endpoint.
    synonym_threshold: float = 0.90
    disambiguation_threshold: float = 0.85
    ppr_alpha: float = 0.85
    ppr_iters: int = 50
    ppr_energy_cut: float = 0.10   # keep nodes above 10% of max energy
    paragraph_seed_weight: float = 0.05
    adaptive_max_bridges: int = 3
    adaptive_graph_weight: float = 1.0
    adaptive_redundancy_penalty: float = 0.15
    adaptive_top_paras: int = 5


@dataclass
class Config:
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    seed: int = 42
    n_questions: int = 200
    data_dir: str = "data"
    results_dir: str = "results"
    # "" = <data_dir>/index/graph.json. Set it to compare a rebuilt graph against
    # the live one without swapping files.
    graph_file: str = ""
    # IRCoT planner override. The planner has always run on the default model;
    # every reader swap so far kept it fixed, so "no free points on the reader
    # side" never tested the half that decides which entity to chase next.
    planner_model: str = ""
    planner_base_url: str = ""
    planner_api_key: str = ""
    planner_batch: bool = False
    planner_batch_poll_seconds: float = 10.0
    planner_batch_timeout_seconds: float = 86400.0
    planner_batch_sync_fallback_workers: int = 0
    planner_batch_max_requests: int = 50
    planner_batch_stall_timeout_seconds: float = 1800.0
    planner_proxy_url: str | None = None
    planner_event_callback: object | None = None
    # Optional isolated planner cache for an experiment. Empty keeps the shared
    # dataset cache; experimental runs should pass a fresh path explicitly.
    planner_cache_path: str = ""
    # 0 = the IRCoT default (40). Reasoning planners spend the budget on hidden
    # tokens and return an empty query at 40, the same trap as the reader.
    planner_max_tokens: int = 0


DEFAULT = Config()
