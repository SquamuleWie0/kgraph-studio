"""End-to-end CLI.

    python -m kgrag.cli build --n 200          # corpus + indexes
    python -m kgrag.cli eval                   # E0/E1: retrieval table
    python -m kgrag.cli answer                 # E2: EM/F1/joint
    python -m kgrag.cli search "who directed X"
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import chunk as chunk_mod
from . import context as context_mod
from . import metrics
from .config import DEFAULT, Config
from .decompose import Decomposer
from .dense import DenseIndex
from .pipeline import GRAPH_CONFIGS, RERANK_CONFIGS, ROUTE_CONFIGS, Pipeline

_ACTIVE_PROGRESS_PATH: Path | None = None


def _dense_name(embed_model: str) -> str:
    # default model keeps the plain name; any override gets its own file so
    # swapping models never silently reuses another model's vectors
    if not embed_model or embed_model == "BAAI/bge-small-en-v1.5":
        return "dense.npz"
    tag = embed_model.split("/")[-1].replace("-", "_").replace(".", "_")
    return f"dense_{tag}.npz"


def _paths(cfg: Config) -> dict[str, Path]:
    root = Path(cfg.data_dir)
    return {
        "raw": root / "raw" / "dev.parquet",
        "corpus": root / "corpus",
        "index": root / "index",
        "questions": root / "corpus" / "questions.jsonl",
        "paragraphs": root / "corpus" / "paragraphs.jsonl",
        "chunks": root / "index" / "chunks.jsonl",
        "bm25": root / "index" / "bm25.pkl",
        "dense": root / "index" / _dense_name(cfg.retrieval.embed_model),
        "graph": Path(cfg.graph_file) if getattr(cfg, "graph_file", "") else root / "index" / "graph.json",
    }


def cmd_build(args: argparse.Namespace) -> None:
    from . import data as data_mod
    cfg = _defaults(args)
    p = _paths(cfg)
    raw = Path(cfg.data_dir) / "raw" / args.raw
    if raw.suffix == ".jsonl":
        stats = data_mod.build_musique(raw, p["corpus"], n=args.n, seed=cfg.seed)
    else:
        stats = data_mod.build(raw, p["corpus"], n=args.n, seed=cfg.seed)
    print("corpus:", json.dumps(stats, ensure_ascii=False))

    paragraphs = [json.loads(l) for l in p["paragraphs"].open(encoding="utf-8")]
    chunks: list[dict] = []
    for para in paragraphs:
        text = chunk_mod.paragraph_text(para["title"], para["sentences"])
        chunks.extend(
            chunk_mod.split(
                para["pid"],
                text,
                max_words=cfg.chunk.max_words,
                overlap=cfg.chunk.overlap_words,
            )
        )
    p["chunks"].parent.mkdir(parents=True, exist_ok=True)
    with p["chunks"].open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"chunks: {len(chunks)} (from {len(paragraphs)} paragraphs)")

    # dense index
    t0 = time.time()
    dense = DenseIndex(cfg.retrieval.embed_model)
    texts = [c["text"] for c in chunks]
    mat = dense.encode_docs(texts)
    DenseIndex.save(p["dense"], [c["chunk_id"] for c in chunks], mat)
    print(f"dense: {mat.shape} in {time.time() - t0:.1f}s -> {p['dense']}")

    # bm25 is cheap enough to rebuild per query at this scale, but caching the
    # token statistics keeps eval honest about latency
    t0 = time.time()
    from .bm25 import BM25
    import pickle

    bm25 = BM25(texts, k1=cfg.retrieval.bm25_k1, b=cfg.retrieval.bm25_b)
    with p["bm25"].open("wb") as f:
        pickle.dump({"docs_tokens": bm25.docs_tokens, "k1": bm25.k1, "b": bm25.b}, f)
    print(f"bm25: {len(bm25.docs_tokens)} docs in {time.time() - t0:.1f}s")


def _load(cfg: Config, allow_sparse: bool = False):
    p = _paths(cfg)
    chunks = [json.loads(l) for l in p["chunks"].open(encoding="utf-8")]
    if allow_sparse:
        # The Web console must not try downloading an embedding model just
        # because an old dense artifact exists. It can still run BM25/IRCoT.
        ids, mat = [c["chunk_id"] for c in chunks], None
    elif not p["dense"].exists():
        # CLI builds retain the original dense-index-on-first-use behavior.
        print(f"dense index for {cfg.retrieval.embed_model} not found, encoding...", flush=True)
        dense = DenseIndex(cfg.retrieval.embed_model)
        mat = dense.encode_docs([c["text"] for c in chunks])
        DenseIndex.save(p["dense"], [c["chunk_id"] for c in chunks], mat)
        print(f"dense: {mat.shape} -> {p['dense']}")
        ids, mat = DenseIndex.load(p["dense"])
    else:
        ids, mat = DenseIndex.load(p["dense"])
    chunk_text = {c["chunk_id"]: c["text"] for c in chunks}
    chunk_to_pid = {c["chunk_id"]: c["pid"] for c in chunks}
    return chunks, ids, mat, chunk_text, chunk_to_pid


def _select_questions(cfg: Config, args: argparse.Namespace) -> list[dict]:
    p = _paths(cfg)
    questions = [json.loads(l) for l in p["questions"].open(encoding="utf-8")]
    exclude_qid_file = getattr(args, "exclude_qid_file", "")
    if exclude_qid_file:
        exclude_path = Path(exclude_qid_file)
        if not exclude_path.exists():
            raise SystemExit(f"QID exclusion file not found: {exclude_path}")
        raw = exclude_path.read_text(encoding="utf-8").strip()
        try:
            parsed = json.loads(raw)
            excluded = parsed.get("qid_manifest", []) if isinstance(parsed, dict) else parsed
            if not isinstance(excluded, list):
                raise ValueError
            excluded = {str(qid) for qid in excluded}
        except (json.JSONDecodeError, ValueError):
            excluded = {line.strip() for line in raw.splitlines() if line.strip()}
        questions = [q for q in questions
                     if q.get("qid", q.get("id")) not in excluded]
    qid_file = getattr(args, "qid_file", "")
    if qid_file:
        manifest_path = Path(qid_file)
        if not manifest_path.exists():
            raise SystemExit(f"QID manifest not found: {manifest_path}")
        raw = manifest_path.read_text(encoding="utf-8").strip()
        try:
            manifest = json.loads(raw)
            if not isinstance(manifest, list):
                raise ValueError
            qids = [str(qid) for qid in manifest]
        except (json.JSONDecodeError, ValueError):
            qids = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(qids) != len(set(qids)):
            raise SystemExit("QID manifest contains duplicates")
        by_qid = {q.get("qid", q.get("id")): q for q in questions}
        missing = [qid for qid in qids if qid not in by_qid]
        if missing:
            raise SystemExit(f"QID manifest has unknown IDs (first 5): {missing[:5]}")
        questions = [by_qid[qid] for qid in qids]
    elif getattr(args, "hop_sample", 0):
        import random

        rng = random.Random(cfg.seed)
        by: dict[str, list[dict]] = {f"{hop}hop": [] for hop in (2, 3, 4)}
        for q in questions:
            if q.get("type") in by:
                by[q["type"]].append(q)
        if any(len(group) < args.hop_sample for group in by.values()):
            raise SystemExit("not enough questions for the requested balanced hop sample")
        questions = [q for hop in (2, 3, 4)
                     for q in rng.sample(by[f"{hop}hop"], args.hop_sample)]
    elif args.sample:
        # question order is grouped by type, so a plain [:N] slice measures one
        # class only; stratify to keep the by-type table comparable
        import random

        rng = random.Random(cfg.seed)
        by: dict[str, list[dict]] = {}
        for q in questions:
            by.setdefault(q["type"], []).append(q)
        per = max(1, args.sample // len(by))
        questions = [q for v in by.values() for q in rng.sample(v, min(per, len(v)))]
    if args.limit:
        questions = questions[: args.limit]
    return questions


def _make_pipeline(cfg: Config, want: set[str], no_rerank: bool = False,
                   decomp: str = "off", rule_mode: str = "entity",
                   chunks=None, ids=None, mat=None, chunk_text=None, chunk_to_pid=None,
                   use_rel: bool = True, titles: dict | None = None) -> Pipeline:
    p = _paths(cfg)
    if chunks is None:
        chunks, ids, mat, chunk_text, chunk_to_pid = _load(cfg)
    if titles is None and (_paths(cfg)["paragraphs"]).exists():
        titles = {r["pid"]: r["title"]
                  for r in map(json.loads, _paths(cfg)["paragraphs"].open(encoding="utf-8"))}
    need_rerank = bool(want & RERANK_CONFIGS) and not no_rerank
    dec = None
    if want & {"fed", "hybrid+decompose", "hybrid+decompose+rerank"} and decomp != "off":
        dec = Decomposer(mode=decomp, max_hops=cfg.retrieval.decomp_max_hops, rule_mode=rule_mode,
                         cache_path=Path(cfg.data_dir) / "cache" / "decompose.jsonl")
    return Pipeline(cfg, chunks, ids, mat, chunk_text, chunk_to_pid, graph_path=p["graph"],
                    rerank=need_rerank,
                    graph=bool(want & (GRAPH_CONFIGS | ROUTE_CONFIGS)), decomposer=dec,
                    use_rel=use_rel, titles=titles)


def _check_configs(names: list[str]) -> None:
    from .pipeline import KNOWN_CONFIGS

    unknown = [n for n in names if n not in KNOWN_CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config(s): {', '.join(unknown)}\n"
                         f"known: {', '.join(sorted(KNOWN_CONFIGS))}")


def _check_planner_cache(cfg: Config) -> Path:
    path = (Path(cfg.planner_cache_path) if getattr(cfg, "planner_cache_path", "")
            else Path(cfg.data_dir) / "cache" / "ircot.jsonl")
    if getattr(cfg, "require_fresh_planner_cache", False) and path.exists() and path.stat().st_size:
        raise SystemExit(f"planner cache is not empty; refusing a fresh run: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _check_planner_budget(cfg: Config) -> None:
    """Fail before paying when a reasoning planner cannot emit visible text."""
    model = (getattr(cfg, "planner_model", "") or "").lower()
    budget = getattr(cfg, "planner_max_tokens", 0) or 40
    if any(name in model for name in ("luna", "qwen", "kimi")) and budget < 800:
        raise SystemExit(
            f"reasoning planner {cfg.planner_model} needs "
            "--planner-max-tokens >= 800; smaller budgets produced null content")


def _serialize_candidate_trace(candidates: dict[str, list[str]],
                              chunk_to_pid: dict[str, str]) -> dict[str, list[dict]]:
    """Persist final ordered candidates; raw retrieval scores aren't exposed by Pipeline."""
    return {
        arm: [{"rank": rank, "chunk_id": chunk_id,
               "pid": chunk_to_pid.get(chunk_id)}
              for rank, chunk_id in enumerate(ranked, start=1)]
        for arm, ranked in candidates.items()
    }


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = _defaults(args)
    _check_planner_budget(cfg)
    planner_cache = _check_planner_cache(cfg)
    p = _paths(cfg)
    chunks, ids, mat, chunk_text, chunk_to_pid = _load(cfg)
    questions = _select_questions(cfg, args)
    configs = args.configs.split(",")
    _check_configs(configs)
    # Keep a durable execution ledger separate from the final aggregate JSON.
    # The latter is intentionally written only after every question finishes;
    # this ledger makes long remote-model runs observable while they execute.
    run_id = time.strftime("%Y%m%dT%H%M%S") + f"_{os.getpid()}"
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    progress_path = log_dir / f"eval_{run_id}.jsonl"

    def progress(event: dict) -> None:
        global _ACTIVE_PROGRESS_PATH
        if event.get("event") == "run_started":
            _ACTIVE_PROGRESS_PATH = progress_path
        event = {"run_id": run_id, "ts": time.time(), **event}
        with progress_path.open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(event, ensure_ascii=False) + "\n")
            pf.flush()
        if event.get("event") in {"run_finished", "run_failed", "run_interrupted"}:
            _ACTIVE_PROGRESS_PATH = None

    progress({
        "event": "run_started", "pid": os.getpid(), "cmd": "eval",
        "data_dir": cfg.data_dir, "configs": configs, "n_questions": len(questions),
        "qid_file": getattr(args, "qid_file", ""),
        "planner_cache": str(planner_cache),
        "qid_manifest_sha256": hashlib.sha256("\n".join(
            q.get("qid", q.get("id")) for q in questions).encode()).hexdigest(),
    })
    print(f"progress log -> {progress_path}", flush=True)
    pipe = _make_pipeline(cfg, set(configs), no_rerank=args.no_rerank, decomp=args.decomp,
                          rule_mode=args.rule_mode, chunks=chunks, ids=ids, mat=mat,
                          chunk_text=chunk_text, chunk_to_pid=chunk_to_pid,
                          use_rel=not getattr(args, "no_rel", False))

    rows: dict[str, dict] = {}
    latencies: list[float] = []
    save_trace = getattr(args, "save_candidate_trace", False)
    per_question: dict[str, dict] | None = (
        {} if args.save_per_question or save_trace else None)
    planner_audit = {"calls": 0, "status_counts": {}, "degraded_questions": 0,
                     "fallbacks": 0}
    # Full retrieval panel used for prospective GraphRAG comparisons.
    recall_ks = (1, 2, 5, 10, 15, 20)

    for index, q in enumerate(questions, start=1):
        qtext = q["question"]
        t0 = time.time()
        active_configs = set(configs)
        if q.get("type") != "3hop":
            active_configs.discard("ircot_path_fuse")
        if q.get("type") != "4hop":
            active_configs.discard("ircot_path_dualquery")
        cand = pipe.candidates(qtext, active_configs)
        latencies.append((time.time() - t0) * 1000)
        current_plan_traces = getattr(pipe, "_last_plan_trace_by_config", {})
        question_degraded = False
        for trace in current_plan_traces.values():
            for step in trace:
                status = step.get("planner_status", "UNKNOWN")
                counts = planner_audit["status_counts"]
                counts[status] = counts.get(status, 0) + 1
                planner_audit["calls"] += 1
                planner_audit["fallbacks"] += bool(step.get("used_fallback"))
                question_degraded |= status == "API_ERROR"
        planner_audit["degraded_questions"] += question_degraded

        for name in configs:
            lst = cand.get(name)
            if lst is None:
                continue
            r = rows.setdefault(
                name, {
                    **{f"soft@{k}": [] for k in recall_ks},
                    **{f"all@{k}": [] for k in recall_ks},
                    **{f"any@{k}": [] for k in recall_ks},
                    "mrr": [], "by_type": {},
                }
            )
            for k in recall_ks:
                all_hit, soft = metrics.recall_at_k(lst, chunk_to_pid, q["gold_pids"], k)
                r[f"soft@{k}"].append(soft)
                r[f"all@{k}"].append(all_hit)
                r[f"any@{k}"].append(float(soft > 0))
            r["mrr"].append(metrics.mrr(lst, chunk_to_pid, q["gold_pids"]))
            r["by_type"].setdefault(q["type"], []).append(
                metrics.recall_soft(lst, chunk_to_pid, q["gold_pids"], 5))
            if per_question is not None:
                qid = q.get("qid", q.get("id"))
                record = per_question.setdefault(qid, {"type": q["type"], "configs": {}})
                if name == "g6_adaptive" and getattr(pipe, "_last_adaptive_trace", {}):
                    record.setdefault("graph_retrieval_trace", {})[name] = pipe._last_adaptive_trace
                if name in current_plan_traces:
                    record.setdefault("graph_plan_trace", {})[name] = current_plan_traces[name]
                    trace = current_plan_traces[name]
                    status_counts: dict[str, int] = {}
                    for step in trace:
                        status = step.get("planner_status", "UNKNOWN")
                        status_counts[status] = status_counts.get(status, 0) + 1
                    record.setdefault("graph_planner_audit", {})[name] = {
                        "calls": len(trace), "status_counts": status_counts,
                        "degraded": any(step.get("planner_status") == "API_ERROR"
                                         for step in trace),
                        "fallbacks": sum(bool(step.get("used_fallback")) for step in trace),
                    }
                config_metrics = {"mrr": metrics.mrr(lst, chunk_to_pid, q["gold_pids"])}
                for k in recall_ks:
                    all_hit, soft = metrics.recall_at_k(
                        lst, chunk_to_pid, q["gold_pids"], k)
                    config_metrics.update({
                        f"recall@{k}": soft,
                        f"recall_all@{k}": all_hit,
                        f"recall_any@{k}": float(soft > 0),
                    })
                record["configs"][name] = config_metrics
                if save_trace:
                    record.setdefault("candidate_trace", {})[name] = _serialize_candidate_trace(
                        {name: lst}, chunk_to_pid)[name]

        # One durable record per question. This is usable even if the process
        # is interrupted before the aggregate result is written.
        completed = per_question.get(q.get("qid", q.get("id")), {}) if per_question is not None else {}
        progress({
            "event": "question_complete", "index": index,
            "total": len(questions), "qid": q.get("qid", q.get("id")),
            "hop": q.get("type"), "degraded": question_degraded,
            "configs": completed.get("configs", {}),
            "planner_audit": completed.get("graph_planner_audit", {}),
            "graph_retrieval_trace": completed.get("graph_retrieval_trace", {}),
            **({"candidate_trace": completed.get("candidate_trace", {})}
               if save_trace else {}),
        })
        print(f"progress {index}/{len(questions)} qid={q.get('qid', q.get('id'))} "
              f"hop={q.get('type')} degraded={question_degraded}", flush=True)

    mean = lambda xs: sum(xs) / max(1, len(xs))
    print(f"\nquestions={len(questions)}  paragraphs={len(set(chunk_to_pid.values()))}  chunks={len(ids)}")
    print("metric: soft = |top_k ∩ gold| / |gold| (HippoRAG 官方口径)；all = 全部命中；any = 至少一跳")
    header = (f"{'config':16s} " + " ".join(f"R@{k:>2}" for k in recall_ks)
              + f" {'all@15':>6s} {'any@15':>6s} {'MRR':>6s}")
    print(header)
    print("-" * len(header))
    for name in configs:
        r = rows.get(name)
        if not r:
            print(f"{name:16s}  (skipped)")
            continue
        values = " ".join(f"{mean(r[f'soft@{k}']):6.3f}" for k in recall_ks)
        print(f"{name:16s} {values} {mean(r['all@15']):6.3f} "
              f"{mean(r['any@15']):6.3f} {mean(r['mrr']):6.3f}")

    if pipe.route_note():
        print(pipe.route_note())
    graph_planner_configs = set(configs) & {
        "ircot_path", "ircot_path_fuse", "ircot_path_dualquery", "ircot_softgraph"}
    graph_planner_configs = {
        name for name in graph_planner_configs
        if any(name in record.get("configs", {}) for record in (per_question or {}).values())
    } if per_question is not None else graph_planner_configs
    if graph_planner_configs and planner_audit["degraded_questions"]:
        print(f"WARNING: graph path planner API failed on "
              f"{planner_audit['degraded_questions']} question(s); evaluation is degraded")

    out = Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    # results from different datasets share one folder: tag the filename so a
    # hotpot run can never clobber the 2Wiki table (this bit us once already)
    tag = "" if cfg.data_dir == "data" else "_" + Path(cfg.data_dir).name.replace("data_", "")
    # an embed-model override gets its own result file too: it measures a
    # different index, and overwriting the default-model baseline would lose it
    model_tag = ""
    if cfg.retrieval.embed_model != "BAAI/bge-small-en-v1.5":
        model_tag = "_" + _dense_name(cfg.retrieval.embed_model)[len("dense_"):-len(".npz")]
    # an IRCoT prompt variant retrieves a different candidate list: its recall
    # table is a different measurement and must not overwrite the v1 baseline
    if cfg.retrieval.ircot_prompt not in ("", "v1"):
        model_tag += f"_ir{cfg.retrieval.ircot_prompt}"
    if cfg.retrieval.ircot_snippet_chars != 240:
        model_tag += f"_snip{cfg.retrieval.ircot_snippet_chars}"
    if getattr(cfg, "planner_model", ""):
        planner_tag = cfg.planner_model.replace("-", "").replace(".", "")
        planner_tag = planner_tag.replace("/", "").replace(":", "")
        model_tag += "_pm" + planner_tag
    active_path_configs = {
        name for name in configs
        if any(name in record.get("configs", {}) for record in (per_question or {}).values())
    } if per_question is not None else set(configs)
    if "ircot_path" in active_path_configs:
        model_tag += "_pathv7"
    if "ircot_path_fuse" in active_path_configs:
        model_tag += "_pathfusev7"
    if "ircot_path_dualquery" in active_path_configs:
        model_tag += "_pathdualqueryv8"
    if "ircot_softgraph" in active_path_configs:
        model_tag += "_softgraphv1"
    qids = [q.get("qid", q.get("id")) for q in questions]
    qid_manifest = "\n".join(qids)
    # The question manifest is part of the experiment identity. Without this
    # tag, two same-sized samples with the same knobs silently overwrite each
    # other's result file.
    model_tag += "_q" + hashlib.sha256(qid_manifest.encode()).hexdigest()[:10]
    payload = {
        "n_questions": len(questions),
        "qid_manifest": qids,
        "qid_manifest_sha256": hashlib.sha256(qid_manifest.encode()).hexdigest(),
        "embed_model": cfg.retrieval.embed_model,
        "ircot_snippet_chars": cfg.retrieval.ircot_snippet_chars,
        "metric_note": "soft recall = |top_k & gold| / |gold| (HippoRAG-compatible)",
        "configs": {
            name: {
                "n_questions": len(r["soft@5"]),
                **{f"recall@{k}": mean(r[f"soft@{k}"]) for k in recall_ks},
                **{f"recall_all@{k}": mean(r[f"all@{k}"]) for k in recall_ks},
                **{f"recall_any@{k}": mean(r[f"any@{k}"]) for k in recall_ks},
                "mrr": mean(r["mrr"]),
                "by_type@5": {t: mean(v) for t, v in r["by_type"].items()},
            }
            for name, r in rows.items()
        },
        "latency_ms_per_query": mean(latencies),
    }
    if pipe.route_counts:
        payload["route_counts"] = dict(pipe.route_counts)
    if graph_planner_configs:
        payload["graph_planner_audit"] = {
            **planner_audit,
            "valid_evaluation": planner_audit["degraded_questions"] == 0,
        }
    payload["planner_runtime"] = {
        style: {
            "successful_uncached_calls": engine.calls,
            "failed_calls": engine.failed,
            "error_categories": dict(engine.errors),
            "input_tokens": engine.llm.in_tokens,
            "output_tokens": engine.llm.out_tokens,
        }
        for style, engine in getattr(pipe, "_ircot_by_style", {}).items()
    }
    if per_question is not None:
        payload["per_question"] = per_question
    paired_tag = "_paired" if per_question is not None else ""
    dst = out / f"e0_{len(questions)}q{tag}{model_tag}{paired_tag}.json"
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nsaved -> {dst}   latency {mean(latencies):.0f} ms/query")
    progress({
        "event": "run_finished", "n_completed": len(questions),
        "output": str(dst), "planner_audit": payload.get("graph_planner_audit", {}),
        "planner_runtime": payload.get("planner_runtime", {}),
    })

    last = configs[-1]
    if last in rows:
        print(f"\nR@5 by question type ({last}):")
        for t, v in sorted(rows[last]["by_type"].items()):
            print(f"  {t:20s} {mean(v):.3f}  (n={len(v)})")


def cmd_answer(args: argparse.Namespace) -> None:
    """E2: retrieval -> L4 context -> fixed reader -> EM / F1 / joint.

    joint is the only metric that matters to a user: the answer is correct *and*
    every gold paragraph is in the context. An arm can win on EM by guessing
    from one hop while its citation is still half wrong.
    """
    from .reader import Reader, select_chain

    if getattr(args, "reader_batch", False) and not getattr(args, "reader_model", ""):
        raise SystemExit("--reader-batch requires --reader-model")

    cfg = _defaults(args)
    _check_planner_budget(cfg)
    planner_batch = bool(getattr(cfg, "planner_batch", False))
    if planner_batch:
        if not getattr(cfg, "planner_model", ""):
            raise SystemExit("--planner-batch requires --planner-model")
        if args.configs != "ircot" or cfg.retrieval.ircot_prompt != "v3":
            raise SystemExit(
                "Planner Batch is intentionally limited to --configs ircot "
                "--ircot-prompt v3")
        if getattr(args, "context_select", False):
            raise SystemExit("Planner Batch final-run path does not support context selection")
        if (getattr(args, "adaptive_expansion", False)
                or getattr(args, "retry_refusal", False)
                or getattr(args, "chain_vote", False)):
            raise SystemExit("Planner Batch final-run path does not support multi-chain retries")
    planner_cache = _check_planner_cache(cfg)
    from .cascade import stages, with_budget
    adaptive = getattr(args, "adaptive_expansion", False)
    retry = getattr(args, "retry_refusal", False) or adaptive
    if adaptive and cfg.retrieval.ircot_snippet_chars != 240:
        raise SystemExit("--adaptive-expansion starts at --ircot-snippet-chars 240")
    vote = getattr(args, "chain_vote", False)
    if (retry or vote) and (args.configs != "ircot" or cfg.retrieval.ircot_prompt != "v3"
                  or cfg.retrieval.context_select):
        raise SystemExit("multi-chain reading needs --configs ircot --ircot-prompt v3 without context selection")
    p = _paths(cfg)
    chunks, ids, mat, chunk_text, chunk_to_pid = _load(cfg)
    paragraphs = [json.loads(line) for line in p["paragraphs"].open(encoding="utf-8")]
    titles = {r["pid"]: r["title"] for r in paragraphs}
    sentences_by_pid = {r["pid"]: r.get("sentences", []) for r in paragraphs}
    chunk_offset = {c["chunk_id"]: c.get("offset", 0) for c in chunks}
    questions = _select_questions(cfg, args)
    configs = args.configs.split(",")
    _check_configs(configs)
    run_id = time.strftime("%Y%m%dT%H%M%S") + f"_{os.getpid()}"
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    progress_path = log_dir / f"answer_{run_id}.jsonl"

    def progress(event: dict) -> None:
        global _ACTIVE_PROGRESS_PATH
        if event.get("event") == "run_started":
            _ACTIVE_PROGRESS_PATH = progress_path
        event = {"run_id": run_id, "ts": time.time(), **event}
        with progress_path.open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(event, ensure_ascii=False) + "\n")
            pf.flush()
        if event.get("event") in {"run_finished", "run_failed", "run_interrupted"}:
            _ACTIVE_PROGRESS_PATH = None

    progress({"event": "run_started", "pid": os.getpid(), "cmd": "answer",
              "data_dir": cfg.data_dir, "configs": configs,
              "n_questions": len(questions), "qid_file": getattr(args, "qid_file", ""),
              "planner_cache": str(planner_cache),
              "reader_cache": str(getattr(args, "reader_cache", "") or
                                  (Path(cfg.data_dir) / "cache" / "reader.jsonl")),
              "planner_model": getattr(cfg, "planner_model", "") or "default",
              "planner_batch": planner_batch,
              "planner_batch_max_requests": getattr(
                  cfg, "planner_batch_max_requests", 50),
              "planner_batch_stall_timeout_seconds": getattr(
                  cfg, "planner_batch_stall_timeout_seconds", 1800.0),
              "planner_batch_sync_fallback_workers": getattr(
                  cfg, "planner_batch_sync_fallback_workers", 0),
              "planner_prompt": cfg.retrieval.ircot_prompt,
              "planner_rounds": cfg.retrieval.ircot_rounds,
              "planner_max_tokens": getattr(cfg, "planner_max_tokens", 0) or 40,
              "reader_model": getattr(args, "reader_model", "") or "default",
              "reader_batch": bool(getattr(args, "reader_batch", False)
                                   or getattr(args, "reader_model", "").endswith(":batch")),
              "reader_batch_stall_timeout_seconds": getattr(
                  args, "reader_batch_stall_timeout_seconds", 1800.0),
              "reader_batch_stall_sync_fallback_workers": getattr(
                  args, "reader_batch_stall_sync_fallback_workers", 0),
              "reader_prompt": getattr(args, "reader_prompt", "v1"),
              "reader_max_tokens": getattr(args, "reader_max_tokens", 0) or 40,
              "top_k": args.top_k,
              "qid_manifest_sha256": hashlib.sha256("\n".join(
                  q.get("qid", q.get("id")) for q in questions).encode()).hexdigest()})
    print(f"progress log -> {progress_path}", flush=True)
    cfg.planner_event_callback = progress
    pipe = _make_pipeline(cfg, set(configs), no_rerank=args.no_rerank, decomp=args.decomp,
                          rule_mode=args.rule_mode, chunks=chunks, ids=ids, mat=mat,
                          chunk_text=chunk_text, chunk_to_pid=chunk_to_pid,
                          use_rel=not getattr(args, "no_rel", False))

    t0 = time.time()
    # the oracle arm hands the reader the gold paragraphs themselves. It is the
    # reader's ceiling: if oracle EM is low, retrieval is not the bottleneck and
    # the prompt/reader is; if it is high, every gap below is a retrieval gap.
    first_chunk: dict[str, str] = {}
    for c in chunks:
        first_chunk.setdefault(c["pid"], c["chunk_id"])

    # BGEC-lite: one call per (question, candidate pool). Created once so the
    # cache and the failure counter are shared; None means the flag is off.
    selector = None
    if cfg.retrieval.context_select:
        from .select import Selector
        selector = Selector(cache_path=Path(cfg.data_dir) / "cache" / "select.jsonl")

    jobs: list[dict] = []
    route_by_type: dict[str, dict[str, int]] = {}
    retrieval_pipes: list[Pipeline] = [pipe]
    batched_ircot: list[dict] | None = None
    manifest_hash = hashlib.sha256("\n".join(
        q.get("qid", q.get("id")) for q in questions).encode()).hexdigest()
    index_files = {name: {"size": file.stat().st_size, "mtime_ns": file.stat().st_mtime_ns}
                   for name, file in (("chunks", p["chunks"]), ("dense", p["dense"]))
                   if file.exists()}
    checkpoint_identity = {
        "data_dir": str(Path(cfg.data_dir)), "qid_manifest_sha256": manifest_hash,
        "configs": configs, "top_k": args.top_k, "max_words": args.max_words,
        "context_format": getattr(args, "context_format", "titled"),
        "ircot_prompt": cfg.retrieval.ircot_prompt,
        "ircot_rounds": cfg.retrieval.ircot_rounds,
        "ircot_snippet_chars": cfg.retrieval.ircot_snippet_chars,
        "planner_model": getattr(cfg, "planner_model", ""),
        "planner_max_tokens": getattr(cfg, "planner_max_tokens", 0),
        "planner_batch": planner_batch,
        "embed_model": cfg.retrieval.embed_model, "index_files": index_files,
    }
    checkpoint_sha = hashlib.sha256(json.dumps(
        checkpoint_identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    checkpoint_dir = Path(cfg.data_dir) / "cache" / "retrieval_jobs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"answer_{checkpoint_sha[:20]}.jsonl"
    checkpoint_rows: dict[str, dict] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.open(encoding="utf-8"):
            try:
                checkpoint = json.loads(line)
            except json.JSONDecodeError:
                continue
            if checkpoint.get("identity_sha256") == checkpoint_sha and checkpoint.get("qid"):
                checkpoint_rows[str(checkpoint["qid"])] = checkpoint
    if not checkpoint_path.exists():
        with checkpoint_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "header", "identity": checkpoint_identity,
                                     "identity_sha256": checkpoint_sha},
                                    ensure_ascii=False) + "\n")
            handle.flush()
    progress({"event": "retrieval_checkpoint_ready", "path": str(checkpoint_path),
              "identity_sha256": checkpoint_sha,
              "resumed_questions": len(checkpoint_rows),
              "total_questions": len(questions)})
    if planner_batch:
        planner_started = time.perf_counter()
        batched_ircot = pipe.ircot_candidates_many(
            [q["question"] for q in questions], progress=progress)
        progress({
            "event": "planner_all_waves_complete",
            "questions": len(questions),
            "elapsed_seconds": time.perf_counter() - planner_started,
            "batch_ids": [
                batch_id
                for engine in getattr(pipe, "_ircot_by_style", {}).values()
                for batch_id in getattr(engine.llm, "batch_ids", [])
            ],
        })
    def retrieve_one(qi_q, active_pipe=pipe):
        qi, q = qi_q
        if batched_ircot is not None:
            batch_item = batched_ircot[qi]
            cand = {"ircot": batch_item["ranking"]}
            retrieval_ms = batch_item["retrieval_ms"]
        else:
            retrieval_started = time.perf_counter()
            cand = active_pipe.candidates(q["question"], set(configs))
            retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        question_jobs = []
        for name in configs:
            if name == "oracle":
                lst = [first_chunk[x] for x in q["gold_pids"] if x in first_chunk]
            else:
                lst = cand.get(name)
            if lst is None:
                continue
            if selector is not None and name != "oracle":
                # oracle deliberately skips it: its ceiling must stay the
                # reader's, not the selector's
                from .select import apply as apply_select
                lst = apply_select(selector, q["question"], lst, chunk_text, chunk_to_pid,
                                   titles, pool=cfg.retrieval.select_pool, k=args.top_k)
            # *_stop arms carry their own per-question k (stop_k(rounds));
            # everything else keeps the CLI's top_k unchanged
            k = args.top_k
            if name.endswith("_stop") and active_pipe.last_stop_k:
                k = min(args.top_k, active_pipe.last_stop_k)
            ctx, passages = context_mod.build(
                lst, chunk_text, chunk_to_pid, titles, chunk_offset,
                top_k=k, max_words=args.max_words,
                header=getattr(args, "context_format", "titled") or "titled")
            if batched_ircot is not None:
                planner_trace = [dict(step) for step in batch_item["planner_trace"]]
                retrieval_rounds = [list(round_ids) for round_ids in batch_item["rounds"]]
            else:
                planner_trace = [dict(step) for step in
                                 getattr(active_pipe, "_last_plan_trace_by_config", {}).get(name, [])]
                retrieval_rounds = [list(round_ids) for round_ids in
                                    getattr(active_pipe, "_last_rounds_list", [])]
            question_jobs.append({"qi": qi, "config": name, "ctx": ctx,
                                  "passages": passages, "ranked_chunk_ids": lst,
                                  "retrieval_ms": retrieval_ms,
                                  "planner_trace": planner_trace,
                                  "retrieval_rounds": retrieval_rounds})
        return qi, q, question_jobs, active_pipe.last_route

    def restore_one(qi_q):
        if planner_batch:
            return None
        qi, q = qi_q
        qid = str(q.get("qid", q.get("id")))
        saved = checkpoint_rows.get(qid)
        if not saved:
            return None
        restored_jobs = []
        for item in saved.get("jobs", []):
            ctx, passages = context_mod.build(
                item["ranked_chunk_ids"], chunk_text, chunk_to_pid, titles, chunk_offset,
                top_k=item.get("context_top_k", args.top_k),
                max_words=item.get("max_words", args.max_words),
                header=item.get("context_format", args.context_format))
            restored_jobs.append({
                "qi": qi, "config": item["config"], "ctx": ctx, "passages": passages,
                "ranked_chunk_ids": item["ranked_chunk_ids"],
                "retrieval_ms": item["retrieval_ms"],
                "planner_trace": item.get("planner_trace", []),
                "retrieval_rounds": item.get("retrieval_rounds", []),
            })
        return qi, q, restored_jobs, saved.get("route", "")

    def persist_checkpoint(q, question_jobs, route):
        qid = str(q.get("qid", q.get("id")))
        if qid in checkpoint_rows:
            return
        data = {"kind": "question", "identity_sha256": checkpoint_sha, "qid": qid,
                "route": route, "jobs": [{
                    "config": job["config"],
                    "ranked_chunk_ids": job["ranked_chunk_ids"],
                    "retrieval_ms": job["retrieval_ms"],
                    "planner_trace": job.get("planner_trace", []),
                    "retrieval_rounds": job.get("retrieval_rounds", []),
                    "context_top_k": args.top_k, "max_words": args.max_words,
                    "context_format": getattr(args, "context_format", "titled"),
                } for job in question_jobs]}
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(data, ensure_ascii=False) + "\n")
            handle.flush()
        checkpoint_rows[qid] = data

    parallel_retrieval = (args.workers > 1 and not planner_batch and configs == ["ircot"]
                          and selector is None and not retry and not vote)
    if parallel_retrieval:
        local = threading.local()
        pipes_lock = threading.Lock()

        def threaded_retrieve(item):
            restored = restore_one(item)
            if restored is not None:
                return restored
            if not hasattr(local, "pipe"):
                worker_pipe = copy.copy(pipe)
                worker_pipe._ircot_by_style = {}
                worker_pipe._ircot_lock = threading.Lock()
                worker_pipe._last_plan_trace_by_config = {}
                worker_pipe.route_counts = {}
                local.pipe = worker_pipe
                with pipes_lock:
                    retrieval_pipes.append(worker_pipe)
            return retrieve_one(item, local.pipe)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            retrieved_questions = executor.map(threaded_retrieve, enumerate(questions))
            for completed, (qi, q, question_jobs, last_route) in enumerate(
                    retrieved_questions, start=1):
                persist_checkpoint(q, question_jobs, last_route)
                jobs.extend(question_jobs)
                if last_route:
                    slot = route_by_type.setdefault(q["type"], {})
                    slot[last_route] = slot.get(last_route, 0) + 1
                progress({"event": "retrieval_complete", "index": completed,
                          "question_index": qi + 1,
                          "total": len(questions), "qid": q.get("qid", q.get("id")),
                          "hop": q.get("type"), "jobs_so_far": len(jobs),
                          "retrieval_ms": question_jobs[0]["retrieval_ms"],
                          "planner_steps": len(question_jobs[0].get("planner_trace", []))})
                print(f"progress retrieval {completed}/{len(questions)} "
                      f"qid={q.get('qid', q.get('id'))}", flush=True)
    else:
        def retrieve_or_restore(item):
            return restore_one(item) or retrieve_one(item)

        retrieved_questions = map(retrieve_or_restore, enumerate(questions))
        for completed, (qi, q, question_jobs, last_route) in enumerate(
                retrieved_questions, start=1):
            persist_checkpoint(q, question_jobs, last_route)
            jobs.extend(question_jobs)
            if last_route:
                slot = route_by_type.setdefault(q["type"], {})
                slot[last_route] = slot.get(last_route, 0) + 1
            retrieval_ms = question_jobs[0]["retrieval_ms"]
            progress({"event": "retrieval_complete", "index": completed,
                  "question_index": qi + 1,
                  "total": len(questions), "qid": q.get("qid", q.get("id")),
                  "hop": q.get("type"), "jobs_so_far": len(jobs),
                  "retrieval_ms": retrieval_ms,
                  "planner_steps": len(question_jobs[0].get("planner_trace", []))})
            print(f"progress retrieval {completed}/{len(questions)} "
              f"qid={q.get('qid', q.get('id'))}", flush=True)
    print(f"retrieval + context: {time.time() - t0:.1f}s for {len(jobs)} contexts "
          f"({sum(len(j['ctx']) for j in jobs) / max(1, len(jobs)):.0f} chars avg)")
    planner_failures = {}
    for active_pipe in retrieval_pipes:
        for planner_style, engine in getattr(active_pipe, "_ircot_by_style", {}).items():
            if engine.failed:
                slot = planner_failures.setdefault(planner_style, {"failed": 0, "errors": {}})
                slot["failed"] += engine.failed
                for error, count in engine.errors.items():
                    slot["errors"][error] = slot["errors"].get(error, 0) + count
    if planner_failures:
        if not cfg.planner_batch_allow_unresolved_fallbacks:
            raise SystemExit(
                "planner API failures contaminated retrieval; reader was not started; "
                f"failures={json.dumps(planner_failures, ensure_ascii=False)}"
            )
        warning = {
            "event": "planner_api_errors_allowed_with_trace",
            "failures": planner_failures,
            "policy": ("unresolved planner requests keep an API_ERROR trace and do not "
                       "invent a query; those questions continue with available context"),
        }
        print("WARNING: " + json.dumps(warning, ensure_ascii=False), flush=True)
        progress(warning)
    if selector is not None:
        # a dead selector silently degrades to "no selection", which reads as
        # "the selector did nothing" — say the count out loud
        print(f"selector: {selector.cost_note}")
        if selector.failed:
            print(f"!! {selector.failed} select calls failed: {selector.failure_note}")

    style = getattr(args, "reader_prompt", "v1") or "v1"
    # Reader-model ablation: the shipped pipeline fixes deepseek-chat and never
    # asked whether a stronger reader is the cheaper win. The override is local
    # to the Reader — the IRCoT rounds keep the default model, so their cache
    # still hits and the comparison isolates the reader.
    rmodel = getattr(args, "reader_model", "") or ""
    rllm = None
    if rmodel:
        batch = getattr(args, "reader_batch", False) or rmodel.endswith(":batch")
        if batch:
            from .openrouter_batch import OpenRouterBatch
            rllm = OpenRouterBatch(
                model=rmodel,
                base_url=getattr(args, "reader_base_url", "") or "https://openrouter.ai/api/v1",
                api_key=getattr(args, "reader_api_key", "") or "",
                state_dir=Path(cfg.data_dir) / "cache" / "batches",
                poll_seconds=getattr(args, "batch_poll_seconds", 10.0),
                timeout_seconds=getattr(args, "batch_timeout_seconds", 86400.0),
                proxy_url=getattr(args, "openrouter_proxy", None),
                event_callback=progress,
                sync_fallback_workers=getattr(
                    args, "reader_batch_sync_fallback_workers", 0
                ),
                batch_workers=getattr(args, "reader_batch_workers", 4),
                stall_timeout_seconds=getattr(
                    args, "reader_batch_stall_timeout_seconds", 1800.0
                ),
                stalled_sync_fallback_workers=getattr(
                    args, "reader_batch_stall_sync_fallback_workers", 0
                ),
            )
        else:
            from .llm import LLM
            # OpenRouter-style endpoints: base URL and key ride along with the model
            # override so the IRCoT rounds stay on the shipped relay untouched.
            url = getattr(args, "reader_base_url", "") or (
                "https://openrouter.ai/api/v1" if rmodel == "openai/gpt-6-luna-pro" else None)
            rllm = LLM(model=rmodel, provider="openai" if url else None, base_url=url,
                       api_key=getattr(args, "reader_api_key", "") or None,
                       proxy_url=getattr(args, "openrouter_proxy", None))
    reader_cache = (Path(args.reader_cache) if getattr(args, "reader_cache", "")
                    else Path(cfg.data_dir) / "cache" / "reader.jsonl")
    reader = Reader(llm=rllm,
                    cache_path=reader_cache, style=style,
                    max_tokens=getattr(args, "reader_max_tokens", 0) or 40)
    progress({"event": "reader_started", "jobs": len(jobs), "workers": args.workers,
              "model": reader.llm.model})
    t0 = time.time()
    reader_started = time.perf_counter()
    answers = reader.run([(questions[j["qi"]]["question"], j["ctx"]) for j in jobs], workers=args.workers)
    reader_elapsed = time.perf_counter() - reader_started
    if retry or vote:
        candidates = [{"v3": (a, j["ctx"], j["passages"])} for a,j in zip(answers,jobs,strict=True)]
        # A refusal is a model decision. An empty/failed call is not.
        def chain_failure(stage: str, active_pipe) -> str:
            planner_failures = {
                name: {"failed": engine.failed, "errors": engine.errors}
                for name, engine in active_pipe._ircot_by_style.items() if engine.failed
            }
            details = {"reader_failed": reader.failed,
                       "reader_errors": reader.errors,
                       "planner_failures": planner_failures}
            return f"{stage}; no scores written; failures={json.dumps(details, ensure_ascii=False)}"

        active = pipe
        for size, style_name in list(stages(cfg.retrieval.ircot_snippet_chars, adaptive))[1:]:
            alt = style_name if size == cfg.retrieval.ircot_snippet_chars else f"{style_name}@{size}"
            if reader.failed or any(e.failed for e in pipe._ircot_by_style.values()):
                raise SystemExit(chain_failure("incomplete primary or retry chain", pipe))
            pending = [i for i, a in enumerate(answers) if vote or a.strip().lower() == "unanswerable"]
            if not pending:
                break
            if size != active.cfg.retrieval.ircot_snippet_chars:
                active = with_budget(pipe, size)
            contexts = []
            for i in pending:
                qtext = questions[jobs[i]["qi"]]["question"]
                ranking = active._ircot_candidates(qtext, [], {"ircot"}, planner_style=style_name)["ircot"]
                ctx, passages = context_mod.build(ranking, chunk_text, chunk_to_pid, titles, chunk_offset,
                                                  top_k=args.top_k, max_words=args.max_words,
                                                  header=args.context_format)
                contexts.append((qtext, ctx, passages))
            extra = reader.run([(q, ctx) for q, ctx, _ in contexts], workers=args.workers)
            if reader.failed or any(e.failed for e in active._ircot_by_style.values()) or not all(extra):
                raise SystemExit(chain_failure("incomplete retry chain", active))
            for i, (_, ctx, passages), a in zip(pending, contexts, extra, strict=True):
                jobs[i].setdefault("retried", []).append(alt)
                candidates[i][alt] = (a, ctx, passages)
                selected = select_chain({k:v[0] for k,v in candidates[i].items()}, vote)
                answers[i], chosen_ctx, chosen_passages = candidates[i][selected]
                jobs[i].update(ctx=chosen_ctx, passages=chosen_passages, selected_style=selected)
        if not all(answers):
            raise SystemExit("empty primary answer; no scores written")
    print(f"reader: {time.time() - t0:.1f}s  {reader.cost_note}")
    progress({"event": "reader_complete", "jobs": len(jobs),
              "failed": reader.failed, "model": reader.llm.model,
              "elapsed_seconds": reader_elapsed,
              "calls": reader.calls,
              "batch_ids": getattr(reader.llm, "batch_ids", []),
              "input_tokens": getattr(reader.llm, "in_tokens", None),
              "output_tokens": getattr(reader.llm, "out_tokens", None),
              "cost_usd": getattr(reader.llm, "cost", None)})
    if reader.failed:
        print(f"!! {reader.failed} of {len(jobs)} reader calls failed: {reader.failure_note}")
        # A failed call returns "" and can silently become EM 0. Never write a
        # partial scorecard: even one transport failure contaminates paired EM.
        print("!! Reader 请求存在失败，本轮未写入 results/；修复连接后可从缓存续跑。")
        raise SystemExit(2)

    predict_evidence = bool(getattr(args, "predict_evidence", False))
    evidence_predictions: list[list[list[str]]] = [[] for _ in jobs]
    evidence_elapsed = 0.0
    evidence_calls = 0
    evidence_cost_usd = 0.0
    if predict_evidence:
        if style not in ("ts", "tsfb"):
            raise SystemExit("--predict-evidence requires --reader-prompt ts or tsfb")
        evidence_started = time.perf_counter()
        calls_before = reader.calls
        cost_before = float(getattr(reader.llm, "cost", 0.0) or 0.0)
        evidence_predictions = reader.predict_evidence([
            (
                questions[job["qi"]]["question"],
                reader.quotes_for(questions[job["qi"]]["question"], job["ctx"]),
                answer,
            )
            for job, answer in zip(jobs, answers, strict=True)
        ])
        evidence_elapsed = time.perf_counter() - evidence_started
        evidence_calls = reader.calls - calls_before
        evidence_cost_usd = float(getattr(reader.llm, "cost", 0.0) or 0.0) - cost_before
        if reader.failed:
            raise SystemExit(
                f"evidence generation failed on {reader.failed} response(s); no scores written"
            )
        progress({"event": "evidence_complete", "jobs": len(jobs),
                  "elapsed_seconds": evidence_elapsed,
                  "calls": evidence_calls, "cost_usd": evidence_cost_usd,
                  "batch_ids": getattr(reader.llm, "batch_ids", [])})

    # ---- score ----
    per: dict[str, dict[str, list[float]]] = {}
    # per-question outcomes, kept so a routing rule can be scored offline
    # against the two arms it chooses between (an aggregate table cannot say
    # which questions the walk actually won)
    rows_out: list[dict] = []
    examples: list[tuple[str, str, str, str, float]] = []
    score_started = time.perf_counter()
    for score_index, (j, ans, predicted_evidence) in enumerate(
        zip(jobs, answers, evidence_predictions, strict=True), start=1
    ):
        q = questions[j["qi"]]
        gold = q["answer"]
        em = metrics.exact_match(ans, gold)
        em_rel = metrics.exact_match_relaxed(ans, gold)
        f1 = metrics.f1(ans, gold)
        got = {p_.pid for p_ in j["passages"]}
        evid = 1.0 if all(g in got for g in q["gold_pids"]) else 0.0
        joint = em * evid
        r = per.setdefault(j["config"], {"em": [], "em_rel": [], "f1": [], "evid": [],
                                          "joint": [], "by_type": {}})
        r["em"].append(em)
        r["em_rel"].append(em_rel)
        r["f1"].append(f1)
        r["evid"].append(evid)
        r["joint"].append(joint)
        r["by_type"].setdefault(q["type"], []).append(joint)
        retrieved = j["ranked_chunk_ids"]
        retrieval_metrics = {"mrr": metrics.mrr(retrieved, chunk_to_pid, q["gold_pids"])}
        for k in (2, 5, 10, 15):
            all_hit, soft = metrics.recall_at_k(retrieved, chunk_to_pid, q["gold_pids"], k)
            retrieval_metrics.update({f"recall@{k}": soft,
                                      f"recall_all@{k}": all_hit,
                                      f"recall_any@{k}": float(soft > 0)})
        quotes = reader.quotes_for(q["question"], j["ctx"]) if style in ("ts", "tsfb") else ""
        reader_stages = reader.telemetry_for(q["question"], j["ctx"], ans)
        planner_trace = j.get("planner_trace", [])
        planner_calls = [step.get("planner_request", {}) for step in planner_trace]
        planner_input_tokens = [call.get("prompt_tokens") for call in planner_calls
                                if call.get("prompt_tokens") is not None]
        planner_output_tokens = [call.get("completion_tokens") for call in planner_calls
                                 if call.get("completion_tokens") is not None]
        planner_costs = [call.get("cost_usd") for call in planner_calls
                         if call.get("cost_usd") is not None]
        planner_usage_status = ("exact_provider_usage" if len(planner_input_tokens) == len(planner_calls)
                                and planner_calls else
                                "missing_historical_usage" if not planner_input_tokens else
                                "partial_provider_usage")
        reader_input_tokens = [stage.get("prompt_tokens") for stage in reader_stages.values()
                               if stage.get("prompt_tokens") is not None]
        reader_output_tokens = [stage.get("completion_tokens") for stage in reader_stages.values()
                                if stage.get("completion_tokens") is not None]
        reader_costs = [stage.get("cost_usd") for stage in reader_stages.values()
                        if stage.get("cost_usd") is not None]
        reader_statuses = [stage.get("measurement_status") for stage in reader_stages.values()]
        reader_usage_status = ("missing_historical_usage" if not reader_statuses or
                               all(status in ("missing_historical_usage", "missing")
                                   for status in reader_statuses) else
                               "partial_provider_usage" if any(status not in
                                   ("exact_provider_usage", "not_called") for status in reader_statuses)
                               else "exact_provider_usage")
        from .support import map_quotes_to_support
        support = map_quotes_to_support(quotes, j["passages"], sentences_by_pid)
        rows_out.append({"config": j["config"], "qid": q["qid"], "q": q["question"],
                         "gold": gold, "prediction": ans, "type": q["type"],
                         "em": em, "em_relaxed": em_rel, "f1": f1,
                         "evid": evid, "joint": joint,
                         "reader_quotes": quotes,
                         "reader_citations": [
                             {"n": passage.n, "pid": passage.pid, "title": passage.title}
                             for passage in j["passages"]
                         ],
                         "predicted_supporting_facts": support.facts,
                         "support_mapping_unmatched": support.unmatched_quotes,
                         "planner_trace": j.get("planner_trace", []),
                         "planner_usage": {
                             "measurement_status": planner_usage_status,
                             "prompt_tokens": sum(planner_input_tokens) if planner_input_tokens else None,
                             "completion_tokens": sum(planner_output_tokens) if planner_output_tokens else None,
                             "cost_usd": sum(planner_costs) if planner_costs else None,
                             "calls": len(planner_calls),
                             "duration_ms": sum(int(call.get("duration_ms") or 0)
                                                for call in planner_calls)
                                           if planner_calls and all(call.get("duration_ms") is not None
                                                                    for call in planner_calls) else None,
                         },
                         "reader_stages": reader_stages,
                         "reader_usage": {
                             "measurement_status": reader_usage_status,
                             "prompt_tokens": sum(reader_input_tokens) if reader_input_tokens else None,
                             "completion_tokens": sum(reader_output_tokens) if reader_output_tokens else None,
                             "cost_usd": sum(reader_costs) if reader_costs else None,
                             "stages": len(reader_stages),
                         },
                         "latency_ms": {
                             "retrieval": j["retrieval_ms"],
                             "reader_provider": sum(int(stage.get("duration_ms") or 0)
                                                     for stage in reader_stages.values())
                                                 if reader_stages and all(
                                                     stage.get("duration_ms") is not None
                                                     for stage in reader_stages.values()) else None,
                             "measurement_status": "exact" if reader_stages and all(
                                 stage.get("duration_ms") is not None or
                                 stage.get("measurement_status") == "not_called"
                                 for stage in reader_stages.values()) else "partial_or_historical_missing",
                         },
                         "retrieval_rounds": j.get("retrieval_rounds", []),
                         "gold_pids": q["gold_pids"],
                         "retrieved_pids": list(dict.fromkeys(
                             chunk_to_pid[cid] for cid in retrieved if cid in chunk_to_pid)),
                         "retrieval": retrieval_metrics,
                         "retrieval_ms": j["retrieval_ms"]})
        if predict_evidence:
            rows_out[-1]["predicted_evidence"] = predicted_evidence
        progress({"event": "question_scored", "index": score_index,
                  "total": len(jobs), "qid": q["qid"], "hop": q["type"],
                  "config": j["config"], "em": em, "f1": f1,
                  "evid": evid, "joint": joint,
                  "retrieval": retrieval_metrics,
                  "reader_usage": rows_out[-1]["reader_usage"],
                  "planner_usage": rows_out[-1]["planner_usage"],
                  "reader_stages": rows_out[-1]["reader_stages"],
                  "latency_ms": rows_out[-1]["latency_ms"],
                  "retrieval_round_count": len(j.get("retrieval_rounds", []))})
        if retry or vote:
            rows_out[-1].update(retried=j.get("retried", []), selected_style=j.get("selected_style", "v3"))
        if em == 0 and len(examples) < args.show:
            # only real EM misses: capitalisation / article differences are
            # already normalised away, so raw-string diffs would be noise
            examples.append((j["config"], q["question"], gold, ans, evid))

    mean = lambda xs: sum(xs) / max(1, len(xs))
    print(f"\nquestions={len(questions)}  reader={reader.llm.model}  top_k={args.top_k}")
    header = f"{'config':16s} {'EM':>6s} {'EMrel':>6s} {'F1':>6s} {'evid':>6s} {'joint':>6s}"
    print(header)
    print("-" * len(header))
    for name in configs:
        r = per.get(name)
        if not r:
            print(f"{name:16s}  (skipped)")
            continue
        print(f"{name:16s} {mean(r['em']):6.3f} {mean(r['em_rel']):6.3f} {mean(r['f1']):6.3f} "
              f"{mean(r['evid']):6.3f} {mean(r['joint']):6.3f}")
    print("EM = 严格口径（与论文可比）；EMrel = 允许一侧是另一侧的子串；joint = EM × 证据全中")
    if pipe.route_note():
        print(pipe.route_note())
    for t in sorted(route_by_type):
        parts = ", ".join(f"{k}={v}" for k, v in sorted(route_by_type[t].items(), key=lambda kv: -kv[1]))
        print(f"  {t:18s} {parts}")

    out = Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if cfg.data_dir == "data" else "_" + Path(cfg.data_dir).name.replace("data_", "")
    # an embed-model override measures a different index: it must not merge its
    # rows into the default-model table under the same config names
    if cfg.retrieval.embed_model != "BAAI/bge-small-en-v1.5":
        tag += "_" + _dense_name(cfg.retrieval.embed_model)[len("dense_"):-len(".npz")]
    if getattr(args, "reader_prompt", "v1") not in ("", "v1", None):
        tag += f"_{args.reader_prompt}"   # a prompt variant is a different reader
    if cfg.retrieval.ircot_prompt not in ("", "v1"):
        tag += f"_ir{cfg.retrieval.ircot_prompt}"   # different candidate lists
    if cfg.retrieval.ircot_snippet_chars != 240:
        tag += f"_snip{cfg.retrieval.ircot_snippet_chars}"
    if retry:
        tag += "_retry_v4_v1"
    if adaptive:
        tag += "_adaptive480"
    if vote:
        tag += "_vote_v4_v1"
    if cfg.retrieval.ircot_rounds != 3:
        # a round cap changes the candidate list, so it must not overwrite the
        # uncapped table (this exact file was clobbered once during P9)
        tag += f"_r{cfg.retrieval.ircot_rounds}"
    if "ircot_dual" in configs:
        tag += "_dual"      # a different candidate pool, not a different reader
    if cfg.retrieval.context_select:
        tag += "_sel"
    fmt = getattr(args, "context_format", "titled") or "titled"
    if fmt != "titled":
        tag += "_h" + fmt   # a different context string = a different reader input
    rmodel = getattr(args, "reader_model", "") or ""
    if rmodel and hasattr(reader.llm, "complete_many"):
        rmodel = reader.llm.model
    if rmodel:
        tag += "_rm" + rmodel.replace("-", "").replace(".", "").replace("/", "").replace(":", "")
    rmt = getattr(args, "reader_max_tokens", 0) or 0
    if rmt:
        tag += f"_mt{rmt}"   # a bigger budget changes what the reader can say
    if getattr(cfg, "planner_model", ""):
        # a planner swap changes every round's query, so its scores belong in a
        # different file, never merged into the default-planner baseline
        tag += "_pm" + cfg.planner_model.replace("-", "").replace(".", "").replace("/", "").replace(":", "")
    if predict_evidence:
        tag += "_evi"
    if getattr(cfg, "graph_file", ""):
        gname = Path(cfg.graph_file).stem.replace("graph.", "")
        tag += "_g" + (gname or "alt")
    answer_qids = [q.get("qid", q.get("id")) for q in questions]
    answer_manifest = "\n".join(answer_qids)
    tag += "_q" + hashlib.sha256(answer_manifest.encode()).hexdigest()[:10]
    path = out / f"e2_{len(questions)}q_k{args.top_k}{tag}.json"
    # Merge, don't overwrite: running `answer --configs ircot` after a four-arm
    # run used to replace the whole file, so the earlier arms' per-question
    # details vanished while the table still showed their headline numbers.
    merged: dict = {}
    if path.exists():
        try:
            merged = json.loads(path.read_text(encoding="utf-8")).get("configs", {})
        except json.JSONDecodeError:
            merged = {}
    merged_rows: dict[str, list[dict]] = {}
    merged_ans: dict[str, list[str]] = {}
    if path.exists():
        try:
            merged_rows = json.loads(path.read_text(encoding="utf-8")).get("per_question", {})
        except json.JSONDecodeError:
            merged_rows = {}
        try:
            merged_ans = json.loads(path.read_text(encoding="utf-8")).get("answers", {})
        except json.JSONDecodeError:
            merged_ans = {}
    for name in per:
        merged_rows[name] = [r for r in rows_out if r["config"] == name]
        merged_ans[name] = [a for j, a in zip(jobs, answers) if j["config"] == name]
    merged.update({name: {"em": mean(r["em"]), "em_relaxed": mean(r["em_rel"]),
                          "f1": mean(r["f1"]), "evid": mean(r["evid"]),
                          "joint": mean(r["joint"]),
                          "joint_by_type": {t: mean(v) for t, v in r["by_type"].items()}}
                   for name, r in per.items()})
    planner_runtime = {}
    for active_pipe in retrieval_pipes:
        for planner_style, engine in getattr(active_pipe, "_ircot_by_style", {}).items():
            slot = planner_runtime.setdefault(planner_style, {
                "model": engine.llm.model, "successful_uncached_calls": 0,
                "failed_calls": 0, "error_categories": {}, "input_tokens": 0,
                "output_tokens": 0, "batch_ids": [], "cost_usd": 0.0,
                "transport_failed_requests": 0,
                "provider_request_attempts": 0,
                "usage_missing_requests": 0,
            })
            slot["successful_uncached_calls"] += engine.calls
            slot["failed_calls"] += engine.failed
            slot["input_tokens"] += getattr(engine.llm, "in_tokens", 0) or 0
            slot["output_tokens"] += getattr(engine.llm, "out_tokens", 0) or 0
            slot["batch_ids"].extend(getattr(engine.llm, "batch_ids", []))
            slot["cost_usd"] += float(getattr(engine.llm, "cost", 0.0) or 0.0)
            slot["transport_failed_requests"] += getattr(engine.llm, "failed", 0) or 0
            slot["provider_request_attempts"] += getattr(
                engine.llm, "request_attempts", 0) or 0
            slot["usage_missing_requests"] += getattr(
                engine.llm, "usage_missing_requests", 0) or 0
            for error, count in engine.errors.items():
                slot["error_categories"][error] = slot["error_categories"].get(error, 0) + count
    planner_batch_ids = [
        batch_id
        for runtime in planner_runtime.values()
        for batch_id in runtime.get("batch_ids", [])
    ]
    planner_cost_usd = sum(
        float(runtime.get("cost_usd") or 0.0)
        for runtime in planner_runtime.values()
    )
    payload = {
        "n_questions": len(questions),
        "qid_manifest": answer_qids,
        "qid_manifest_sha256": hashlib.sha256(answer_manifest.encode()).hexdigest(),
        "reader": reader.llm.model,
        "top_k": args.top_k,
        "note": "EM/F1 on the answer; evid = all gold paragraphs in the assembled context; "
                "joint = EM * evid",
        # which knobs produced this table, so a later run can tell an ablation
        # apart from a regression without reading the filename
        "reader_prompt": style,
        "context_format": fmt,
        "reader_model": rmodel or "(default)",
        "reader_max_tokens": reader.max_tokens,
        "ircot_snippet_chars": cfg.retrieval.ircot_snippet_chars,
        "batch_ids": getattr(reader.llm, "batch_ids", []),
        "batch_cost_usd": getattr(reader.llm, "cost", None),
        "reader_elapsed_seconds": reader_elapsed,
        "reader_calls": reader.calls,
        "reader_failed": reader.failed,
        "reader_input_tokens": getattr(reader.llm, "in_tokens", None),
        "reader_output_tokens": getattr(reader.llm, "out_tokens", None),
        "reader_errors": reader.errors,
        "predict_evidence": predict_evidence,
        "evidence_elapsed_seconds": evidence_elapsed,
        "evidence_calls": evidence_calls,
        "evidence_cost_usd": evidence_cost_usd,
        "planner_runtime": planner_runtime,
        "planner_batch_ids": planner_batch_ids,
        "planner_cost_usd": planner_cost_usd,
        "configs": merged,
        "per_question": merged_rows,
        # raw answers are kept because every post-hoc analysis so far (routing,
        # fallback, "does v3 refuse where ts answers") needed them, and re-running
        # a cached arm to recover them wastes a whole session's worth of time
        "answers": merged_ans,
    }
    if pipe.route_counts:
        # which arm the row actually ran on — without it a route row is
        # indistinguishable from "it just used one arm everywhere"
        payload["route_counts"] = dict(pipe.route_counts)
        payload["route_by_type"] = route_by_type
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nsaved -> {path}  (arms in file: {', '.join(sorted(merged))})")
    progress({"event": "run_finished", "n_completed": len(questions),
              "jobs": len(jobs), "output": str(path),
              "reader_failed": reader.failed,
              "planner_runtime": planner_runtime,
              "planner_batch_ids": planner_batch_ids,
              "planner_cost_usd": planner_cost_usd,
              "score_elapsed_seconds": time.perf_counter() - score_started,
              "batch_ids": getattr(reader.llm, "batch_ids", []),
              "cost_usd": getattr(reader.llm, "cost", None)})

    if examples:
        print("\nEM misses (gold -> reader; evid=1 means retrieval did its job):")
        for cfg_name, qq, gold, ans, ev in examples:
            print(f"  [{cfg_name} evid={ev:.0f}] {qq}\n      gold={gold!r}  got={ans!r}")

    # stage-1 quotes on misses: a wrong answer with the right sentence quoted
    # means stage 2 is the problem; a wrong answer with the wrong quote means
    # the locating prompt is. Without this print the two look identical.
    if style == "ts" and args.show_quotes:
        print(f"\nstage-1 quotes on {args.show_quotes} EM misses:")
        shown = 0
        for j, ans in zip(jobs, answers):
            q = questions[j["qi"]]
            if shown >= args.show_quotes:
                break
            if metrics.exact_match(ans, q["answer"]) == 1.0:
                continue
            shown += 1
            print(f"\n  Q: {q['question']}\n  gold={q['answer']!r}  got={ans!r}")
            print("  quotes: " + (reader.quotes_for(q["question"], j["ctx"]) or "<none>")
                  .replace("\n", "\n          "))


def cmd_decomp(args: argparse.Namespace) -> None:
    """Fill the cache ahead of eval so a rerun never re-pays for the same question."""
    cfg = _defaults(args)
    p = _paths(cfg)
    questions = [json.loads(l) for l in p["questions"].open(encoding="utf-8")]
    if args.type:
        questions = [q for q in questions if q["type"] == args.type]
    if args.limit:
        questions = questions[: args.limit]
    dec = Decomposer(mode=args.mode, max_hops=cfg.retrieval.decomp_max_hops, rule_mode=args.rule_mode,
                     cache_path=Path(cfg.data_dir) / "cache" / "decompose.jsonl")

    t0 = time.time()
    new = dec.prefill([q["question"] for q in questions], workers=args.workers)
    print(f"mode={dec.mode} questions={len(questions)} new={new} cached={len(questions) - new} "
          f"in {time.time() - t0:.1f}s")

    subs = [dec.get(q["question"]) for q in questions]
    split = sum(1 for s in subs if len(s) > 1 and s != [None])
    hops = sum(len(s) for s in subs) / max(1, len(subs))
    print(f"split_rate={split / max(1, len(subs)):.2f}  avg_queries={hops:.2f}")

    by_type: dict[str, list[int]] = {}
    for q, s in zip(questions, subs):
        by_type.setdefault(q["type"], []).append(1 if len(s) > 1 else 0)
    for t, v in sorted(by_type.items()):
        print(f"  {t:20s} split={sum(v) / len(v):.2f}  (n={len(v)})")

    print()
    for q, s in list(zip(questions, subs))[: args.show]:
        print(f"Q: {q['question']}")
        for x in s:
            print(f"   - {x}")
    if dec.llm is not None:
        print("\n" + dec.llm.cost_note)


def cmd_extract(args: argparse.Namespace) -> None:
    """L2 trial/full extraction from chunks; cached and resumable."""
    from .graph.extract import Extractor

    cfg = _defaults(args)
    p = _paths(cfg)
    chunks = [json.loads(l) for l in p["chunks"].open(encoding="utf-8")]
    titles = {q["pid"]: q["title"] for q in map(json.loads, p["paragraphs"].open(encoding="utf-8"))}
    items = [{"title": titles.get(c["pid"], ""), "text": c["text"]} for c in chunks]
    # e1 keeps the historical filename so the existing cache is reused for free;
    # every other version gets its own file and can never mix with e1 rows.
    ver = args.extract_version
    cache = Path(cfg.data_dir) / "cache" / ("extract.jsonl" if ver == "e1" else f"extract.{ver}.jsonl")
    ex = Extractor(cache_path=cache, version=ver)
    stats = ex.run(items, workers=args.workers, limit=args.limit)
    print(json.dumps(stats, ensure_ascii=False))
    print("\nsample triples:")
    shown = 0
    for c in items:
        for t in ex.get(c):
            print(f"  ({t[0]}) -[{t[1]}]-> ({t[2]})")
            shown += 1
            if shown >= args.show:
                return


def cmd_graph(args: argparse.Namespace) -> None:
    """L2: build the phrase graph from cached triples (extraction must run first)."""
    from .graph import build as graph_build

    cfg = _defaults(args)
    p = _paths(cfg)
    ver = args.extract_version
    cache = Path(cfg.data_dir) / "cache" / ("extract.jsonl" if ver == "e1" else f"extract.{ver}.jsonl")
    # Never overwrite the live graph: e1 stays index/graph.json, others get a suffix.
    out = Path(args.graph_out) if args.graph_out else (
        p["graph"] if ver == "e1" else p["graph"].with_name(f"graph.{ver}.json"))
    stats = graph_build.build(p["chunks"], p["paragraphs"], cache,
                              out, cfg.retrieval.embed_model,
                              synonym_threshold=cfg.graph.synonym_threshold,
                              extract_version=ver)
    print("graph:", json.dumps(stats, ensure_ascii=False))


def cmd_search(args: argparse.Namespace) -> None:
    cfg = _defaults(args)
    p = _paths(cfg)
    chunks, ids, mat, chunk_text, chunk_to_pid = _load(cfg)
    titles = {q["pid"]: q["title"] for q in map(json.loads, p["paragraphs"].open(encoding="utf-8"))}
    q = args.query

    # must be the same arm the tables report, or `search` shows a system that
    # was never measured (this drifted once already: equal RRF weights vs 2:1)
    config = args.configs
    t0 = time.time()
    pipe = _make_pipeline(cfg, {config}, no_rerank=args.no_rerank,
                          chunks=chunks, ids=ids, mat=mat, chunk_text=chunk_text,
                          chunk_to_pid=chunk_to_pid)
    ranked = pipe.candidates(q, {config})[config]
    elapsed = (time.time() - t0) * 1000

    if args.as_context:
        ctx, passages = context_mod.build(ranked, chunk_text, chunk_to_pid, titles,
                                          {c["chunk_id"]: c.get("offset", 0) for c in chunks},
                                          top_k=args.top_k)
        print(ctx)
        print(f"\n--- {len(passages)} passages, {len(ctx)} chars, {elapsed:.0f} ms")
        return

    print(f"query: {q}\nconfig: {config}   latency: {elapsed:.0f} ms\n")
    for i, cid in enumerate(ranked[: args.top_k], 1):
        pid = chunk_to_pid[cid]
        print(f"[{i}] {titles.get(pid, pid)}  ({cid})")
        print(f"    {chunk_text[cid][:200]}...\n")


def cmd_web(args: argparse.Namespace) -> None:
    """Run the local two-console web application.

    The web process never starts paid LLM work by itself. Its interactive
    search endpoint is restricted to local retrieval arms.
    """
    import uvicorn

    uvicorn.run("kgrag.web:app", host=args.host, port=args.port,
                reload=args.reload, log_level="info")


def _defaults(args: argparse.Namespace) -> Config:
    # WARNING: returns the module-level DEFAULT *singleton*, not a copy. Every
    # caller shares one Config, and overrides leak across calls. Fine for the
    # CLI (one run = one config), but any script that wants two configs at once
    # (e.g. comparing two IRCoT prompt styles in one process) must deepcopy:
    # IRCoT is created lazily inside _ircot_candidates, so a style set later on
    # the shared object retroactively applies to the earlier "v1" pipeline too.
    # This bit the P12 dual-thought simulation on 2026-11-11: both arms ran v3.
    cfg = DEFAULT
    cfg.retrieval.ircot_snippet_chars = getattr(args, "ircot_snippet_chars", 240)
    if cfg.retrieval.ircot_snippet_chars < 1:
        raise SystemExit("--ircot-snippet-chars must be positive")
    if getattr(args, "n", None):
        cfg.n_questions = args.n
    if getattr(args, "data_dir", None):
        cfg.data_dir = args.data_dir
    if getattr(args, "embed_model", ""):
        cfg.retrieval.embed_model = args.embed_model
    if getattr(args, "ircot_prompt", ""):
        cfg.retrieval.ircot_prompt = args.ircot_prompt
    if getattr(args, "ircot_rounds", 0):
        cfg.retrieval.ircot_rounds = args.ircot_rounds
    if getattr(args, "context_select", False):
        cfg.retrieval.context_select = True
    if getattr(args, "graph_file", ""):
        cfg.graph_file = args.graph_file
    for attr in ("planner_model", "planner_base_url", "planner_api_key", "planner_max_tokens"):
        val = getattr(args, attr, "")
        if val:
            setattr(cfg, attr, val)
    cfg.planner_batch = bool(
        getattr(args, "planner_batch", False)
        or getattr(cfg, "planner_model", "").endswith(":batch")
    )
    cfg.planner_batch_poll_seconds = float(
        getattr(args, "planner_batch_poll_seconds", 10.0))
    cfg.planner_batch_timeout_seconds = float(
        getattr(args, "planner_batch_timeout_seconds", 86400.0))
    cfg.planner_batch_sync_fallback_workers = int(
        getattr(args, "planner_batch_sync_fallback_workers", 0))
    cfg.planner_batch_max_requests = int(
        getattr(args, "planner_batch_max_requests", 50))
    cfg.planner_batch_stall_timeout_seconds = float(
        getattr(args, "planner_batch_stall_timeout_seconds", 1800.0))
    cfg.planner_batch_allow_unresolved_fallbacks = bool(
        getattr(args, "planner_batch_allow_unresolved_fallbacks", False))
    cfg.planner_proxy_url = getattr(args, "openrouter_proxy", None)
    cfg.planner_cache_path = getattr(args, "planner_cache", "") or ""
    cfg.require_fresh_planner_cache = bool(getattr(args, "fresh_planner_cache", False))
    return cfg


def _record_unterminated_run(exc: BaseException) -> None:
    """Close the current process's durable run ledger on errors or Ctrl-C."""
    path = _ACTIVE_PROGRESS_PATH
    if path is None or not path.exists():
        return
    terminal = {"run_finished", "run_failed", "run_interrupted"}
    try:
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    except (OSError, json.JSONDecodeError):
        return
    if not events or events[0].get("event") != "run_started":
        return
    if any(event.get("event") in terminal for event in events):
        return
    started = events[0]
    scored = [e for e in events if e.get("event") == "question_complete"]
    retrieved = [e for e in events if e.get("event") == "retrieval_complete"]
    phase = events[-1].get("event")
    interrupted = isinstance(exc, KeyboardInterrupt)
    event = {
        "run_id": started.get("run_id", path.stem), "ts": time.time(),
        "event": "run_interrupted" if interrupted else "run_failed",
        "n_completed": len(scored), "n_retrieval_completed": len(retrieved),
        "last_progress_event": phase, "n_questions": started.get("n_questions"),
        "error_type": type(exc).__name__,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
    print(f"run ledger closed: {event['event']} ({len(scored)} scored, "
          f"{len(retrieved)} retrieved); log -> {path}",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(prog="kgrag")
    # per-dataset root: corpus/index/cache all live under it, so an alternate
    # dataset never touches the 2Wiki artefacts
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ircot-snippet-chars", type=int, default=240,
                        help="maximum body characters per passage shown to the next-query planner")
    common.add_argument("--data-dir", default="data", dest="data_dir",
                        help="dataset root (corpus/index/cache subdirs live here)")
    common.add_argument("--graph-file", default="", dest="graph_file",
                        help="alternate phrase graph, e.g. index/graph.e2.json "
                             "(default: <data-dir>/index/graph.json)")
    common.add_argument("--planner-model", default="", dest="planner_model",
                        help="override the IRCoT next-query planner's model "
                             "(default: KG_LLM_MODEL). Cached separately per model.")
    common.add_argument("--planner-base-url", default="", dest="planner_base_url",
                        help="planner API base URL, e.g. https://openrouter.ai/api/v1")
    common.add_argument("--planner-api-key", default="", dest="planner_api_key",
                        help="planner key (defaults to the planner endpoint's env var)")
    common.add_argument("--planner-max-tokens", type=int, default=0, dest="planner_max_tokens",
                        help="planner output budget per round (0 = 40). Reasoning planners "
                             "return an empty query at 40.")
    common.add_argument("--planner-cache", default="", dest="planner_cache",
                        help="isolated planner cache path for this run")
    common.add_argument("--reader-cache", default="", dest="reader_cache",
                        help="isolated reader cache path for this run")
    common.add_argument("--fresh-planner-cache", action="store_true",
                        dest="fresh_planner_cache",
                        help="fail if the selected planner cache already exists and is non-empty")
    common.add_argument("--embed-model", default="", dest="embed_model",
                        help="override the dense embedding model (gets its own index file)")
    common.add_argument("--ircot-prompt", default="", choices=["", "v1", "v2", "v3", "v4", "v5", "v6"],
                        dest="ircot_prompt",
                        help="IRCoT round prompt: v1 asks for a search query, "
                             "v2 asks for the missing article's title, v3 keeps the "
                             "query form but forbids re-asking a hop (default v1)")
    common.add_argument("--ircot-rounds", type=int, default=0, dest="ircot_rounds",
                        help="cap IRCoT rounds (0 = config default). Measured: 2-hop "
                             "questions peak at 2 rounds and lose evid beyond it, "
                             "3-4 hop ones keep gaining")
    common.add_argument("--context-select", action="store_true", dest="context_select",
                        help="one extra call per question: pick <=top_k of the pooled "
                             "candidates before the reader sees them (P13)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", parents=[common], help="build corpus + indexes")
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--raw", default="dev.parquet",
                   help="raw source under <data-dir>/raw/ (2Wiki parquet or HotpotQA parquet)")
    b.set_defaults(func=cmd_build)

    def add_eval_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--configs", default="")
        parser.add_argument("--limit", type=int, default=0)
        parser.add_argument("--sample", type=int, default=0,
                            help="stratified sample size by question type")
        parser.add_argument("--hop-sample", type=int, default=0, dest="hop_sample",
                            help="sample N questions each from MuSiQue 2-, 3-, and 4-hop")
        parser.add_argument("--qid-file", default="", dest="qid_file",
                            help="fixed QID manifest (JSON array or one QID per line)")
        parser.add_argument("--exclude-qid-file", default="", dest="exclude_qid_file",
                            help="exclude QIDs listed in a manifest/result JSON before sampling")
        parser.add_argument("--n", type=int, default=0)
        parser.add_argument("--no-rerank", action="store_true")
        parser.add_argument("--save-per-question", action="store_true",
                            help="save QID-level retrieval metrics for paired significance analysis")
        parser.add_argument("--no-rel", action="store_true", dest="no_rel",
                            help="ablation: ignore the asked relation when seeding")
        parser.add_argument("--decomp", default="off", choices=["off", "rule", "llm"],
                            help="query decomposition mode for the *+decompose configs")
        parser.add_argument("--rule-mode", default="entity", choices=["entity", "conj"],
                            dest="rule_mode")

    e = sub.add_parser("eval", parents=[common], help="run the retrieval table (E0/E1)")
    add_eval_args(e)
    e.add_argument("--save-candidate-trace", action="store_true",
                   help="persist ordered chunk/PID candidates per arm; current pipeline does not expose raw scores")
    e.set_defaults(configs="dense,bm25,hybrid,hybrid+rerank", func=cmd_eval)

    a = sub.add_parser("answer", parents=[common], help="E2: retrieval -> context -> reader -> EM/F1")
    add_eval_args(a)
    # measured: 5 -> 0.380 EM, 10 -> 0.473, 15 -> 0.471 with double the context.
    # 10 is the knee; past it the reader gets diluted, not helped.
    a.add_argument("--top-k", type=int, default=10, dest="top_k", help="passages handed to the reader")
    a.add_argument("--max-words", type=int, default=3200, dest="max_words")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--show", type=int, default=5, help="print N misses")
    a.add_argument("--reader-prompt", default="v1", choices=["v1", "v2", "v3", "ts", "tsfb"],
                   dest="reader_prompt",
                   help="reader prompt variant (v3 = compose + chain end; "
                        "ts = two-stage: locate quotes, then extract from quotes; "
                        "tsfb = ts, falling back to v3 only where ts refuses)")
    a.add_argument("--show-quotes", type=int, default=0, dest="show_quotes",
                   help="with --reader-prompt ts, print stage-1 quotes for N misses")
    a.add_argument("--context-format", default="titled",
                   choices=["titled", "number_only", "bare"], dest="context_format",
                   help="L4 assembly format: titled = '[n] Title' + text (shipped), "
                        "number_only = '[n]' + text, bare = text only")
    chains = a.add_mutually_exclusive_group()
    chains.add_argument("--adaptive-expansion", action="store_true",
                        help="try 480-character planner snippets only after all three 240 chains refuse")
    chains.add_argument("--retry-refusal", action="store_true",
                   help="after explicit v3 IRCoT reader refusal, try v4 then v1 with the same reader")
    chains.add_argument("--chain-vote", action="store_true",
                        help="vote across v3, v4 and v1; refusals abstain and primary wins ties")
    a.add_argument("--reader-model", default="", dest="reader_model",
                   help="override the reader's LLM model (default: KG_LLM_MODEL). "
                        "IRCoT rounds keep the default model, so this isolates "
                        "the reader")
    a.add_argument("--reader-base-url", default="", dest="reader_base_url",
                   help="override the reader's API base URL (e.g. https://openrouter.ai/api/v1)")
    a.add_argument("--openrouter-proxy", help="OpenRouter HTTP CONNECT proxy, e.g. http://127.0.0.1:7890")
    a.add_argument("--reader-api-key", default="", dest="reader_api_key",
                   help="override reader key; batch defaults to OPENROUTER_API_KEY")
    a.add_argument("--reader-batch", action="store_true", dest="reader_batch",
                   help="run reader calls through OpenRouter's asynchronous Batch API; "
                        "also enabled when --reader-model ends in :batch")
    a.add_argument("--planner-batch", action="store_true", dest="planner_batch",
                   help="run plain IRCoT v3 planner in round-synchronous, "
                        "cross-question OpenRouter Batch waves; also enabled "
                        "when --planner-model ends in :batch")
    a.add_argument("--planner-batch-poll-seconds", type=float, default=10.0,
                   dest="planner_batch_poll_seconds",
                   help="seconds between Planner Batch status checks")
    a.add_argument("--planner-batch-timeout-seconds", type=float, default=86400.0,
                   dest="planner_batch_timeout_seconds",
                   help="Planner Batch wait limit; rerun resumes paid waves")
    a.add_argument("--planner-batch-sync-fallback-workers", type=int, default=0,
                   dest="planner_batch_sync_fallback_workers",
                   help="retry a stalled planner shard via synchronous requests; "
                        "0 avoids additional paid calls")
    a.add_argument("--planner-batch-max-requests", type=int, default=50,
                   dest="planner_batch_max_requests",
                   help="requests per planner Batch shard (1-150)")
    a.add_argument("--planner-batch-stall-timeout-seconds", type=float, default=1800.0,
                   dest="planner_batch_stall_timeout_seconds",
                   help="declare a planner Batch stalled after no progress for this many seconds")
    a.add_argument("--planner-batch-allow-unresolved-fallbacks", action="store_true",
                   dest="planner_batch_allow_unresolved_fallbacks",
                   help="after retries, let the run continue with an explicit planner error trace for unresolved rows")
    a.add_argument("--batch-poll-seconds", type=float, default=10.0,
                   dest="batch_poll_seconds", help="seconds between Batch API status checks")
    a.add_argument("--batch-timeout-seconds", type=float, default=86400.0,
                   dest="batch_timeout_seconds", help="wait limit; rerun resumes the same batch")
    a.add_argument("--reader-batch-sync-fallback-workers", type=int, default=0,
                   dest="reader_batch_sync_fallback_workers",
                   help="fill only uncached Batch reader rows through synchronous "
                        "chat completions with this concurrency")
    a.add_argument("--reader-batch-stall-timeout-seconds", type=float, default=1800.0,
                   dest="reader_batch_stall_timeout_seconds",
                   help="declare a reader Batch shard stalled after no progress")
    a.add_argument("--reader-batch-stall-sync-fallback-workers", type=int, default=0,
                   dest="reader_batch_stall_sync_fallback_workers",
                   help="recover only stalled reader Batch shards synchronously")
    a.add_argument("--reader-batch-workers", type=int, default=4,
                   dest="reader_batch_workers",
                   help="number of independent reader Batch requests in flight")
    a.add_argument("--reader-max-tokens", type=int, default=0, dest="reader_max_tokens",
                   help="output budget per reader call (0 = 40). Reasoning models "
                        "burn the budget on hidden tokens and return '' at 40, "
                        "so a model swap needs this raised")
    a.add_argument("--predict-evidence", action="store_true", dest="predict_evidence",
                   help="2Wiki only: batch-generate official evidence triples from "
                        "ts/tsfb quotes and the predicted answer; never changes EM")
    a.set_defaults(configs="ppr_dual_fill", func=cmd_answer)

    d = sub.add_parser("decomp", parents=[common], help="prefill / inspect the decomposition cache")
    d.add_argument("--mode", default="rule", choices=["rule", "llm"])
    d.add_argument("--limit", type=int, default=20)
    d.add_argument("--show", type=int, default=5, help="print N examples")
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--rule-mode", default="entity", choices=["entity", "conj"], dest="rule_mode")
    d.add_argument("--type", default="", help="only questions of this type")
    d.set_defaults(func=cmd_decomp)

    x = sub.add_parser("extract", parents=[common], help="L2: extract triples from chunks (cached)")
    x.add_argument("--limit", type=int, default=0)
    x.add_argument("--show", type=int, default=15)
    x.add_argument("--workers", type=int, default=8)
    x.add_argument("--extract-version", default="e1", dest="extract_version",
                   help="prompt version; e1=precision (capped 10), e2=recall (all entities). "
                        "Each version gets its own cache file.")
    x.set_defaults(func=cmd_extract)

    g = sub.add_parser("graph", parents=[common], help="L2: build phrase graph from extracted triples")
    g.add_argument("--extract-version", default="e1", dest="extract_version")
    g.add_argument("--graph-out", default="", dest="graph_out",
                   help="output path; defaults to index/graph.json for e1 and "
                        "index/graph.<version>.json otherwise")
    g.set_defaults(func=cmd_graph)

    s = sub.add_parser("search", parents=[common], help="inspect a single query")
    s.add_argument("query")
    s.add_argument("--configs", default="ppr_dual_fill")
    s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--top-k", type=int, default=5, dest="top_k")
    s.add_argument("--as-context", action="store_true", dest="as_context",
                   help="print the L4 context handed to the reader")
    s.set_defaults(func=cmd_search)

    w = sub.add_parser("web", help="run the KG builder and heterogeneous RAG consoles")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--reload", action="store_true")
    w.set_defaults(func=cmd_web)

    args = ap.parse_args()
    try:
        args.func(args)
    except BaseException as exc:
        _record_unterminated_run(exc)
        raise


if __name__ == "__main__":
    main()
