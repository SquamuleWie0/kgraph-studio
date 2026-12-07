"""Build the retrieval corpus and the question set from 2WikiMultiHopQA.

Corpus unit = paragraph (title + its sentences joined), matching L0 in COMBO.md.
Corpus scope = every context paragraph appearing in the sampled questions, which
is the same convention HippoRAG uses (all candidates, not the gold passages).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .chunk import paragraph_text


def _chunk_count(word_count: int, max_words: int = 400, overlap: int = 64) -> int:
    if word_count <= max_words:
        return 1
    step = max_words - overlap
    return 1 + (word_count - max_words + step - 1) // step


def norm_title(title: str) -> str:
    """2Wiki's supporting_facts differ from context titles by case only
    (e.g. "Polish-Russian War (film)" vs "... (Film)"), so ids are built on a
    normalised key or every gold lookup silently misses."""
    return " ".join(str(title).lower().split())


def pid_of(title: str) -> str:
    return "p_" + hashlib.sha1(norm_title(title).encode("utf-8")).hexdigest()[:12]


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return value


def _norm_context(ctx: Any) -> list[tuple[str, list[str]]]:
    """2Wiki stores context as [{title, sentences}] or [[title, [sentences]]],
    serialised as a JSON string in the parquet."""
    ctx = _maybe_json(ctx)
    out: list[tuple[str, list[str]]] = []
    if ctx is None:
        return out
    for item in ctx:
        if isinstance(item, dict):
            title = item.get("title", "")
            sents = item.get("sentences") or item.get("text") or []
        else:
            title, sents = item[0], item[1]
        if isinstance(sents, str):
            sents = [sents]
        out.append((str(title), [str(s) for s in sents]))
    return out


def _norm_support(facts: Any) -> list[tuple[str, int]]:
    facts = _maybe_json(facts)
    if isinstance(facts, dict):
        # HF hotpot_qa layout: {"title": [...], "sent_id": [...]}
        facts = list(zip(facts.get("title", []), facts.get("sent_id", [])))
    out: list[tuple[str, int]] = []
    if facts is None:
        return out
    for f in facts:
        if isinstance(f, dict):
            out.append((str(f.get("title", "")), int(f.get("sent_id", 0))))
        else:
            out.append((str(f[0]), int(f[1])))
    return out


def _norm_context_full(ctx: Any) -> list[tuple[str, list[str]]]:
    """Also accept the HF hotpot_qa layout: {"title": [...], "sentences": [[...]]}."""
    ctx = _maybe_json(ctx)
    if isinstance(ctx, dict):
        return [
            (str(t), [str(s) for s in sents])
            for t, sents in zip(ctx.get("title", []), ctx.get("sentences", []))
        ]
    return _norm_context(ctx)


def build(parquet_path: str | Path, out_dir: str | Path, n: int, seed: int = 42) -> dict:
    table = pq.read_table(str(parquet_path))
    rows = table.to_pylist()

    rng = random.Random(seed)
    if n and n < len(rows):
        # stratified by question type so the sample keeps 4-way balance
        by_type: dict[str, list[dict]] = {}
        for r in rows:
            by_type.setdefault(str(r.get("type", "unknown")), []).append(r)
        per = max(1, n // max(1, len(by_type)))
        picked: list[dict] = []
        for t, group in by_type.items():
            picked.extend(rng.sample(group, min(per, len(group))))
        if len(picked) < n:
            pool = [r for r in rows if r not in picked]
            picked.extend(rng.sample(pool, min(n - len(picked), len(pool))))
        rows = picked

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paragraphs: dict[str, dict] = {}
    questions: list[dict] = []
    for r in rows:
        ctx = _norm_context_full(r.get("context"))
        for title, sents in ctx:
            pid = pid_of(title)
            if pid in paragraphs:
                # later duplicates extend the sentence list if longer
                if len(sents) > len(paragraphs[pid]["sentences"]):
                    paragraphs[pid]["sentences"] = sents
                continue
            paragraphs[pid] = {"pid": pid, "title": title, "sentences": sents}

        support = _norm_support(r.get("supporting_facts"))
        gold_titles = sorted({t for t, _ in support})
        questions.append(
            {
                "qid": str(r.get("_id") or r.get("id") or len(questions)),
                "question": str(r.get("question", "")),
                "answer": str(r.get("answer", "")),
                "type": str(r.get("type", "unknown")),
                "gold_titles": gold_titles,
                "gold_pids": [pid_of(t) for t in gold_titles],
                "supporting_facts": [[t, i] for t, i in support],
            }
        )

    with (out_dir / "paragraphs.jsonl").open("w", encoding="utf-8") as f:
        for p in paragraphs.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (out_dir / "questions.jsonl").open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    stats = {
        "questions": len(questions),
        "paragraphs": len(paragraphs),
        "avg_paragraphs_per_question": round(
            len(paragraphs) / max(1, len(questions)), 2
        ),
        "gold_paragraphs_per_question": round(
            sum(len(q["gold_pids"]) for q in questions) / max(1, len(questions)), 2
        ),
        "gold_unmatched": sum(
            1 for q in questions for pid in q["gold_pids"] if pid not in paragraphs
        ),
        "chunks": sum(
            _chunk_count(len(paragraph_text(p["title"], p["sentences"]).split()))
            for p in paragraphs.values()
        ),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def build_musique(jsonl_path: str | Path, out_dir: str | Path, n: int, seed: int = 42) -> dict:
    """MuSiQue-AnS (distractor built in): every question ships its 20 candidate
    paragraphs with an is_supporting flag, i.e. the HippoRAG protocol without
    any extra sampling. Corpus unit stays the paragraph; pids hash title+text
    because MuSiQue reuses short titles ("Green") for unrelated paragraphs.
    """
    rows = [json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()]

    def hop_of(r: dict) -> str:
        return r["id"].split("__", 1)[0][:4]  # 2hop / 3hop / 4hop

    rng = random.Random(seed)
    if n and n < len(rows):
        by_hop: dict[str, list[dict]] = {}
        for r in rows:
            by_hop.setdefault(hop_of(r), []).append(r)
        per = max(1, n // max(1, len(by_hop)))
        picked: list[dict] = []
        for _, group in by_hop.items():
            picked.extend(rng.sample(group, min(per, len(group))))
        if len(picked) < n:
            pool = [r for r in rows if r not in picked]
            picked.extend(rng.sample(pool, min(n - len(picked), len(pool))))
        rows = picked

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paragraphs: dict[str, dict] = {}
    questions: list[dict] = []
    for r in rows:
        gold_pids: list[str] = []
        for p in r["paragraphs"]:
            key = norm_title(p["title"]) + "\x00" + " ".join(str(p["paragraph_text"]).split())
            pid = "p_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
            if pid not in paragraphs:
                paragraphs[pid] = {
                    "pid": pid,
                    "title": str(p["title"]),
                    "sentences": [str(p["paragraph_text"])],
                }
            if p.get("is_supporting"):
                gold_pids.append(pid)
        questions.append(
            {
                "qid": str(r["id"]),
                "question": str(r.get("question", "")),
                "answer": str(r.get("answer", "")),
                "answer_aliases": r.get("answer_aliases") or [],
                "type": hop_of(r),
                "gold_titles": sorted({paras_idx for paras_idx in
                                       [paragraphs[g]["title"] for g in gold_pids]}),
                "gold_pids": sorted(set(gold_pids)),
                "supporting_facts": [],
            }
        )

    with (out_dir / "paragraphs.jsonl").open("w", encoding="utf-8") as f:
        for p in paragraphs.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (out_dir / "questions.jsonl").open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    stats = {
        "questions": len(questions),
        "paragraphs": len(paragraphs),
        "avg_paragraphs_per_question": round(len(paragraphs) / max(1, len(questions)), 2),
        "gold_paragraphs_per_question": round(
            sum(len(q["gold_pids"]) for q in questions) / max(1, len(questions)), 2
        ),
        "gold_unmatched": sum(
            1 for q in questions for pid in q["gold_pids"] if pid not in paragraphs
        ),
        "chunks": sum(
            _chunk_count(len(paragraph_text(p["title"], p["sentences"]).split()))
            for p in paragraphs.values()
        ),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
