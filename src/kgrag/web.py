"""Local API for knowledge-graph construction and heterogeneous KG-RAG."""

from __future__ import annotations

import copy
import base64
import hashlib
import hmac
import json
import os
import pickle
import re
import shutil
import time
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import DEFAULT
from .web_ingest import MAX_ARCHIVE, MAX_FILE, fetch_webpage, parse_upload
from .web_jobs import (answer_estimate, diff_versions, graph_estimate, list_versions,
                       make_answer_runner, make_graph_runner, rollback_version, workspace_lock)
from .web_tasks import TaskStore


ROOT = Path(__file__).resolve().parents[2]
WEB_DIST = ROOT / "web" / "dist"
USER_DATA_ROOT = Path(os.getenv("KG_USER_DATA_ROOT", str(ROOT / "data_user_kg"))).resolve()
LOCAL_RETRIEVAL = {"dense", "bm25", "hybrid", "ppr", "ppr_dual", "ppr_dual_fill",
                   "hybrid+ppr", "hybrid+ppr_dual"}
MAX_UPLOAD_FILES = 20
MAX_UPLOAD_BYTES = MAX_ARCHIVE

app = FastAPI(title="KGraph Studio", version="0.1.0")
task_store = TaskStore(ROOT / ".cache" / "web_tasks")
_pipeline_cache: dict[tuple[str, str], tuple[Any, dict, dict, list]] = {}
_pipeline_lock = Lock()
_request_user: ContextVar[str] = ContextVar("kgraph_request_user", default="local")


def _auth_configured() -> bool:
    return bool(os.getenv("KG_AUTH_USER") and os.getenv("KG_AUTH_PASSWORD"))


def _session_token(user: str) -> str:
    expiry = str(int(time.time()) + 12 * 60 * 60)
    payload = f"{user}:{expiry}".encode()
    secret = os.getenv("KG_AUTH_SECRET") or os.getenv("KG_AUTH_PASSWORD", "")
    signature = hmac.new(secret.encode(), payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(payload + b":" + signature).decode().rstrip("=")


def _session_user(token: str | None) -> str | None:
    if not token or not _auth_configured():
        return None
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        user, expiry, encoded_signature = raw.split(b":", 2)
        if int(expiry) < int(time.time()):
            return None
        payload = b":".join((user, expiry))
        secret = os.getenv("KG_AUTH_SECRET") or os.getenv("KG_AUTH_PASSWORD", "")
        expected = hmac.new(secret.encode(), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(encoded_signature, expected):
            return None
        return user.decode()
    except (ValueError, TypeError, UnicodeDecodeError):
        return None


@app.middleware("http")
async def require_session(request: Request, call_next):
    path = request.url.path
    public = path in {"/api/health", "/api/auth/login", "/api/auth/me"} or not path.startswith("/api/")
    if _auth_configured() and not public and _session_user(request.cookies.get("kg_session")) is None:
        return JSONResponse({"detail": "login required"}, status_code=401)
    user = _session_user(request.cookies.get("kg_session")) if _auth_configured() else "local"
    token = _request_user.set(user or "")
    try:
        return await call_next(request)
    finally:
        _request_user.reset(token)


def _jsonl_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _workspace_dirs() -> list[Path]:
    candidates = []
    for path in ROOT.glob("data*"):
        if path.is_dir() and ((path / "corpus").exists() or (path / "index").exists()):
            candidates.append(path.resolve())
    if USER_DATA_ROOT.exists():
        for path in USER_DATA_ROOT.iterdir():
            if path.is_dir() and ((path / "corpus").exists() or (path / "index").exists()):
                resolved = path.resolve()
                if resolved not in candidates:
                    candidates.append(resolved)
    return sorted(candidates, key=lambda path: path.name)


def _workspace(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "invalid workspace")
    allowed = {path.name: path for path in _workspace_dirs()}
    if name not in allowed:
        raise HTTPException(404, "workspace not found")
    root = allowed[name]
    metadata_path = root / "workspace.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metadata = {}
    if metadata.get("source") == "user":
        owner = metadata.get("owner")
        current = _request_user.get()
        if owner and owner != current:
            raise HTTPException(404, "workspace not found")
    return root


def _read_stats(root: Path) -> dict[str, Any]:
    stats_path = root / "corpus" / "stats.json"
    if stats_path.exists():
        try:
            return json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "questions": _jsonl_count(root / "corpus" / "questions.jsonl"),
        "paragraphs": _jsonl_count(root / "corpus" / "paragraphs.jsonl"),
        "chunks": _jsonl_count(root / "index" / "chunks.jsonl"),
    }


def _file_stamp(paths: list[Path]) -> float | None:
    stamps = [path.stat().st_mtime for path in paths if path.exists()]
    return max(stamps) if stamps else None


def workspace_summary(root: Path) -> dict[str, Any]:
    stats = _read_stats(root)
    metadata_path = root / "workspace.json"
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    graph = root / "index" / "graph.json"
    extract_v4 = root / "cache" / "extract.e4.jsonl"
    extract_v3 = root / "cache" / "extract.e3.jsonl"
    extract_v2 = root / "cache" / "extract.e2.jsonl"
    extract = (extract_v4 if extract_v4.exists() else
               extract_v3 if extract_v3.exists() else extract_v2)
    return {
        "id": root.name,
        "label": metadata.get("label") or root.name.replace("data_", "").replace("_", " ").title(),
        "source": metadata.get("source", "user" if root.name.startswith("data_user_") else "benchmark"),
        "archived": bool(metadata.get("archived", False)),
        "questions": int(stats.get("questions", 0) or 0),
        "paragraphs": int(stats.get("paragraphs", 0) or 0),
        "chunks": int(stats.get("chunks", 0) or 0),
        "hasDense": (root / "index" / "dense.npz").exists(),
        "hasBm25": (root / "index" / "bm25.pkl").exists(),
        "hasGraph": graph.exists() and not metadata.get("graphStale", False),
        "graphStale": bool(graph.exists() and metadata.get("graphStale", False)),
        "graphSizeMb": round(graph.stat().st_size / 1_048_576, 1) if graph.exists() else 0,
        "extractedChunks": _jsonl_count(extract),
        "updatedAt": _file_stamp([graph, extract, root / "index" / "dense.npz"]),
    }


@lru_cache(maxsize=12)
def _paragraph_index(path: str, stamp: float) -> tuple[dict[str, str], list[dict[str, Any]]]:
    del stamp
    titles: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    source = Path(path)
    if not source.exists():
        return titles, rows
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            titles[str(row.get("pid", ""))] = str(row.get("title", "Untitled"))
            rows.append(row)
    return titles, rows


def _paragraphs(root: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    path = root / "corpus" / "paragraphs.jsonl"
    return _paragraph_index(str(path), path.stat().st_mtime if path.exists() else 0)


@lru_cache(maxsize=6)
def _graph_data(path: str, stamp: float) -> dict[str, Any]:
    del stamp
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_graph(root: Path) -> dict[str, Any]:
    path = root / "index" / "graph.json"
    if not path.exists():
        raise HTTPException(404, "this workspace has no graph index")
    metadata_path = root / "workspace.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(409, "workspace metadata is unreadable; graph use is disabled") from exc
        if metadata.get("graphStale", False):
            raise HTTPException(409, "the graph index is stale; rebuild it before use")
    return _graph_data(str(path), path.stat().st_mtime)


def _display_label(node: str, display: dict[str, str], titles: dict[str, str]) -> str:
    if node.startswith("p:"):
        return titles.get(node[2:], node[2:])
    if node.startswith("q:"):
        key = node[2:]
        return display.get(key, key)
    return node


_GRAPH_METADATA_LABELS = {
    "维基百科文字", "cc by sa 4 0", "gfdl", "许可", "本导入", "文章标题",
    "原文链接", "改编内容", "抓取时间", "来源", "来源链接", "wikipedia",
}


def _graph_label_is_metadata(label: str) -> bool:
    normalized = " ".join(re.sub(r"[^\w]+", " ", label.casefold()).split())
    return (normalized in _GRAPH_METADATA_LABELS or normalized.startswith("wikipedia-")
            or normalized.startswith("wikipedia "))


def graph_snapshot(root: Path, query: str = "", limit: int = 36,
                   offset: int = 0) -> dict[str, Any]:
    graph = _load_graph(root)
    adjacency: dict[str, dict[str, float]] = graph.get("adjacency", {})
    display: dict[str, str] = graph.get("display", {})
    titles, _ = _paragraphs(root)
    needle = query.casefold().strip()

    # This is an entity relationship view. Paragraphs remain available through
    # triple provenance; rendering each source paragraph made duplicate titles
    # look like duplicate facts and obscured the actual relationships.
    triples = graph.get("tripleEvidence", [])
    relation_edges: list[dict[str, Any]] = []
    if triples:
        for row in triples:
            subject = str(row.get("subject", "")).strip()
            obj = str(row.get("object", "")).strip()
            relation = str(row.get("relation", "")).strip()
            source, target = f"q:{subject}", f"q:{obj}"
            if (not subject or not obj or source == target or not relation
                    or _graph_label_is_metadata(display.get(subject, subject))
                    or _graph_label_is_metadata(display.get(obj, obj))):
                continue
            relation_edges.append({
                "source": source, "target": target, "relation": relation,
                "weight": max(1, int(row.get("supportCount", 1) or 1)),
            })
    else:
        # Older graphs may not have provenance rows. Keep entity-to-entity
        # adjacency as a fallback, but never add paragraph nodes here.
        for source, neighbours in adjacency.items():
            if not source.startswith("q:"):
                continue
            for target, weight in neighbours.items():
                if target.startswith("q:") and source < target:
                    relation_edges.append({"source": source, "target": target,
                                           "relation": "", "weight": float(weight)})

    labels = {node: _display_label(node, display, titles)
              for edge in relation_edges for node in (edge["source"], edge["target"])}
    degree: dict[str, int] = {node: 0 for node in labels}
    neighbours: dict[str, dict[str, int]] = {node: {} for node in labels}
    for edge in relation_edges:
        source, target = edge["source"], edge["target"]
        degree[source] += 1
        degree[target] += 1
        neighbours[source][target] = max(neighbours[source].get(target, 0), edge["weight"])
        neighbours[target][source] = max(neighbours[target].get(source, 0), edge["weight"])

    exact_matches = [node for node, label in labels.items() if needle and label.casefold() == needle]
    prefix_matches = [node for node, label in labels.items()
                      if needle and label.casefold().startswith(needle)]
    partial_matches = [node for node, label in labels.items()
                       if needle and needle in label.casefold()]
    candidates = exact_matches or prefix_matches or partial_matches
    candidates = sorted(candidates, key=lambda node: (degree[node], labels[node]), reverse=True)
    popular = sorted(labels, key=lambda node: (degree[node], labels[node]), reverse=True)
    total_matches = len(candidates) if needle else len(popular)
    suggestions = (candidates if needle else popular)[offset:offset + limit]

    # Empty query shows several hubs and their strongest neighbours, giving a
    # readable broad overview; the complete entity directory remains pageable.
    selected: list[str] = []
    focus_node: str | None = None
    overview_centers: set[str] = set()
    if exact_matches:
        focus_node = exact_matches[0]
        direct = sorted(neighbours[focus_node].items(),
                        key=lambda item: (item[1], degree[item[0]]), reverse=True)
        selected = [focus_node, *(node for node, _ in direct[:min(16, limit - 1)])]
    elif not needle and suggestions:
        overview_roots = suggestions[:min(4, limit)]
        overview_centers = set(overview_roots)
        selected = list(overview_roots)
        for root_node in overview_roots:
            if len(selected) >= 24:
                break
            direct = sorted(neighbours[root_node].items(),
                            key=lambda item: (item[1], degree[item[0]]), reverse=True)
            for node, _ in direct[:3]:
                if node not in selected:
                    selected.append(node)
                if len(selected) >= 16:
                    break

    chosen = set(selected)
    nodes = [{
        "id": node, "label": labels[node], "type": "entity", "degree": degree[node],
        "focus": node == focus_node,
        "overviewCenter": node in overview_centers,
        "sourcePids": [target[2:] for target in adjacency.get(node, {})
                       if target.startswith("p:")][:20],
    } for node in selected]
    edges = [edge for edge in relation_edges
             if edge["source"] in chosen and edge["target"] in chosen
             and (focus_node is None or edge["source"] == focus_node
                  or edge["target"] == focus_node)]
    return {
        "nodes": nodes,
        "edges": edges,
        "query": query,
        "matched": len(candidates),
        "overviewOffset": offset,
        "overviewLimit": limit,
        "overviewTotal": total_matches,
        "view": "overview" if not needle else "ego" if exact_matches else "suggestions",
        "edgeSource": "triples" if triples else "entity_adjacency",
        "matches": [{"id": node, "label": labels[node], "degree": degree[node]}
                    for node in suggestions],
        "totalNodes": len(labels),
        "totalEdges": len(relation_edges),
    }


def graph_review(root: Path, query: str = "", limit: int = 100) -> dict[str, Any]:
    """Return auditable triples and likely contradictory assertions."""
    graph = _load_graph(root)
    rows = list(graph.get("tripleEvidence", []))
    needle = query.casefold().strip()
    if needle:
        rows = [row for row in rows if needle in " ".join(
            str(row.get(key, "")) for key in ("subject", "relation", "object")).casefold()]
    rows = rows[:limit]
    by_key: dict[tuple[str, str], set[str]] = {}
    for row in graph.get("tripleEvidence", []):
        by_key.setdefault((str(row.get("subject")), str(row.get("relation"))), set()).add(str(row.get("object")))
    conflicts = []
    for (subject, relation), objects in sorted(by_key.items()):
        if len(objects) > 1:
            conflicts.append({"subject": subject, "relation": relation,
                              "objects": sorted(objects), "severity": "review"})
    return {"items": rows, "conflicts": conflicts, "count": len(rows), "query": query}


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def summarize_run(path: Path) -> dict[str, Any] | None:
    try:
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    except (OSError, json.JSONDecodeError):
        return None
    if not events:
        return None
    start = next((event for event in events if event.get("event") == "run_started"), events[0])
    retrieval = [event for event in events if event.get("event") == "retrieval_complete"]
    scored = [event for event in events if event.get("event") == "question_complete"]
    terminal = next((event for event in reversed(events)
                     if event.get("event") in {"run_finished", "run_failed", "run_interrupted"}), None)
    if terminal:
        state = terminal["event"].removeprefix("run_")
    else:
        state = "running" if _pid_alive(start.get("pid")) else "stale"
    completed = max(len(scored), len(retrieval))
    total = int(start.get("n_questions") or 0)
    try:
        log_name = str(path.relative_to(ROOT))
    except ValueError:
        log_name = str(path)
    return {
        "id": start.get("run_id", path.stem),
        "workspace": start.get("data_dir", ""),
        "config": ", ".join(start.get("configs") or []),
        "planner": start.get("planner_model", "local"),
        "reader": start.get("reader_model", "local"),
        "state": state,
        "completed": completed,
        "retrieved": len(retrieval),
        "scored": len(scored),
        "total": total,
        "progress": round(completed / total * 100, 1) if total else 0,
        "startedAt": start.get("ts"),
        "updatedAt": events[-1].get("ts"),
        "lastEvent": events[-1].get("event"),
        "log": log_name,
    }


class SearchRequest(BaseModel):
    workspace: str
    query: str = Field(min_length=2, max_length=1000)
    strategy: str = "hybrid"
    topK: int = Field(default=8, ge=1, le=30)


class UploadDocument(BaseModel):
    name: str = Field(min_length=1, max_length=180)
    text: str = Field(min_length=1, max_length=2_000_000)


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    documents: list[UploadDocument] = Field(default_factory=list, max_length=30)


class UrlImportRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


class GraphTaskRequest(BaseModel):
    workspace: str


class AnswerTaskRequest(BaseModel):
    workspace: str
    question: str = Field(min_length=2, max_length=4000)
    retrievalStrategy: str = Field(default="auto", pattern="^(auto|ircot|ircot_graph)$")


class ConfirmRequest(BaseModel):
    token: str = Field(min_length=1, max_length=40)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=500)


def _workspace_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    if not slug:
        slug = f"library-{int(time.time())}"
    return slug[:48]


def _documents_to_rows(documents: list[UploadDocument]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Turn uploaded plain text into traceable paragraphs and retrieval chunks."""
    from . import chunk as chunk_mod

    paragraphs: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    for document_index, document in enumerate(documents, start=1):
        fallback_title = Path(document.name).stem or f"文档 {document_index}"
        blocks = [block.strip() for block in re.split(r"\n\s*\n", document.text) if block.strip()]
        for paragraph_index, block in enumerate(blocks, start=1):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines:
                continue
            heading = lines[0].lstrip("# ").strip()
            title = heading[:120] if lines[0].lstrip().startswith("#") else fallback_title
            text = " ".join(lines[1:] if lines[0].lstrip().startswith("#") and len(lines) > 1 else lines)
            if not text:
                text = heading
            pid = f"u{document_index:03d}-p{paragraph_index:04d}"
            paragraphs.append({"pid": pid, "title": title, "sentences": [text], "source": document.name})
            chunks.extend(chunk_mod.split(pid, chunk_mod.paragraph_text(title, [text]),
                                          max_words=400, overlap=64))
    return paragraphs, chunks


def create_user_workspace(request: WorkspaceCreateRequest) -> dict[str, Any]:
    """Create a local-only searchable library from plain-text documents."""
    total_chars = sum(len(document.text) for document in request.documents)
    if total_chars > 5_000_000:
        raise HTTPException(413, "uploaded text exceeds the 5 MB limit")

    slug = _workspace_slug(request.name)
    USER_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    root = USER_DATA_ROOT / slug
    if root.exists():
        raise HTTPException(409, "a library with this name already exists")
    corpus = root / "corpus"
    index = root / "index"
    corpus.mkdir(parents=True)
    index.mkdir(parents=True)

    paragraphs, chunks = _documents_to_rows(request.documents)

    with (corpus / "paragraphs.jsonl").open("w", encoding="utf-8") as handle:
        for paragraph in paragraphs:
            handle.write(json.dumps(paragraph, ensure_ascii=False) + "\n")
    (corpus / "questions.jsonl").write_text("", encoding="utf-8")
    with (index / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    if chunks:
        _rebuild_local_indexes(root)

    stats = {"questions": 0, "paragraphs": len(paragraphs), "chunks": len(chunks)}
    (corpus / "stats.json").write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    (root / "workspace.json").write_text(json.dumps({
        "label": request.name, "source": "user", "documents": len(request.documents), "archived": False,
        "createdAt": time.time(), "owner": _request_user.get(),
    }, ensure_ascii=False), encoding="utf-8")
    return workspace_summary(root)


def _require_user_workspace(name: str) -> Path:
    root = _workspace(name)
    if workspace_summary(root)["source"] != "user":
        raise HTTPException(403, "benchmark workspaces are read-only")
    return root


def _clear_workspace_caches() -> None:
    with _pipeline_lock:
        _pipeline_cache.clear()
    _paragraph_index.cache_clear()
    _graph_data.cache_clear()


task_store.register("build_graph", make_graph_runner(ROOT, on_activate=_clear_workspace_caches))
task_store.register("answer", make_answer_runner(ROOT))
task_store.recover()


def _rebuild_local_indexes(root: Path) -> None:
    from .bm25 import BM25

    chunks = [json.loads(line) for line in (root / "index" / "chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        (root / "index" / "dense.npz").unlink(missing_ok=True)
        (root / "index" / "bm25.pkl").unlink(missing_ok=True)
        return
    texts = [row["text"] for row in chunks]
    if os.getenv("KG_WEB_DISABLE_DENSE", "").casefold() not in {"1", "true", "yes"}:
        from .dense import DenseIndex

        dense = DenseIndex(DEFAULT.retrieval.embed_model)
        matrix = dense.encode_docs(texts)
        DenseIndex.save(root / "index" / "dense.npz", [row["chunk_id"] for row in chunks], matrix)
    bm25 = BM25(texts, k1=DEFAULT.retrieval.bm25_k1, b=DEFAULT.retrieval.bm25_b)
    with (root / "index" / "bm25.pkl").open("wb") as handle:
        pickle.dump({"docs_tokens": bm25.docs_tokens, "k1": bm25.k1, "b": bm25.b}, handle)


def append_documents(root: Path, documents: list[UploadDocument]) -> dict[str, Any]:
    with workspace_lock(root):
        return _append_documents(root, documents)


def _append_documents(root: Path, documents: list[UploadDocument]) -> dict[str, Any]:
    if not documents:
        raise HTTPException(400, "no readable documents were supplied")
    paragraphs_path = root / "corpus" / "paragraphs.jsonl"
    chunks_path = root / "index" / "chunks.jsonl"
    old_paragraphs = [json.loads(line) for line in paragraphs_path.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    metadata_path = root / "workspace.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    document_offset = int(metadata.get("documents", 0))
    rows, chunks = _documents_to_rows(documents)
    pid_map: dict[str, str] = {}
    for row in rows:
        prefix, paragraph = row["pid"].split("-p", 1)
        number = int(prefix[1:]) + document_offset
        new_pid = f"u{number:03d}-p{paragraph}"
        pid_map[row["pid"]] = new_pid
        row["pid"] = new_pid
    for chunk in chunks:
        old_pid = chunk["pid"]
        new_pid = pid_map[old_pid]
        chunk["pid"] = new_pid
        chunk["chunk_id"] = chunk["chunk_id"].replace(old_pid, new_pid, 1)
    with paragraphs_path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with chunks_path.open("a", encoding="utf-8") as handle:
        for row in chunks:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    _rebuild_local_indexes(root)
    metadata["documents"] = document_offset + len(documents)
    metadata["updatedAt"] = time.time()
    if (root / "index" / "graph.json").exists():
        metadata["graphStale"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    stats = {"questions": 0, "paragraphs": len(old_paragraphs) + len(rows),
             "chunks": _jsonl_count(chunks_path)}
    (root / "corpus" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    _clear_workspace_caches()
    return workspace_summary(root)


def _get_pipeline(workspace: str, strategy: str):
    key = (workspace, strategy)
    with _pipeline_lock:
        if key in _pipeline_cache:
            return _pipeline_cache[key]
        from .cli import _load, _make_pipeline, _paths

        cfg = copy.deepcopy(DEFAULT)
        cfg.data_dir = str(_workspace(workspace))
        cfg.retrieval.top_k = 30
        chunks, ids, mat, chunk_text, chunk_to_pid = _load(cfg)
        titles = {row["pid"]: row["title"]
                  for row in map(json.loads, _paths(cfg)["paragraphs"].open(encoding="utf-8"))}
        pipe = _make_pipeline(cfg, {strategy}, no_rerank=True, chunks=chunks, ids=ids,
                              mat=mat, chunk_text=chunk_text, chunk_to_pid=chunk_to_pid,
                              titles=titles)
        _pipeline_cache[key] = (pipe, chunk_text, chunk_to_pid, chunks)
        return _pipeline_cache[key]


def _search(request: SearchRequest) -> dict[str, Any]:
    if request.strategy not in LOCAL_RETRIEVAL:
        raise HTTPException(400, "only local retrieval strategies are available in the web console")
    root = _workspace(request.workspace)
    metadata_path = root / "workspace.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    graph_available = (root / "index" / "graph.json").exists() and not metadata.get("graphStale", False)
    if "ppr" in request.strategy and not graph_available:
        raise HTTPException(400, "the selected workspace has no graph index")
    dense_path = root / "index" / "dense.npz"
    sparse_only = (os.getenv("KG_WEB_DISABLE_DENSE", "").casefold() in {"1", "true", "yes"}
                   or not dense_path.exists())
    if "ppr" in request.strategy and sparse_only:
        return _graph_search_without_dense(request, root)
    if sparse_only and request.strategy in {"bm25", "hybrid", "dense"}:
        if request.strategy == "dense":
            raise HTTPException(503, "本资料库尚无本地向量模型，请使用关键词或综合检索")
        return _bm25_search(request, root)
    pipe, chunk_text, chunk_to_pid, chunks = _get_pipeline(request.workspace, request.strategy)
    titles, paragraphs = _paragraphs(_workspace(request.workspace))
    sources = {row["pid"]: row.get("source", "") for row in paragraphs}
    started = time.perf_counter()
    candidates = pipe.candidates(request.query, {request.strategy})
    ranked = candidates.get(request.strategy, [])
    offsets = {chunk["chunk_id"]: chunk.get("offset", 0) for chunk in chunks}
    results = []
    used: set[str] = set()
    for chunk_id in ranked:
        pid = chunk_to_pid[chunk_id]
        if pid in used:
            continue
        used.add(pid)
        results.append({
            "rank": len(results) + 1,
            "chunkId": chunk_id,
            "pid": pid,
            "title": titles.get(pid, pid),
            "source": sources.get(pid, ""),
            "text": chunk_text[chunk_id],
            "offset": offsets.get(chunk_id, 0),
        })
        if len(results) >= request.topK:
            break
    return {
        "workspace": request.workspace,
        "strategy": request.strategy,
        "query": request.query,
        "latencyMs": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
        "remoteCalls": 0,
        "note": "Local retrieval only. No planner or reader model was called.",
    }


def _bm25_search(request: SearchRequest, root: Path) -> dict[str, Any]:
    """Fast, zero-network lexical fallback for workspaces without local embeddings."""
    started = time.perf_counter()
    from .bm25 import BM25, tokenize

    chunks = [json.loads(line) for line in (root / "index" / "chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    scores = BM25([row["text"] for row in chunks], DEFAULT.retrieval.bm25_k1,
                  DEFAULT.retrieval.bm25_b).scores(request.query)
    titles, paragraphs = _paragraphs(root)
    sources = {row["pid"]: row.get("source", "") for row in paragraphs}
    query_terms = set(tokenize(request.query))
    best: dict[str, tuple[float, dict[str, Any]]] = {}
    for index, chunk in enumerate(chunks):
        pid = str(chunk["pid"])
        if scores[index] > best.get(pid, (0.0, {}))[0]:
            best[pid] = (scores[index], chunk)
    ranked = sorted(best.items(), key=lambda item: item[1][0], reverse=True)
    results = []
    for pid, (score, chunk) in ranked:
        if score <= 0:
            continue
        matched = sorted(query_terms & set(tokenize(chunk["text"])))
        results.append({"rank": len(results) + 1, "chunkId": chunk["chunk_id"], "pid": pid,
                        "title": titles.get(pid, pid), "source": sources.get(pid, ""),
                        "text": chunk["text"], "offset": chunk.get("offset", 0),
                        "matchedTerms": matched, "lexicalScore": round(score, 4)})
        if len(results) >= request.topK:
            break
    return {"workspace": request.workspace, "strategy": "bm25", "query": request.query,
            "latencyMs": round((time.perf_counter() - started) * 1000, 1),
            "results": results, "remoteCalls": 0,
            "note": "本地向量模型未启用，已使用 BM25 中文关键词检索；未调用远程模型。"}


def _graph_search_without_dense(request: SearchRequest, root: Path) -> dict[str, Any]:
    """Run the real graph walk without requiring a local embedding model."""
    started = time.perf_counter()
    from .bm25 import BM25, tokenize
    from .graph.ppr import PPRIndex
    from .graph.relations import RelationIndex
    from .graph.seed import make_seeds, phrase_vocab

    chunks = [json.loads(line) for line in (root / "index" / "chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    graph = _load_graph(root)
    adjacency = graph.get("adjacency", {})
    ppr_index = PPRIndex(adjacency, alpha=DEFAULT.graph.ppr_alpha, iters=DEFAULT.graph.ppr_iters)
    bm25 = BM25([row["text"] for row in chunks], DEFAULT.retrieval.bm25_k1,
                DEFAULT.retrieval.bm25_b)
    bm25_scores = bm25.scores(request.query)
    bm25_order = sorted(range(len(chunks)), key=lambda index: bm25_scores[index], reverse=True)
    fallback_pids: list[str] = []
    for index in bm25_order:
        pid = chunks[index]["pid"]
        if bm25_scores[index] > 0 and pid not in fallback_pids:
            fallback_pids.append(pid)
        if len(fallback_pids) >= 5:
            break

    relation_index = RelationIndex.from_graph(graph)
    seeds = make_seeds(request.query, phrase_vocab(ppr_index.nodes), fallback_pids,
                       para_weight=DEFAULT.graph.paragraph_seed_weight, rel=relation_index)
    paragraph_indices, scores = ppr_index.run(seeds)
    ranked_pids: list[str] = []
    graph_score_by_pid: dict[str, float] = {}
    if len(scores):
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        floor = scores[order[0]] * DEFAULT.graph.ppr_energy_cut
        for index in order:
            if scores[index] < floor:
                break
            node = ppr_index.nodes[int(paragraph_indices[index])]
            if node.startswith("p:") and node[2:] not in ranked_pids:
                ranked_pids.append(node[2:])
                graph_score_by_pid[node[2:]] = float(scores[index])
    max_graph_score = max(graph_score_by_pid.values(), default=0.0)
    max_bm25_score = max(bm25_scores, default=0.0)
    bm25_by_pid: dict[str, float] = {}
    best_chunk_by_pid: dict[str, dict[str, Any]] = {}
    for index, chunk in enumerate(chunks):
        pid = str(chunk["pid"])
        if bm25_scores[index] > bm25_by_pid.get(pid, 0.0):
            bm25_by_pid[pid] = float(bm25_scores[index])
            best_chunk_by_pid[pid] = chunk

    if request.strategy == "ppr_dual_fill":
        candidate_pids = set(ranked_pids) | set(fallback_pids)

        def fused_score(pid: str) -> float:
            lexical = bm25_by_pid.get(pid, 0.0) / max_bm25_score if max_bm25_score else 0.0
            graph_score = graph_score_by_pid.get(pid, 0.0) / max_graph_score if max_graph_score else 0.0
            return 0.75 * lexical + 0.25 * graph_score

        # Keep graph expansion useful while ensuring exact lexical evidence can
        # outrank broadly related paragraphs.
        ranked_pids = sorted(candidate_pids, key=lambda pid: (
            fused_score(pid),
            bm25_by_pid.get(pid, 0.0), graph_score_by_pid.get(pid, 0.0)), reverse=True)

    titles, paragraphs = _paragraphs(root)
    sources = {row["pid"]: row.get("source", "") for row in paragraphs}
    chunks_by_pid: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        chunks_by_pid.setdefault(chunk["pid"], []).append(chunk)
    results = []
    for pid in ranked_pids:
        source_chunks = chunks_by_pid.get(pid, [])
        if not source_chunks:
            continue
        chunk = best_chunk_by_pid.get(pid, source_chunks[0])
        query_terms = set(tokenize(request.query))
        matched_terms = sorted(query_terms & set(tokenize(chunk["text"])))
        results.append({"rank": len(results) + 1, "chunkId": chunk["chunk_id"], "pid": pid,
                        "title": titles.get(pid, pid), "source": sources.get(pid, ""), "text": chunk["text"],
                        "offset": chunk.get("offset", 0),
                        "matchedTerms": matched_terms,
                        "lexicalScore": round(bm25_by_pid.get(pid, 0.0) / max_bm25_score, 3)
                        if request.strategy == "ppr_dual_fill" and max_bm25_score else 0.0,
                        "graphScore": round(graph_score_by_pid.get(pid, 0.0) / max_graph_score, 3)
                        if request.strategy == "ppr_dual_fill" and max_graph_score else 0.0})
        if len(results) >= request.topK:
            break
    return {"workspace": request.workspace, "strategy": request.strategy, "query": request.query,
            "latencyMs": round((time.perf_counter() - started) * 1000, 1),
            "results": results, "remoteCalls": 0,
            "graphSeeds": len(seeds),
            "note": ("已融合 Personalized PageRank 图关联和 BM25 关键词证据；排名只代表检索相关度，不代表事实正确率，未调用远程模型。"
                     if request.strategy == "ppr_dual_fill" else
                     "已在知识图谱上执行 Personalized PageRank 关系扩展；未调用远程模型。")}


@app.get("/api/health")
def health() -> dict[str, Any]:
    from .web_jobs import _llm_settings

    model_settings = _llm_settings()
    configured = bool(os.getenv("KG_LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY") or
                      os.getenv("Google_API_Key") or os.getenv("GOOGLE_API_KEY"))
    configured = configured or bool(model_settings["api_key"])
    return {"status": "ok", "service": "KGraph Studio", "remoteModelsConfigured": configured,
            "modelProvider": "OpenAI compatible" if model_settings["base_url"] else "unconfigured",
            "model": model_settings["model"] or "unconfigured",
            "remoteCallsRequireConfirmation": True, "offlineMode": not configured,
            "authEnabled": _auth_configured()}


@app.get("/api/auth/me")
def auth_me(request: Request):
    if not _auth_configured():
        return {"authenticated": True, "username": "local"}
    user = _session_user(request.cookies.get("kg_session"))
    return {"authenticated": user is not None, "username": user}


@app.post("/api/auth/login")
def auth_login(request: LoginRequest):
    if not _auth_configured():
        return {"authenticated": True, "username": "local"}
    expected_user = os.getenv("KG_AUTH_USER", "")
    expected_password = os.getenv("KG_AUTH_PASSWORD", "")
    if not (hmac.compare_digest(request.username, expected_user)
            and hmac.compare_digest(request.password, expected_password)):
        raise HTTPException(401, "用户名或密码错误")
    response = JSONResponse({"authenticated": True, "username": expected_user})
    response.set_cookie("kg_session", _session_token(expected_user), httponly=True,
                       secure=True, samesite="lax", max_age=12 * 60 * 60, path="/")
    return response


@app.post("/api/auth/logout")
def auth_logout():
    response = JSONResponse({"authenticated": False})
    response.delete_cookie("kg_session", path="/")
    return response


@app.get("/api/workspaces")
def workspaces() -> list[dict[str, Any]]:
    output = []
    for path in _workspace_dirs():
        try:
            _workspace(path.name)
        except HTTPException:
            continue
        summary = workspace_summary(path)
        if not summary.get("archived"):
            output.append(summary)
    return output


@app.post("/api/workspaces", status_code=201)
async def create_workspace(request: WorkspaceCreateRequest):
    return await run_in_threadpool(create_user_workspace, request)


class WorkspaceRenameRequest(BaseModel):
    label: str = Field(min_length=1, max_length=60)


@app.patch("/api/workspaces/{name}")
def rename_workspace(name: str, request: WorkspaceRenameRequest):
    root = _require_user_workspace(name)
    metadata_path = root / "workspace.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["label"] = request.label.strip()
    metadata["updatedAt"] = time.time()
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return workspace_summary(root)


@app.post("/api/workspaces/{name}/archive")
def archive_workspace(name: str):
    root = _require_user_workspace(name)
    metadata_path = root / "workspace.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["archived"] = True
    metadata["archivedAt"] = time.time()
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return workspace_summary(root)


@app.delete("/api/workspaces/{name}")
def delete_workspace(name: str, confirm: bool = Query(default=False)):
    root = _require_user_workspace(name)
    if not confirm:
        raise HTTPException(409, "deletion is destructive; repeat with confirm=true")
    shutil.rmtree(root)
    _clear_workspace_caches()
    return {"deleted": name}


@app.post("/api/workspaces/upload", status_code=201)
async def upload_workspace(name: str = Form(...), files: list[UploadFile] = File(...)):
    documents: list[UploadDocument] = []
    try:
        for upload, data in await _read_uploads(files):
            for row in parse_upload(upload.filename or "document", data):
                if row["text"].strip():
                    documents.append(UploadDocument(**row))
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if not documents:
        raise HTTPException(400, "no readable documents were supplied")
    return await run_in_threadpool(
        create_user_workspace, WorkspaceCreateRequest(name=name, documents=documents))


@app.post("/api/workspaces/{name}/upload")
async def append_uploads(name: str, files: list[UploadFile] = File(...)):
    root = _require_user_workspace(name)
    documents: list[UploadDocument] = []
    try:
        for upload, data in await _read_uploads(files):
            for row in parse_upload(upload.filename or "document", data):
                if row["text"].strip():
                    documents.append(UploadDocument(**row))
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return await run_in_threadpool(append_documents, root, documents)


async def _read_uploads(files: list[UploadFile]) -> list[tuple[UploadFile, bytes]]:
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(413, f"at most {MAX_UPLOAD_FILES} files may be uploaded at once")
    uploads: list[tuple[UploadFile, bytes]] = []
    total = 0
    for upload in files:
        per_file_limit = MAX_ARCHIVE if (upload.filename or "").lower().endswith(".zip") else MAX_FILE
        data = await upload.read(min(per_file_limit, MAX_UPLOAD_BYTES - total) + 1)
        if len(data) > per_file_limit:
            raise HTTPException(413, "file exceeds its allowed upload size")
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "combined upload size exceeds 100 MiB")
        uploads.append((upload, data))
    return uploads


@app.post("/api/workspaces/{name}/url")
async def import_url(name: str, request: UrlImportRequest):
    root = _require_user_workspace(name)
    try:
        row = await run_in_threadpool(fetch_webpage, request.url)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return await run_in_threadpool(append_documents, root, [UploadDocument(**row)])


@app.get("/api/workspaces/{name}/versions")
def versions(name: str):
    return list_versions(_workspace(name))


@app.get("/api/workspaces/{name}/versions/diff")
def version_diff(name: str, left: str, right: str):
    try:
        return diff_versions(_workspace(name), left, right)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/workspaces/{name}/versions/{version}/rollback")
def version_rollback(name: str, version: str):
    root = _require_user_workspace(name)
    try:
        result = rollback_version(root, version)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    _clear_workspace_caches()
    return result


@app.post("/api/tasks/graph", status_code=201)
def propose_graph_task(request: GraphTaskRequest):
    root = _require_user_workspace(request.workspace)
    estimate = graph_estimate(root)
    try:
        return task_store.create("build_graph", {"workspace": root.name}, estimate,
                                 auto_run_free=True, dedupe_key=f"build_graph:{root.name}",
                                 owner=_request_user.get())
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/tasks/answer", status_code=201)
def propose_answer_task(request: AnswerTaskRequest):
    root = _workspace(request.workspace)
    estimate = answer_estimate(request.question)
    return task_store.create("answer", {"workspace": root.name, "question": request.question,
                                         "retrievalStrategy": request.retrievalStrategy},
                             estimate, auto_run_free=True, owner=_request_user.get())


@app.get("/api/tasks")
def tasks():
    return task_store.list(owner=_request_user.get())


def _owned_task(task_id: str) -> dict[str, Any]:
    try:
        task = task_store.load(task_id)
    except (ValueError, OSError, json.JSONDecodeError):
        raise HTTPException(404, "task not found")
    if task.get("owner") != _request_user.get():
        raise HTTPException(404, "task not found")
    return task


@app.get("/api/tasks/{task_id}")
def task(task_id: str):
    return _owned_task(task_id)


@app.get("/api/tasks/{task_id}/events")
def task_events(task_id: str):
    _owned_task(task_id)
    return task_store.events(task_id)


@app.post("/api/tasks/{task_id}/confirm")
def confirm_task(task_id: str, request: ConfirmRequest):
    _owned_task(task_id)
    try:
        return task_store.confirm(task_id, request.token)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/tasks/{task_id}/resume")
def resume_task(task_id: str):
    _owned_task(task_id)
    try:
        return task_store.resume(task_id)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/tasks/{task_id}/cancel")
def cancel_task(task_id: str):
    _owned_task(task_id)
    try:
        return task_store.cancel(task_id)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/workspaces/{name}/graph")
def graph(name: str, query: str = "", limit: int = Query(default=24, ge=1, le=60),
          offset: int = Query(default=0, ge=0)):
    return graph_snapshot(_workspace(name), query=query, limit=limit, offset=offset)


@app.get("/api/workspaces/{name}/graph/review")
def graph_review_endpoint(name: str, query: str = "", limit: int = Query(default=100, ge=1, le=500)):
    return graph_review(_workspace(name), query=query, limit=limit)


@app.get("/api/workspaces/{name}/graph/provenance/{pid}")
def graph_provenance(name: str, pid: str):
    root = _workspace(name)
    _, rows = _paragraphs(root)
    row = next((item for item in rows if str(item.get("pid")) == pid), None)
    if row is None:
        raise HTTPException(404, "source paragraph not found")
    return {"pid": pid, "title": row.get("title", pid), "source": row.get("source"),
            "sentences": row.get("sentences", [])}


@app.get("/api/workspaces/{name}/documents")
def documents(name: str, query: str = "", limit: int = Query(default=30, ge=1, le=100)):
    root = _workspace(name)
    _, rows = _paragraphs(root)
    needle = query.casefold().strip()
    output = []
    for row in rows:
        text = " ".join(row.get("sentences") or [])
        title = str(row.get("title", ""))
        if needle and needle not in title.casefold() and needle not in text.casefold():
            continue
        output.append({"pid": row.get("pid"), "title": title, "source": row.get("source", ""),
                       "text": text[:1200]})
        if len(output) >= limit:
            break
    return {"items": output, "count": len(output), "query": query}


@app.get("/api/runs")
def runs(limit: int = Query(default=20, ge=1, le=100)):
    log_dir = ROOT / "logs"
    paths = sorted(log_dir.glob("answer_*.jsonl"), key=lambda path: path.stat().st_mtime,
                   reverse=True) if log_dir.exists() else []
    summaries = [summary for path in paths[:limit] if (summary := summarize_run(path))]
    return summaries


@app.post("/api/search")
async def search(request: SearchRequest):
    _workspace(request.workspace)
    return await run_in_threadpool(_search, request)


if WEB_DIST.exists():
    assets = WEB_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        candidate = (WEB_DIST / path).resolve()
        if path and candidate.is_file() and WEB_DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    def missing_frontend():
        return {"message": "Frontend not built. Run: cd web && npm install && npm run build"}
