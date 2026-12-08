import io
import json
import asyncio
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from kgrag import web_ingest
from kgrag import web
from kgrag.web_ingest import _PublicRedirect, fetch_webpage, parse_document, parse_upload
from kgrag.web_jobs import (diff_versions, list_versions, make_answer_runner,
                            make_graph_runner, rollback_version, _workspace as resolve_job_workspace)
from kgrag.web_tasks import TaskStore
from kgrag.web import (UploadDocument, WorkspaceCreateRequest, _documents_to_rows, create_user_workspace,
                       graph_review, graph_snapshot, summarize_run, workspace_summary, _search,
                       SearchRequest, _rebuild_local_indexes)


def test_workspace_summary_reads_local_artifacts(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "cache").mkdir()
    (tmp_path / "corpus" / "stats.json").write_text(
        json.dumps({"questions": 3, "paragraphs": 7, "chunks": 9}), encoding="utf-8")
    (tmp_path / "index" / "graph.json").write_text("{}", encoding="utf-8")
    (tmp_path / "cache" / "extract.e2.jsonl").write_text(
        json.dumps({"k": "one", "triples": []}) + "\n", encoding="utf-8")
    summary = workspace_summary(tmp_path)
    assert summary["questions"] == 3
    assert summary["paragraphs"] == 7
    assert summary["hasGraph"] is True
    assert summary["extractedChunks"] == 1


def test_workspace_summary_identifies_user_library(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "workspace.json").write_text(
        json.dumps({"label": "产品资料", "source": "user"}), encoding="utf-8")
    summary = workspace_summary(tmp_path)
    assert summary["label"] == "产品资料"
    assert summary["source"] == "user"
    assert summary["hasGraph"] is False


def test_created_workspace_records_owner(tmp_path, monkeypatch):
    monkeypatch.setattr("kgrag.web.ROOT", tmp_path)
    monkeypatch.setattr("kgrag.web.USER_DATA_ROOT", tmp_path)
    monkeypatch.setattr("kgrag.web._rebuild_local_indexes", lambda root: None)
    result = create_user_workspace(WorkspaceCreateRequest(name="Owned", documents=[UploadDocument(name="a.txt", text="hello")]))
    metadata = json.loads((tmp_path / result["id"] / "workspace.json").read_text(encoding="utf-8"))
    assert metadata["owner"] == "local"


def test_uploaded_documents_keep_titles_sources_and_paragraphs():
    documents = [UploadDocument(
        name="guide.md",
        text="# 安装说明\n先安装依赖，再启动服务。\n\n普通段落会沿用文件名。",
    )]
    paragraphs, chunks = _documents_to_rows(documents)
    assert [row["title"] for row in paragraphs] == ["安装说明", "guide"]
    assert all(row["source"] == "guide.md" for row in paragraphs)
    assert [row["pid"] for row in paragraphs] == ["u001-p0001", "u001-p0002"]
    assert len(chunks) == 2


def test_offline_workspace_builds_bm25_index_and_searches_without_vector_model(tmp_path, monkeypatch):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    paragraphs = [{"pid": "u001-p0001", "title": "青岬湿地", "source": "湿地概览.md", "sentences": [
        "黑脸琵鹭在白鹭滩觅食。"]}]
    chunks = [{"pid": "u001-p0001", "chunk_id": "c1", "text": "黑脸琵鹭在白鹭滩觅食。"}]
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in paragraphs) + "\n", encoding="utf-8")
    (tmp_path / "index" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in chunks) + "\n", encoding="utf-8")
    monkeypatch.setenv("KG_WEB_DISABLE_DENSE", "1")
    _rebuild_local_indexes(tmp_path)
    monkeypatch.setattr("kgrag.web._workspace", lambda name: tmp_path)
    result = _search(SearchRequest(workspace="sample", query="白鹭滩", strategy="hybrid"))
    assert result["strategy"] == "bm25"
    assert result["results"][0]["pid"] == "u001-p0001"
    assert result["results"][0]["source"] == "湿地概览.md"
    assert "未调用远程模型" in result["note"]


def test_web_sparse_mode_ignores_stale_dense_index_and_returns_chinese_hits(tmp_path, monkeypatch):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    paragraphs = [
        {"pid": "u001-p0001", "title": "长江源头", "source": "长江概况.md", "sentences": [
            "长江发源于青藏高原的唐古拉山脉，流经多个省份后注入东海。"]},
        {"pid": "u001-p0002", "title": "黄河流域", "source": "黄河概况.md", "sentences": [
            "黄河发源于巴颜喀拉山，最终注入渤海。"]},
    ]
    chunks = [
        {"pid": row["pid"], "chunk_id": f"c{i}", "text": row["sentences"][0], "offset": 0}
        for i, row in enumerate(paragraphs, start=1)
    ]
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in paragraphs) + "\n", encoding="utf-8")
    (tmp_path / "index" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in chunks) + "\n", encoding="utf-8")
    # A dense artifact can outlive its embedding model. Web search must not
    # attempt a slow network model download in that state.
    (tmp_path / "index" / "dense.npz").write_bytes(b"stale-placeholder")
    monkeypatch.setenv("KG_WEB_DISABLE_DENSE", "1")
    monkeypatch.setattr("kgrag.web._workspace", lambda name: tmp_path)

    result = _search(SearchRequest(workspace="sample", query="长江发源于哪里", strategy="hybrid"))

    assert result["strategy"] == "bm25"
    assert result["remoteCalls"] == 0
    assert result["results"][0]["pid"] == "u001-p0001"
    assert result["results"][0]["source"] == "长江概况.md"
    assert result["results"][0]["matchedTerms"]


def test_web_planner_load_ignores_stale_dense_artifact(tmp_path):
    from copy import deepcopy
    from kgrag.cli import _load
    from kgrag.config import DEFAULT

    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "chunks.jsonl").write_text(
        json.dumps({"chunk_id": "c1", "pid": "p1", "text": "长江发源于青藏高原"},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "index" / "dense.npz").write_bytes(b"stale-placeholder")
    cfg = deepcopy(DEFAULT)
    cfg.data_dir = str(tmp_path)

    chunks, ids, matrix, chunk_text, chunk_to_pid = _load(cfg, allow_sparse=True)

    assert ids == ["c1"]
    assert matrix is None
    assert chunks[0]["text"] == chunk_text["c1"]
    assert chunk_to_pid["c1"] == "p1"


def test_graph_retrieval_runs_ppr_without_dense_index(tmp_path, monkeypatch):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text(
        json.dumps({"pid": "p1", "title": "Bird Habitat", "sentences": ["Spoonbills feed at Egret Flats."]}) + "\n",
        encoding="utf-8")
    chunks = [
        {"pid": "p1", "chunk_id": "c1", "text": "Black-faced spoonbills feed at Egret Flats."},
        {"pid": "p2", "chunk_id": "c2", "text": "The tidal river has monthly water-quality checks."},
    ]
    (tmp_path / "index" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in chunks) + "\n", encoding="utf-8")
    graph = {"adjacency": {
        "q:black faced spoonbill": {"p:p1": 1.0}, "p:p1": {"q:black faced spoonbill": 1.0},
        "q:egret flats": {"p:p1": 1.0}, "p:p2": {},
    }, "display": {"black faced spoonbill": "Black-faced spoonbill"}, "relations": []}
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    monkeypatch.setattr("kgrag.web._workspace", lambda name: tmp_path)
    result = _search(SearchRequest(workspace="sample", query="Black-faced spoonbill Egret Flats",
                                   strategy="ppr_dual_fill", topK=3))
    assert result["strategy"] == "ppr_dual_fill"
    assert result["graphSeeds"] > 0
    assert result["results"][0]["pid"] == "p1"
    assert "BM25" in result["note"]


def test_graph_dual_fill_reranks_exact_lexical_evidence_ahead_of_broad_graph_context(tmp_path, monkeypatch):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    paragraphs = [
        {"pid": "p1", "title": "Bird Habitat", "source": "birds.md",
         "sentences": ["Black-faced spoonbill feeds at Egret Flats."]},
        {"pid": "p2", "title": "Wetland Overview", "source": "overview.md",
         "sentences": ["This reserve has several habitats and protected shorelines."]},
    ]
    chunks = [
        {"pid": "p1", "chunk_id": "c1", "text": "Black-faced spoonbill feeds at Egret Flats."},
        {"pid": "p2", "chunk_id": "c2", "text": "This reserve has several habitats and protected shorelines."},
    ]
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text(
        "\n".join(json.dumps(row) for row in paragraphs) + "\n", encoding="utf-8")
    (tmp_path / "index" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in chunks) + "\n", encoding="utf-8")
    graph = {"adjacency": {
        "q:black faced": {"p:p2": 1.0}, "p:p2": {"q:black faced": 1.0, "q:egret flats": 1.0},
        "q:egret flats": {"p:p2": 1.0}, "p:p1": {},
    }, "display": {"black faced": "Black-faced", "egret flats": "Egret Flats"}, "relations": []}
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    monkeypatch.setattr("kgrag.web._workspace", lambda name: tmp_path)

    result = _search(SearchRequest(workspace="sample", query="Black-faced spoonbill Egret Flats",
                                   strategy="ppr_dual_fill", topK=2))

    assert result["results"][0]["pid"] == "p1"
    assert result["results"][0]["source"] == "birds.md"
    assert result["results"][0]["matchedTerms"]
    assert result["results"][0]["lexicalScore"] > result["results"][1]["lexicalScore"]
    assert result["results"][1]["graphScore"] > result["results"][0]["graphScore"]


def test_bm25_tokenizer_matches_chinese_keywords():
    from kgrag.bm25 import BM25

    index = BM25(["黑脸琵鹭在白鹭滩觅食", "潮汐河口水质监测"])
    scores = index.scores("白鹭滩")
    assert scores[0] > 0
    assert scores[1] == 0


def test_web_llm_settings_use_existing_provider_config(monkeypatch):
    from kgrag.web_jobs import _llm_settings

    monkeypatch.setenv("KG_LLM_PROVIDER", "openai")
    monkeypatch.setenv("KG_LLM_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("KG_LLM_MODEL", "example-chat")
    monkeypatch.setenv("KG_LLM_API_KEY", "private-test-value")
    assert _llm_settings("GRAPH") == {
        "model": "example-chat", "base_url": "https://api.example.test/v1",
        "api_key": "private-test-value",
    }


def test_remote_credentials_are_loaded_after_service_restart(tmp_path, monkeypatch):
    from pathlib import Path
    from kgrag.web_jobs import _remote_credentials_available

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("KG_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("Google_API_Key", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    config = tmp_path / ".config" / "kg-graphrag"
    config.mkdir(parents=True)
    (config / "openrouter.env").write_text(
        "KG_LLM_API_KEY=file-secret\nKG_LLM_MODEL=model\n", encoding="utf-8")

    assert _remote_credentials_available() is True


def test_web_llm_model_prefers_role_config_and_ignores_local_proxy_for_other_host(monkeypatch):
    from kgrag.web_jobs import _llm_settings, OPENROUTER_URL

    monkeypatch.setenv("KG_LLM_MODEL", "recursive/flint-v1.0:free")
    monkeypatch.setenv("KG_LLM_BASE_URL", OPENROUTER_URL)
    monkeypatch.setenv("KG_LLM_API_KEY", "private-test-value")
    monkeypatch.setenv("KGRAPH_WEB_READER_MODEL", "paid-or-stale-model")
    monkeypatch.setenv("OPENROUTER_PROXY_URL", "http://127.0.0.1:7890")
    assert _llm_settings("READER")["model"] == "paid-or-stale-model"
    assert _llm_settings("GRAPH")["model"] == "recursive/flint-v1.0:free"


def test_graph_model_override_does_not_change_planner_or_reader(monkeypatch):
    from kgrag.web_jobs import _llm_settings

    monkeypatch.setenv("KG_LLM_MODEL", "shared-model")
    monkeypatch.setenv("KGRAPH_WEB_GRAPH_MODEL", "baidu/ernie-5.5-flash-preview:free")

    assert _llm_settings("GRAPH")["model"] == "baidu/ernie-5.5-flash-preview:free"
    assert _llm_settings("PLANNER")["model"] == "shared-model"
    assert _llm_settings("READER")["model"] == "shared-model"


def test_private_role_model_config_overrides_stale_container_environment(tmp_path, monkeypatch):
    from pathlib import Path
    from kgrag.web_jobs import _llm_settings

    config_dir = tmp_path / ".config" / "kg-graphrag"
    config_dir.mkdir(parents=True)
    (config_dir / "openrouter.env").write_text(
        "KGRAPH_WEB_GRAPH_MODEL=recursive/flint-v1.0:free\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("KGRAPH_WEB_GRAPH_MODEL", "particle-ai/particle-1:free")
    assert _llm_settings("GRAPH")["model"] == "recursive/flint-v1.0:free"


def test_web_llm_settings_loads_local_dotenv_defaults(tmp_path, monkeypatch):
    from pathlib import Path
    from kgrag.web_jobs import _llm_settings

    (tmp_path / ".env").write_text(
        "KG_LLM_PROVIDER=openai\nKG_LLM_BASE_URL=https://api.example.test/v1\n"
        "KG_LLM_MODEL=local-chat\nKG_LLM_API_KEY=local-secret\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("KG_LLM_BASE_URL", "KG_LLM_MODEL", "KG_LLM_API_KEY",
                 "KGRAPH_WEB_GRAPH_MODEL", "KGRAPH_WEB_PLANNER_MODEL", "KGRAPH_WEB_READER_MODEL"):
        monkeypatch.delenv(name, raising=False)

    assert _llm_settings("GRAPH") == {
        "model": "local-chat", "base_url": "https://api.example.test/v1",
        "api_key": "local-secret",
    }


def test_web_llm_settings_uses_codex_model_provider_and_env_key(tmp_path, monkeypatch):
    from pathlib import Path
    from kgrag.web_jobs import _llm_settings

    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "config.toml").write_text(
        'model_provider = "linkapi"\nmodel = "gpt-5.6-terra"\n'
        '[model_providers.linkapi]\nbase_url = "https://linkapi.ai/v1"\n'
        'wire_api = "responses"\nenv_key = "CODEX_LINK_API_KEY"\n',
        encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("KG_LLM_PROVIDER", "KG_LLM_BASE_URL", "KG_LLM_MODEL", "KG_LLM_API_KEY",
                 "KGRAPH_WEB_GRAPH_MODEL", "KGRAPH_WEB_PLANNER_MODEL", "KGRAPH_WEB_READER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CODEX_LINK_API_KEY", "codex-provider-test-key")

    assert _llm_settings("GRAPH") == {
        "model": "gpt-5.6-terra", "base_url": "https://linkapi.ai/v1",
        "api_key": "codex-provider-test-key",
    }


def test_free_graph_extraction_is_serialized():
    from kgrag.web_jobs import _extraction_workers

    class Model:
        model = "baidu/ernie-5.5-flash-preview:free"

    assert _extraction_workers(Model(), 20) == 1
    assert _extraction_workers(Model(), 0) == 1


def test_paid_graph_extraction_keeps_bounded_parallelism():
    from kgrag.web_jobs import _extraction_workers

    class Model:
        model = "provider/model"

    assert _extraction_workers(Model(), 20) == 2
    assert _extraction_workers(Model(), 1) == 1


def test_free_graph_model_estimate_is_zero_but_discloses_remote_data_transfer(tmp_path, monkeypatch):
    from kgrag.web_jobs import graph_estimate

    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "chunks.jsonl").write_text(
        json.dumps({"text": "Alice founded Acme."}) + "\n", encoding="utf-8")
    monkeypatch.setenv("KG_LLM_MODEL", "recursive/flint-v1.0:free")
    estimate = graph_estimate(tmp_path)

    assert estimate["estimatedCostUsd"] == {"low": 0.0, "high": 0.0}
    assert estimate["freeModel"] is True
    assert "发送" in estimate["note"]


def test_answer_estimate_marks_free_only_when_both_models_are_free(monkeypatch):
    from kgrag.web_jobs import answer_estimate

    monkeypatch.setenv("KGRAPH_WEB_PLANNER_MODEL", "recursive/flint-v1.0:free")
    monkeypatch.setenv("KGRAPH_WEB_READER_MODEL", "recursive/flint-v1.0:free")
    estimate = answer_estimate("question")
    assert estimate["freeModel"] is True
    assert estimate["estimatedCostUsd"] == {"low": 0.0, "high": 0.0}

    monkeypatch.setenv("KGRAPH_WEB_READER_MODEL", "paid/reader")
    estimate = answer_estimate("question")
    assert estimate["freeModel"] is False
    assert estimate["estimatedCostUsd"]["high"] > 0


def test_graph_build_skips_optional_synonym_embeddings_when_unavailable(tmp_path, monkeypatch):
    import hashlib
    from kgrag.graph import build as graph_build

    chunks = [{"chunk_id": "c1", "pid": "u001-p0001", "text": "Alice founded Acme Labs."}]
    paragraphs = [{"pid": "u001-p0001", "title": "Alice", "sentences": ["Alice founded Acme Labs."]}]
    chunks_path = tmp_path / "chunks.jsonl"
    paragraphs_path = tmp_path / "paragraphs.jsonl"
    cache_path = tmp_path / "extract.jsonl"
    out_path = tmp_path / "graph.json"
    chunks_path.write_text(json.dumps(chunks[0]) + "\n", encoding="utf-8")
    paragraphs_path.write_text(json.dumps(paragraphs[0]) + "\n", encoding="utf-8")
    key = hashlib.sha1(f"e2|{chunks[0]['text']}".encode()).hexdigest()[:16]
    cache_path.write_text(json.dumps({"k": key, "triples": [["Alice", "founded", "Acme Labs"]]}) + "\n",
                          encoding="utf-8")
    monkeypatch.setattr(graph_build, "_synonym_edges",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no model")))
    stats = graph_build.build(chunks_path, paragraphs_path, cache_path, out_path, "missing",
                              extract_version="e2")
    graph = json.loads(out_path.read_text(encoding="utf-8"))
    assert stats["labelled_triples"] == 1
    assert stats["synonym_edges"] == 0
    assert graph["tripleEvidence"][0]["pids"] == ["u001-p0001"]


def test_graph_build_skips_synonym_embeddings_when_dense_is_disabled(tmp_path, monkeypatch):
    import hashlib
    from kgrag.graph import build as graph_build

    chunk = {"chunk_id": "c1", "pid": "p1", "text": "Alice founded Acme Labs."}
    chunks_path = tmp_path / "chunks.jsonl"
    paragraphs_path = tmp_path / "paragraphs.jsonl"
    cache_path = tmp_path / "extract.jsonl"
    out_path = tmp_path / "graph.json"
    chunks_path.write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    paragraphs_path.write_text(json.dumps({"pid": "p1", "title": "Alice"}) + "\n", encoding="utf-8")
    key = hashlib.sha1(f"e2|{chunk['text']}".encode()).hexdigest()[:16]
    cache_path.write_text(json.dumps({"k": key, "triples": [["Alice", "founded", "Acme Labs"]]}) + "\n",
                          encoding="utf-8")
    monkeypatch.setenv("KG_WEB_DISABLE_DENSE", "1")
    monkeypatch.setattr(graph_build, "_synonym_edges",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must skip")))

    stats = graph_build.build(chunks_path, paragraphs_path, cache_path, out_path, "model",
                              extract_version="e2")

    assert stats["labelled_triples"] == 1
    assert stats["synonym_edges"] == 0
    assert json.loads(out_path.read_text(encoding="utf-8"))["tripleEvidence"]


def test_graph_snapshot_returns_connected_subgraph(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text(
        json.dumps({"pid": "1", "title": "Ada Lovelace", "sentences": ["text"]}) + "\n",
        encoding="utf-8",
    )
    graph = {
        "adjacency": {"q:ada": {"p:1": 0.5}, "p:1": {"q:ada": 1.0}},
        "display": {"ada": "Ada Lovelace"},
        "relations": [],
        "tripleEvidence": [{
            "subject": "ada", "relation": "worked in", "object": "london",
            "supportCount": 1, "pids": ["1"],
        }],
    }
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    result = graph_snapshot(tmp_path, query="Ada Lovelace", limit=20)
    assert {node["id"] for node in result["nodes"]} == {"q:ada", "q:london"}
    assert result["nodes"][0]["sourcePids"] == ["1"]
    assert len(result["edges"]) == 1
    assert result["edges"][0]["relation"] == "worked in"
    assert all(node["type"] == "entity" for node in result["nodes"])


def test_stale_graph_is_rejected_by_graph_read_api(tmp_path):
    from fastapi import HTTPException

    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "graph.json").write_text(json.dumps({"adjacency": {}}), encoding="utf-8")
    (tmp_path / "workspace.json").write_text(json.dumps({"graphStale": True}), encoding="utf-8")

    with pytest.raises(HTTPException) as error:
        web._load_graph(tmp_path)
    assert error.value.status_code == 409


def test_graph_snapshot_without_search_returns_bounded_evidenced_overview(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text("", encoding="utf-8")
    graph = {
        "adjacency": {
            "q:ada": {"q:grace": 1.0, "p:1": 1.0}, "p:1": {"q:ada": 1.0},
            "q:grace": {"q:ada": 1.0, "p:2": 1.0}, "p:2": {"q:grace": 1.0},
        },
        "display": {"ada": "Ada", "grace": "Grace"},
        "relations": [],
    }
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    result = graph_snapshot(tmp_path, limit=20)
    assert {node["id"] for node in result["nodes"]} == {"q:ada", "q:grace"}
    assert len(result["edges"]) == 1
    assert sum(node["focus"] for node in result["nodes"]) == 0
    assert sum(node["overviewCenter"] for node in result["nodes"]) == 2
    assert result["view"] == "overview"
    assert result["edgeSource"] == "entity_adjacency"
    assert {match["id"] for match in result["matches"]} == {"q:ada", "q:grace"}


def test_graph_snapshot_paginates_overview_entities(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text("", encoding="utf-8")
    graph = {
        "adjacency": {},
        "display": {"ada": "Ada", "grace": "Grace", "alan": "Alan"},
        "relations": [],
        "tripleEvidence": [
            {"subject": "ada", "relation": "worked with", "object": "grace"},
            {"subject": "ada", "relation": "met", "object": "alan"},
        ],
    }
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")

    first = graph_snapshot(tmp_path, limit=2, offset=0)
    second = graph_snapshot(tmp_path, limit=2, offset=2)

    assert first["overviewTotal"] == second["overviewTotal"] == 3
    assert first["overviewOffset"] == 0
    assert second["overviewOffset"] == 2
    assert len(first["matches"]) == 2
    assert len(second["matches"]) == 1
    assert {match["id"] for match in first["matches"]}.isdisjoint(
        {match["id"] for match in second["matches"]})
    assert sum(node["overviewCenter"] for node in first["nodes"]) == 2
    assert sum(node["overviewCenter"] for node in second["nodes"]) == 1
    assert first["view"] == second["view"] == "overview"
    assert second["nodes"][0]["id"] == second["matches"][0]["id"]


def test_graph_snapshot_global_overview_is_multicenter_and_bounded(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text("", encoding="utf-8")
    display = {}
    triples = []
    for index in range(6):
        root = f"hub-{index}"
        display[root] = root.title()
        for neighbour in (f"item-{index}-a", f"item-{index}-b"):
            display[neighbour] = neighbour
            triples.append({"subject": root, "relation": "connects to", "object": neighbour})
    (tmp_path / "index" / "graph.json").write_text(json.dumps({
        "adjacency": {}, "display": display, "relations": [], "tripleEvidence": triples,
    }), encoding="utf-8")

    result = graph_snapshot(tmp_path, limit=20)

    assert result["view"] == "overview"
    assert len(result["nodes"]) <= 16
    assert sum(node["overviewCenter"] for node in result["nodes"]) == 4
    assert len(result["edges"]) == 8


def test_graph_snapshot_hides_duplicate_source_paragraphs_and_wikipedia_metadata(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text(
        "".join(json.dumps({"pid": f"p{i}", "title": "Wikipedia-云南省"}) + "\n"
                for i in range(30)), encoding="utf-8")
    graph = {
        "adjacency": {},
        "display": {"云南省": "云南省", "原文链接": "原文链接",
                    "cc by sa 4 0": "CC BY-SA 4.0"},
        "relations": [],
        "tripleEvidence": [
            {"subject": "云南省", "relation": "位于", "object": "中国", "supportCount": 3},
            {"subject": "原文链接", "relation": "指向", "object": "云南省", "supportCount": 1},
            {"subject": "cc by sa 4 0", "relation": "许可", "object": "gfdl", "supportCount": 1},
        ],
    }
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")

    result = graph_snapshot(tmp_path, query="云南省")

    assert {node["label"] for node in result["nodes"]} == {"云南省", "中国"}
    assert len(result["edges"]) == 1
    assert result["totalEdges"] == 1


def test_graph_snapshot_partial_search_suggests_entities_without_guessing_a_center(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text("", encoding="utf-8")
    graph = {
        "adjacency": {},
        "display": {"云南省": "云南省", "云南": "云南", "青海省": "青海省"},
        "relations": [],
        "tripleEvidence": [
            {"subject": "云南省", "relation": "位于", "object": "中国", "supportCount": 3},
            {"subject": "云南", "relation": "简称", "object": "云", "supportCount": 1},
            {"subject": "青海省", "relation": "位于", "object": "中国", "supportCount": 2},
        ],
    }
    (tmp_path / "index" / "graph.json").write_text(json.dumps(graph), encoding="utf-8")

    result = graph_snapshot(tmp_path, query="南")

    assert result["nodes"] == []
    assert {match["label"] for match in result["matches"]} == {"云南省", "云南"}


def test_graph_review_reports_provenance_and_conflicts(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "index").mkdir()
    (tmp_path / "corpus" / "paragraphs.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "index" / "graph.json").write_text(json.dumps({
        "adjacency": {}, "display": {}, "relations": [], "tripleEvidence": [
            {"subject": "Ada", "relation": "worked in", "object": "London",
             "chunkIds": ["c1"], "pids": ["p1"], "supportCount": 1, "confidence": 0.65},
            {"subject": "Ada", "relation": "worked in", "object": "Paris",
             "chunkIds": ["c2"], "pids": ["p2"], "supportCount": 1, "confidence": 0.65},
        ]}), encoding="utf-8")
    result = graph_review(tmp_path)
    assert len(result["items"]) == 2
    assert result["conflicts"][0]["objects"] == ["London", "Paris"]


def test_summarize_run_marks_finished(tmp_path):
    path = tmp_path / "run.jsonl"
    events = [
        {"event": "run_started", "run_id": "r1", "n_questions": 2, "pid": 99999999},
        {"event": "retrieval_complete", "index": 1},
        {"event": "run_finished"},
    ]
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    result = summarize_run(path)
    assert result is not None
    assert result["state"] == "finished"
    assert result["progress"] == 50.0


def test_document_parsers_cover_text_html_docx_and_pdf():
    assert parse_document("notes.txt", b"hello") == "hello"
    assert parse_document("page.html", b"<h1>Title</h1><script>bad()</script><p>Body</p>") == "Title\nBody"

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body><w:p><w:r><w:t>DOCX text</w:t></w:r></w:p></w:body></w:document>'
    )
    docx = io.BytesIO()
    with zipfile.ZipFile(docx, "w") as archive:
        archive.writestr("word/document.xml", document_xml)
    assert parse_document("report.docx", docx.getvalue()) == "DOCX text"

    from pypdf import PdfWriter
    pdf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(pdf)
    assert parse_document("blank.pdf", pdf.getvalue()) == ""


def _zip_bytes(entries: list[tuple[str, bytes]], compression=zipfile.ZIP_STORED) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return output.getvalue()


def test_zip_parsing_and_security_limits(monkeypatch):
    rows = parse_upload("library.zip", _zip_bytes([
        ("guide/readme.md", b"Guide"), ("notes.txt", b"Notes"), ("skip.bin", b"ignored")]))
    assert [row["name"] for row in rows] == ["guide/readme.md", "notes.txt"]

    with pytest.raises(ValueError, match="path traversal"):
        parse_upload("bad.zip", _zip_bytes([("../secret.txt", b"no")]))
    with pytest.raises(ValueError, match="nested ZIP"):
        parse_upload("bad.zip", _zip_bytes([("inner.zip", b"no")]))

    symlink = io.BytesIO()
    with zipfile.ZipFile(symlink, "w") as archive:
        info = zipfile.ZipInfo("link.txt")
        info.external_attr = (0o120777 << 16)
        archive.writestr(info, b"target")
    with pytest.raises(ValueError, match="symlinks"):
        parse_upload("bad.zip", symlink.getvalue())

    # Keep the compressed archive below the input limit while making its
    # expanded payload exceed that same bound.
    monkeypatch.setattr(web_ingest, "MAX_ARCHIVE", 200)
    with pytest.raises(ValueError, match="extraction limit"):
        parse_upload("bomb.zip", _zip_bytes([("large.txt", b"x" * 201)], zipfile.ZIP_DEFLATED))


def test_url_import_rejects_private_hosts_and_redirects(monkeypatch):
    monkeypatch.setattr(web_ingest.socket, "getaddrinfo", lambda *_: [(None, None, None, None, ("127.0.0.1", 0))])
    with pytest.raises(ValueError, match="private"):
        fetch_webpage("http://example.test/file")
    handler = _PublicRedirect()
    with pytest.raises(ValueError, match="private"):
        handler.redirect_request(None, None, 302, "redirect", {}, "http://localhost/admin")


def test_task_ids_and_concurrent_confirmation_are_exactly_once(tmp_path):
    store = TaskStore(tmp_path)
    with pytest.raises(ValueError, match="invalid task id"):
        store.load("../../secret")

    started = threading.Event()
    calls = 0
    lock = threading.Lock()

    def runner(task, progress):
        nonlocal calls
        with lock:
            calls += 1
        started.set()
        return {"ok": True}

    store.register("test", runner)
    task = store.create("test", {}, {})

    def confirm():
        try:
            store.confirm(task["id"], task["confirmationToken"])
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: confirm(), range(8)))
    assert results.count(True) == 1
    assert started.wait(2)
    assert calls == 1


def test_recovery_and_concurrent_resume_are_exactly_once(tmp_path):
    store = TaskStore(tmp_path)
    task = store.create("test", {}, {})
    task["state"] = "running"
    store.save(task)
    assert store.recover() == 1
    assert store.load(task["id"])["state"] == "interrupted"

    calls = 0
    done = threading.Event()
    lock = threading.Lock()

    def runner(task, progress):
        nonlocal calls
        with lock:
            calls += 1
        done.set()
        return {"resumed": True}

    store.register("test", runner)

    def resume():
        try:
            store.resume(task["id"])
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: resume(), range(6)))
    assert results.count(True) == 1
    assert done.wait(2)
    assert calls == 1


def test_task_cancellation_is_persisted_and_terminal(tmp_path):
    store = TaskStore(tmp_path)
    proposed = store.create("test", {}, {})
    cancelled = store.cancel(proposed["id"])
    assert cancelled["state"] == "cancelled"
    with pytest.raises(ValueError, match="already cancelled"):
        store.cancel(proposed["id"])

    running = store.create("test", {}, {})
    running["state"] = "running"
    store.save(running)
    requested = store.cancel(running["id"])
    assert requested["state"] == "running"
    assert requested["cancelRequested"] is True


def test_graph_task_deduplication_is_atomic_and_scoped(tmp_path):
    store = TaskStore(tmp_path)
    first = store.create("build_graph", {"workspace": "library-a"}, {},
                         dedupe_key="build_graph:library-a")
    with pytest.raises(ValueError, match="已有建图任务"):
        store.create("build_graph", {"workspace": "library-a"}, {},
                     dedupe_key="build_graph:library-a")
    other = store.create("build_graph", {"workspace": "library-b"}, {},
                         dedupe_key="build_graph:library-b")
    assert first["id"] != other["id"]


@pytest.mark.parametrize("state", ["queued", "running", "interrupted"])
def test_restart_finishes_pending_cancellation_without_resuming(tmp_path, state):
    store = TaskStore(tmp_path)
    task = store.create("build_graph", {"workspace": "library"}, {})
    task.update(state=state, cancelRequested=True)
    store.save(task)
    assert store.recover() == 1
    assert store.load(task["id"])["state"] == "cancelled"
    assert store.recover() == 0


def test_graph_resume_rejects_other_active_task_in_same_workspace(tmp_path):
    store = TaskStore(tmp_path)
    first = store.create("build_graph", {"workspace": "library"}, {})
    first.update(state="failed")
    store.save(first)
    store.create("build_graph", {"workspace": "library"}, {}, dedupe_key="build_graph:library")
    with pytest.raises(ValueError, match="已有建图任务"):
        store.resume(first["id"])
    assert store.load(first["id"])["state"] == "failed"


def test_graph_create_waits_for_cancelling_runner_to_stop(tmp_path):
    store = TaskStore(tmp_path)
    task = store.create("build_graph", {"workspace": "library"}, {}, dedupe_key="build_graph:library")
    task.update(state="running", cancelRequested=True)
    store.save(task)
    with pytest.raises(ValueError, match="已有建图任务"):
        store.create("build_graph", {"workspace": "library"}, {}, dedupe_key="build_graph:library")


def test_web_task_routes_are_scoped_to_the_request_owner(tmp_path, monkeypatch):
    from fastapi import HTTPException

    store = TaskStore(tmp_path)
    monkeypatch.setattr(web, "task_store", store)
    alice_task = store.create("test", {}, {}, owner="alice")
    store.create("test", {}, {}, owner="bob")
    token = web._request_user.set("alice")
    try:
        assert [item["id"] for item in web.tasks()] == [alice_task["id"]]
        assert web.task(alice_task["id"])["owner"] == "alice"
    finally:
        web._request_user.reset(token)

    token = web._request_user.set("bob")
    try:
        assert len(web.tasks()) == 1
        for operation in (
            lambda: web.task(alice_task["id"]),
            lambda: web.task_events(alice_task["id"]),
            lambda: web.confirm_task(alice_task["id"], web.ConfirmRequest(token="bad")),
            lambda: web.resume_task(alice_task["id"]),
            lambda: web.cancel_task(alice_task["id"]),
        ):
            with pytest.raises(HTTPException) as error:
                operation()
            assert error.value.status_code == 404
        assert store.load(alice_task["id"])["state"] == "proposed"
    finally:
        web._request_user.reset(token)


def test_upload_reader_enforces_file_count_and_aggregate_size(monkeypatch):
    from starlette.datastructures import UploadFile as StarletteUploadFile
    from fastapi import HTTPException

    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 5)
    monkeypatch.setattr(web, "MAX_UPLOAD_FILES", 2)

    def upload(name, content):
        return StarletteUploadFile(filename=name, file=io.BytesIO(content))

    result = asyncio.run(web._read_uploads([upload("a.txt", b"123"), upload("b.txt", b"45")]))
    assert [data for _, data in result] == [b"123", b"45"]
    with pytest.raises(HTTPException) as error:
        asyncio.run(web._read_uploads([upload("a.txt", b"123"), upload("b.txt", b"456")]))
    assert error.value.status_code == 413
    with pytest.raises(HTTPException) as error:
        asyncio.run(web._read_uploads([upload("a", b""), upload("b", b""), upload("c", b"")]))
    assert error.value.status_code == 413


def test_graph_estimate_uses_size_limit_deduplicates_and_reuses_old_cache(tmp_path, monkeypatch):
    import hashlib
    from kgrag.web_jobs import graph_estimate, _extraction_batches

    workspace = _workspace(tmp_path)
    chunks = [{"text": "青海湖" * 1100 + str(i), "title": "地理"} for i in range(3)]
    chunks.append(chunks[0])
    (workspace / "index" / "chunks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in chunks), encoding="utf-8")
    monkeypatch.setattr("kgrag.web_jobs._llm_settings", lambda role: {"model": "paid-test"})
    monkeypatch.delenv("KG_LLM_INPUT_USD_PER_1M", raising=False)
    monkeypatch.delenv("KG_LLM_OUTPUT_USD_PER_1M", raising=False)
    estimate = graph_estimate(workspace)
    assert estimate["remoteCalls"] == len(_extraction_batches(chunks)) == 3
    assert estimate["estimatedCostUsd"] is None
    key = hashlib.sha1(f"e3|{chunks[0]['text']}".encode()).hexdigest()[:16]
    (workspace / "cache" / "extract.e3.jsonl").write_text(
        json.dumps({"k": key, "triples": []}) + "\n", encoding="utf-8")
    updated = graph_estimate(workspace)
    assert updated["cachedChunks"] == 2
    assert updated["remoteCalls"] == 2


def test_explicit_free_task_skips_confirmation_and_runs_automatically(tmp_path):
    store = TaskStore(tmp_path)
    completed = threading.Event()
    store.register("test", lambda task, progress: (completed.set() or {"ok": True}))
    task = store.create("test", {}, {"freeModel": True}, auto_run_free=True)

    assert task["state"] == "queued"
    assert "confirmationToken" not in task
    assert completed.wait(timeout=2)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and store.load(task["id"])["state"] != "completed":
        time.sleep(0.01)
    assert store.load(task["id"])["state"] == "completed"


def test_nonfree_task_keeps_explicit_confirmation(tmp_path):
    store = TaskStore(tmp_path)
    task = store.create("test", {}, {"freeModel": False}, auto_run_free=True)
    assert task["state"] == "proposed"
    assert task["confirmationToken"]


def test_zero_remote_call_task_skips_confirmation_even_with_paid_model_config(tmp_path):
    store = TaskStore(tmp_path)
    finished = threading.Event()
    store.register("test", lambda task, progress: (finished.set() or {"ok": True}))
    task = store.create("test", {}, {"freeModel": False, "remoteCalls": 0}, auto_run_free=True)

    assert task["state"] == "queued"
    assert "confirmationToken" not in task
    assert finished.wait(timeout=2)


def _workspace(root, name="data_user_test", source="user"):
    workspace = root / name
    for directory in ("corpus", "index", "cache"):
        (workspace / directory).mkdir(parents=True, exist_ok=True)
    (workspace / "workspace.json").write_text(
        json.dumps({"source": source, "label": name}), encoding="utf-8")
    chunk = {"chunk_id": "c1", "pid": "p1", "title": "Ada", "text": "Ada worked in London.", "offset": 0}
    paragraph = {"pid": "p1", "title": "Ada", "sentences": ["Ada worked in London."]}
    (workspace / "index" / "chunks.jsonl").write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    (workspace / "corpus" / "paragraphs.jsonl").write_text(json.dumps(paragraph) + "\n", encoding="utf-8")
    return workspace


def test_web_answer_index_loader_uses_sparse_chunks_without_downloading_embeddings(tmp_path, monkeypatch):
    import copy
    from kgrag.config import DEFAULT
    from kgrag.cli import _load

    workspace = _workspace(tmp_path)
    cfg = copy.deepcopy(DEFAULT)
    cfg.data_dir = str(workspace)

    def unexpected_dense_load(*args, **kwargs):
        raise AssertionError("sparse web answer must not initialize a vector model")

    monkeypatch.setattr("kgrag.cli.DenseIndex", unexpected_dense_load)
    chunks, ids, matrix, chunk_text, chunk_to_pid = _load(cfg, allow_sparse=True)

    assert ids == ["c1"]
    assert matrix is None
    assert chunks[0]["chunk_id"] == "c1"
    assert chunk_text["c1"] == "Ada worked in London."
    assert chunk_to_pid["c1"] == "p1"


def test_background_job_resolves_workspace_from_default_user_data_root(tmp_path, monkeypatch):
    app_root = tmp_path / "app"
    app_root.mkdir()
    user_workspace = _workspace(app_root / "data_user_kg", "musique-2-hop-demo")

    assert resolve_job_workspace(app_root, user_workspace.name) == user_workspace


def test_background_job_resolves_workspace_from_configured_user_data_root(tmp_path, monkeypatch):
    app_root = tmp_path / "app"
    custom_data_root = tmp_path / "persistent-data"
    app_root.mkdir()
    monkeypatch.setenv("KG_USER_DATA_ROOT", str(custom_data_root))
    user_workspace = _workspace(custom_data_root, "admin-test-library")

    assert resolve_job_workspace(app_root, user_workspace.name) == user_workspace


def test_background_job_workspace_resolver_rejects_parent_traversal(tmp_path):
    with pytest.raises(ValueError, match="invalid workspace"):
        resolve_job_workspace(tmp_path, "../outside")


def test_benchmark_graph_mutation_is_rejected_before_llm_creation(tmp_path):
    workspace = _workspace(tmp_path, "data_musique", source="benchmark")
    constructed = False

    def factory():
        nonlocal constructed
        constructed = True
        raise AssertionError("must not construct LLM")

    runner = make_graph_runner(tmp_path, llm_factory=factory)
    with pytest.raises(ValueError, match="read-only"):
        runner({"payload": {"workspace": workspace.name}}, lambda *args, **kwargs: None)
    assert constructed is False


def test_graph_runner_creates_version_usage_events_and_rollback(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    chunk_path = workspace / "index" / "chunks.jsonl"
    chunk = json.loads(chunk_path.read_text(encoding="utf-8"))
    chunk.pop("title")
    chunk_path.write_text(json.dumps(chunk) + "\n", encoding="utf-8")

    class FakeLLM:
        model = "fake-graph"
        calls = 1
        failed = 0
        in_tokens = 40
        out_tokens = 12
        cost = 0.001
        batch_ids = ["fake-batch"]
        last_request = {"status": "ok", "attempts": 1, "prompt_tokens": 40,
                        "completion_tokens": 12, "cost_usd": 0.001,
                        "generation_id": "fake-generation"}

        def complete_json(self, *args, **kwargs):
            assert "Ada" in args[0]
            passages = json.loads(args[0].split("资料 JSON:\n", 1)[1])
            return {"items": [{"id": row["id"], "triples": [
                ["Ada", "worked in", "London"]]} for row in passages]}

    def fake_build(chunks, paragraphs, extract, output, model, extract_version):
        graph = {"adjacency": {"q:ada": {"p:p1": 1.0}, "p:p1": {"q:ada": 1.0}},
                 "display": {"ada": "Ada"}, "relations": []}
        output.write_text(json.dumps(graph), encoding="utf-8")
        return {"nodes": 2, "edges": 1}

    monkeypatch.setattr("kgrag.graph.build.build", fake_build)
    events = []
    runner = make_graph_runner(tmp_path, llm_factory=FakeLLM)
    first = runner({"id": "1234567890-abcdef12", "payload": {"workspace": workspace.name}},
                   lambda event, **fields: events.append((event, fields)))
    assert first["usage"]["actualCostUsd"] == 0.001
    assert first["usage"]["batchIds"] == ["fake-batch"]
    assert first["usage"]["calls"] == 1
    assert first["model"] == "fake-graph"
    assert first["usage"]["tokenUsageStatus"] == "complete"
    usage_snapshot = workspace / "cache" / "graph_tasks" / "1234567890-abcdef12.usage.json"
    snapshot = json.loads(usage_snapshot.read_text(encoding="utf-8"))
    assert snapshot["usage"]["calls"] == 1
    assert snapshot["completedChunks"] == 1
    assert any(fields.get("usage", {}).get("calls") == 1 for _, fields in events)
    assert (workspace / "index" / "graph.json").exists()
    assert any(event == "graph_activated" for event, _ in events)

    # A second immutable version permits meaningful diff and rollback checks.
    second_dir = workspace / "versions" / "manual-v2"
    second_dir.mkdir()
    (second_dir / "graph.json").write_text(json.dumps({
        "adjacency": {"q:ada": {"p:p1": 1}, "p:p1": {"q:ada": 1, "q:london": 1}, "q:london": {"p:p1": 1}}}),
        encoding="utf-8")
    (second_dir / "manifest.json").write_text(json.dumps({"id": "manual-v2"}), encoding="utf-8")
    assert diff_versions(workspace, first["id"], "manual-v2")["nodesAdded"] == 1
    rolled = rollback_version(workspace, first["id"])
    assert rolled["active"] is True
    assert any(version["id"] == "manual-v2" for version in list_versions(workspace))


def test_graph_runner_does_not_activate_if_corpus_changes_during_build(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)

    class FakeLLM:
        model = "fake-graph"
        calls = 0
        failed = 0
        in_tokens = 0
        out_tokens = 0
        cost = 0.0
        batch_ids = []

        def complete_json(self, *args, **kwargs):
            passages = json.loads(args[0].split("资料 JSON:\n", 1)[1])
            return {"items": [{"id": row["id"], "triples": []} for row in passages]}

    def fake_build(chunks, paragraphs, extract, output, model, extract_version):
        output.write_text(json.dumps({"adjacency": {}}), encoding="utf-8")
        with Path(paragraphs).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": "p2", "title": "New", "sentences": ["New fact."]}) + "\n")
        return {"nodes": 0, "edges": 0}

    from pathlib import Path
    monkeypatch.setattr("kgrag.graph.build.build", fake_build)
    runner = make_graph_runner(tmp_path, llm_factory=FakeLLM)

    with pytest.raises(RuntimeError, match="workspace documents changed"):
        runner({"id": "1234567890-abcdef12", "payload": {"workspace": workspace.name}},
               lambda *args, **kwargs: None)

    assert not (workspace / "index" / "graph.json").exists()
    metadata = json.loads((workspace / "workspace.json").read_text(encoding="utf-8"))
    assert metadata["graphStale"] is True


def test_graph_runner_preserves_usage_snapshot_when_receipts_are_missing(tmp_path, monkeypatch):
    import hashlib

    workspace = _workspace(tmp_path)
    chunk = json.loads((workspace / "index" / "chunks.jsonl").read_text(encoding="utf-8"))
    chunk_key = hashlib.sha1(f"e3|{chunk['text']}".encode()).hexdigest()[:16]
    (workspace / "cache" / "extract.e3.jsonl").write_text(
        json.dumps({"k": chunk_key, "triples": [["Ada", "worked in", "London"]]}) + "\n",
        encoding="utf-8")
    task_id = "1234567890-abcdef12"
    usage_path = workspace / "cache" / "graph_tasks" / f"{task_id}.usage.json"
    usage_path.parent.mkdir(parents=True)
    old_usage = {
        "calls": 3, "failed": 0, "inputTokens": None, "outputTokens": None,
        "reportedInputTokens": 0, "reportedOutputTokens": 0, "tokenUsageCalls": 0,
        "tokenUsageStatus": "unavailable", "actualCostUsd": None,
        "reportedCostUsd": 0.0, "costUsageCalls": 0, "costUsageStatus": "unavailable",
        "batchIds": [],
    }
    usage_path.write_text(json.dumps({
        "plannedKeys": [chunk_key], "completedChunks": 1, "totalChunks": 1,
        "cachedChunksAtStart": 0, "usage": old_usage,
    }), encoding="utf-8")

    class FakeLLM:
        model = "fake-graph"
        calls = 0
        failed = 0
        in_tokens = 0
        out_tokens = 0
        cost = 0.0
        batch_ids = []

    def fake_build(chunks, paragraphs, extract, output, model, extract_version):
        output.write_text(json.dumps({"adjacency": {}, "display": {}, "relations": []}),
                          encoding="utf-8")
        return {"nodes": 0, "edges": 0}

    monkeypatch.setattr("kgrag.graph.build.build", fake_build)
    runner = make_graph_runner(tmp_path, llm_factory=FakeLLM)
    result = runner({"id": task_id, "payload": {"workspace": workspace.name}},
                    lambda *args, **kwargs: None)

    assert result["usage"]["calls"] == 3
    assert result["usage"]["actualCostUsd"] is None
    assert result["usage"]["costUsageStatus"] == "unavailable"


def test_usage_snapshot_merges_restart_counters_without_reporting_missing_usage_as_zero():
    from kgrag.web_jobs import _merge_usage

    before = {
        "calls": 12, "failed": 0, "inputTokens": None, "outputTokens": None,
        "reportedInputTokens": 0, "reportedOutputTokens": 0, "tokenUsageCalls": 0,
        "tokenUsageStatus": "unavailable", "actualCostUsd": None,
        "reportedCostUsd": 0.0, "costUsageCalls": 0, "costUsageStatus": "unavailable",
        "batchIds": [],
    }
    after = {
        "calls": 2, "failed": 0, "inputTokens": 100, "outputTokens": 40,
        "reportedInputTokens": 100, "reportedOutputTokens": 40, "tokenUsageCalls": 2,
        "tokenUsageStatus": "complete", "actualCostUsd": 0.0,
        "reportedCostUsd": 0.0, "costUsageCalls": 2, "costUsageStatus": "complete",
        "batchIds": [],
    }

    merged = _merge_usage(before, after)
    assert merged["calls"] == 14
    assert merged["tokenUsageCalls"] == 2
    assert merged["inputTokens"] is None
    assert merged["outputTokens"] is None
    assert merged["tokenUsageStatus"] == "partial"
    assert merged["actualCostUsd"] is None
    assert merged["costUsageStatus"] == "partial"


def test_answer_runner_returns_answer_citations_trace_usage_and_events(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    (workspace / "corpus" / "paragraphs.jsonl").write_text(
        json.dumps({"pid": "p1", "title": "Ada", "source": "ada-notes.md",
                    "sentences": ["Ada worked in London."]}) + "\n", encoding="utf-8")
    planner_llm = SimpleNamespace(model="fake-planner", calls=2, failed=0, in_tokens=30,
                                  out_tokens=8, cost=0.0002, batch_ids=[])

    class FakePipe:
        _last_plan_trace_by_config = {"ircot": [{"round": 1, "query": "Ada workplace"}]}
        _ircot_by_style = {"ircot": SimpleNamespace(llm=planner_llm)}

        def candidates(self, question, want):
            return {"ircot": ["c1"]}

    monkeypatch.setattr("kgrag.cli._load", lambda cfg, **kwargs: (
        [{"chunk_id": "c1", "pid": "p1", "title": "Ada", "text": "Ada worked in London.", "offset": 0}],
        ["c1"], None, {"c1": "Ada worked in London."}, {"c1": "p1"}))
    monkeypatch.setattr("kgrag.cli._paths", lambda cfg: {"paragraphs": workspace / "corpus" / "paragraphs.jsonl"})
    monkeypatch.setattr("kgrag.cli._make_pipeline", lambda *args, **kwargs: FakePipe())

    class FakeReaderLLM:
        model = "fake-reader"
        calls = 2
        failed = 0
        in_tokens = 50
        out_tokens = 10
        cost = 0.0003
        batch_ids = ["reader-batch"]

        def complete(self, prompt, **kwargs):
            if prompt.startswith("Passages:"):
                return "[1] Ada worked in London."
            return "London"

    events = []
    runner = make_answer_runner(tmp_path, reader_factory=FakeReaderLLM)
    result = runner({"payload": {"workspace": workspace.name, "question": "Where did Ada work?"}},
                    lambda event, **fields: events.append((event, fields)))
    assert result["answer"] == "London"
    assert result["answerOrigin"] == "model"
    assert result["citations"][0]["pid"] == "p1"
    assert result["citations"][0]["source"] == "ada-notes.md"
    assert result["plannerTrace"][0]["query"] == "Ada workplace"
    assert result["usage"]["planner"]["calls"] == 2
    assert result["usage"]["reader"]["batchIds"] == ["reader-batch"]
    assert [event for event, _ in events] == ["planning_started", "retrieval_complete", "reader_started"]


def test_answer_runner_uses_graph_assisted_ircot_when_graph_is_available(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    (workspace / "index" / "graph.json").write_text(json.dumps({"adjacency": {}}), encoding="utf-8")
    # A dense artifact makes this the explicit dense-capable IRCoT-graph path;
    # sparse production has its own PPR regression below.
    (workspace / "index" / "dense.npz").touch()
    metadata = json.loads((workspace / "workspace.json").read_text(encoding="utf-8"))
    metadata["graphVersion"] = "v1"
    (workspace / "workspace.json").write_text(json.dumps(metadata), encoding="utf-8")
    planner_llm = SimpleNamespace(model="fake-planner", calls=1, failed=0, in_tokens=10,
                                  out_tokens=4, cost=0.0, batch_ids=[])
    seen = {}

    class FakePipe:
        _last_plan_trace_by_config = {"ircot_graph": [{"round": 1, "query": "Ada"}]}
        _last_graph_round_trace = [{"round": 1, "textPids": ["p1"],
                                    "graphCandidatePids": ["p2"], "graphAddedPids": ["p2"]}]
        _ircot_by_style = {"ircot": SimpleNamespace(llm=planner_llm)}

        def candidates(self, question, want):
            seen["want"] = want
            return {"ircot_graph": ["c1"]}

    monkeypatch.setattr("kgrag.cli._load", lambda cfg, **kwargs: (
        [{"chunk_id": "c1", "pid": "p1", "title": "Ada", "text": "Ada worked in London.", "offset": 0}],
        ["c1"], None, {"c1": "Ada worked in London."}, {"c1": "p1"}))
    monkeypatch.setattr("kgrag.cli._paths", lambda cfg: {"paragraphs": workspace / "corpus" / "paragraphs.jsonl"})
    monkeypatch.setattr("kgrag.cli._make_pipeline", lambda *args, **kwargs: FakePipe())

    class FakeReaderLLM:
        model = "fake-reader"
        calls = 1
        failed = 0
        in_tokens = 10
        out_tokens = 2
        cost = 0.0
        batch_ids = []

        def complete(self, prompt, **kwargs):
            return "[1] Ada worked in London." if prompt.startswith("Passages:") else "London"

    runner = make_answer_runner(tmp_path, reader_factory=FakeReaderLLM)
    result = runner({"payload": {"workspace": workspace.name, "question": "Where did Ada work?"}},
                    lambda *args, **kwargs: None)

    assert seen["want"] == {"ircot_graph"}
    assert result["graphRetrieval"]["enabled"] is True
    assert result["graphRetrieval"]["graphVersion"] == "v1"
    assert result["graphRetrieval"]["rounds"][0]["graphAddedPids"] == ["p2"]


def test_uploaded_documents_build_graph_and_answer_through_graph_retrieval(tmp_path, monkeypatch):
    from kgrag.web import create_user_workspace

    monkeypatch.setattr("kgrag.web.USER_DATA_ROOT", tmp_path)
    monkeypatch.setenv("KG_WEB_DISABLE_DENSE", "1")
    created = create_user_workspace(WorkspaceCreateRequest(
        name="Ada collaboration",
        documents=[UploadDocument(
            name="research.md",
            text=("# Ada\nAda worked with Grace Hopper.\n\n"
                  "# Grace Hopper\nGrace Hopper's residence was New York City."),
        )],
    ))
    workspace = tmp_path / created["id"]

    class FakeExtractorLLM:
        model = "fake-extractor"
        calls = 0
        failed = 0
        in_tokens = 0
        out_tokens = 0
        cost = 0.0
        batch_ids = []
        last_request = {"status": "ok", "attempts": 1, "prompt_tokens": 0,
                        "completion_tokens": 0, "cost_usd": 0.0}

        def complete_json(self, prompt, **kwargs):
            passages = json.loads(prompt.split("资料 JSON:\n", 1)[1])
            items = []
            for row in passages:
                text = row["text"]
                triples = []
                if "Ada worked with Grace Hopper" in text:
                    triples = [["Ada", "worked with", "Grace Hopper"]]
                elif "residence was New York City" in text:
                    triples = [["Grace Hopper", "residence", "New York City"]]
                items.append({"id": row["id"], "triples": triples})
            self.calls += 1
            return {"items": items}

    manifest = make_graph_runner(tmp_path, llm_factory=FakeExtractorLLM)(
        {"id": "integration-graph", "payload": {"workspace": created["id"]}},
        lambda *args, **kwargs: None,
    )
    assert manifest["stats"]["labelled_triples"] == 2
    assert json.loads((workspace / "index" / "graph.json").read_text(encoding="utf-8"))["relations"]

    class FakePlannerLLM:
        model = "fake-planner"
        calls = 0
        failed = 0
        in_tokens = 0
        out_tokens = 0
        cost = 0.0
        batch_ids = []

        def complete(self, prompt, **kwargs):
            self.calls += 1
            return "DONE"

    class FakeReaderLLM:
        model = "fake-reader"
        calls = 0
        failed = 0
        in_tokens = 0
        out_tokens = 0
        cost = 0.0
        batch_ids = []

        def complete(self, prompt, **kwargs):
            self.calls += 1
            return ("[1] Grace Hopper's residence was New York City."
                    if prompt.startswith("Passages:") else "New York City")

    result = make_answer_runner(
        tmp_path, planner_factory=FakePlannerLLM, reader_factory=FakeReaderLLM,
    )({"payload": {"workspace": created["id"],
                   "question": "What is the residence of Ada's collaborator?",
                   "retrievalStrategy": "ircot_graph"}}, lambda *args, **kwargs: None)

    assert result["answer"] == "New York City"
    assert result["graphRetrieval"]["enabled"] is True
    assert result["graphRetrieval"]["graphVersion"] == manifest["id"]
    assert result["graphRetrieval"]["rounds"]
    assert result["graphRetrieval"]["strategy"] == "ppr_dual_fill"
    assert "u001-p0002" in [citation["pid"] for citation in result["citations"]]
    assert result["graphRetrieval"]["rounds"][0]["mode"] == "bm25_ppr_dual_fill"
    assert result["graphRetrieval"]["rounds"][0]["graphCandidatePids"]


def test_appending_documents_marks_existing_graph_stale(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    (workspace / "index" / "graph.json").write_text(json.dumps({"adjacency": {}}), encoding="utf-8")
    monkeypatch.setattr("kgrag.web._rebuild_local_indexes", lambda root: None)

    result = web.append_documents(workspace, [UploadDocument(name="new.md", text="New facts here.")])

    assert result["hasGraph"] is False
    assert result["graphStale"] is True
    assert json.loads((workspace / "index" / "graph.json").read_text(encoding="utf-8")) == {"adjacency": {}}
