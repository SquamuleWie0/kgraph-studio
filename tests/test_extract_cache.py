"""Cache-version isolation for the extractor and the graph builder.

The e1->e2 prompt change silently produced an empty graph before: build.py
hard-coded the "e1" prefix while the extractor used module-level VERSION, so
every lookup missed, every chunk fell back to [], and the build still wrote a
9k-node graph with zero triples.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kgrag.graph.build import build
from kgrag.graph.extract import Extractor


class _NoLLM:
    """Fails loudly if extraction ever tries to call out."""

    model = "test"
    cost_note = ""

    def complete_json(self, *a, **k):  # pragma: no cover - guard only
        raise AssertionError("build() must not make LLM calls")


def _key(version: str, text: str) -> str:
    return hashlib.sha1(f"{version}|{text}".encode()).hexdigest()[:16]


def _corpus(tmp_path: Path, texts: list[str]) -> tuple[Path, Path]:
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(
        "\n".join(json.dumps({"chunk_id": f"p_{i}#0", "pid": f"p_{i}", "text": t})
                  for i, t in enumerate(texts)),
        encoding="utf-8")
    paras = tmp_path / "paragraphs.jsonl"
    paras.write_text(
        "\n".join(json.dumps({"pid": f"p_{i}", "title": f"t{i}"}) for i in range(len(texts))),
        encoding="utf-8")
    return chunks, paras


def test_versions_use_different_keys(tmp_path: Path) -> None:
    e1 = Extractor(llm=_NoLLM(), cache_path=tmp_path / "x.jsonl", version="e1")
    e2 = Extractor(llm=_NoLLM(), cache_path=tmp_path / "x.jsonl", version="e2")
    assert e1._key("abc") != e2._key("abc")
    assert e1._key("abc") == _key("e1", "abc")


def test_default_cache_path_is_per_version(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    e2 = Extractor(llm=_NoLLM(), version="e2")
    assert e2.cache_path.name == "extract.e2.jsonl"


def test_unknown_version_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Extractor(llm=_NoLLM(), cache_path=tmp_path / "x.jsonl", version="e9")


def test_extractor_preserves_provider_failure_category(tmp_path: Path) -> None:
    from kgrag.llm import LLMError

    class _FailingLLM:
        model = "test"
        last_request = {"error_categories": ["HTTP_429", "HTTP_429"], "final_error": "HTTP_429"}
        calls = 0

        def complete_json(self, *args, **kwargs):
            self.calls += 1
            raise LLMError("request failed")

    llm = _FailingLLM()
    cache_path = tmp_path / "failed.jsonl"
    extractor = Extractor(llm=llm, cache_path=cache_path, version="e2")
    chunk = {"title": "Test", "text": "The Alpha River runs near Delta."}
    extractor.get(chunk)

    assert extractor.failed == 1
    assert extractor.error_summary() == {"HTTP_429": 2}
    assert not cache_path.exists()
    Extractor(llm=llm, cache_path=cache_path, version="e2").get(chunk)
    assert llm.calls == 2
    assert not cache_path.exists()


def test_valid_empty_extraction_is_cached(tmp_path: Path) -> None:
    class _EmptyLLM:
        model = "test"
        last_request = {}

        def complete_json(self, *args, **kwargs):
            return {"triples": []}

    extractor = Extractor(llm=_EmptyLLM(), cache_path=tmp_path / "empty.jsonl", version="e2")
    assert extractor.get({"title": "Test", "text": "Nothing named here."}) == []
    assert (tmp_path / "empty.jsonl").read_text(encoding="utf-8").strip()


def test_e3_keeps_chinese_entities_and_graph_normalization(tmp_path: Path, monkeypatch) -> None:
    from kgrag.graph.build import build, norm_phrase

    class _ChineseLLM:
        model = "test"
        last_request = {}

        def complete_json(self, prompt, **kwargs):
            assert "中文" in prompt or "青海湖" in prompt
            return {"triples": [["青海湖", "位于", "青海省"],
                                ["青海省", "包含", "青海湖"]]}

    text = "青海湖位于青海省东北部。"
    extractor = Extractor(llm=_ChineseLLM(), cache_path=tmp_path / "e3.jsonl", version="e3")
    triples = extractor.get({"title": "青海湖", "text": text})
    assert triples == [["青海湖", "位于", "青海省"], ["青海省", "包含", "青海湖"]]
    assert norm_phrase("青海湖") == "青海湖"
    assert norm_phrase("青海省") == "青海省"
    assert norm_phrase("Ａ青海湖") == "a青海湖"

    chunks, paragraphs = _corpus(tmp_path, [text])
    (tmp_path / "e3.jsonl").write_text(
        json.dumps({"k": _key("e3", text), "triples": triples}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    monkeypatch.setattr("kgrag.graph.build._synonym_edges", lambda *args, **kwargs: 0)
    stats = build(chunks, paragraphs, tmp_path / "e3.jsonl", tmp_path / "graph.json",
                  "unused", extract_version="e3")
    graph = json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))
    assert stats["labelled_triples"] == 2
    assert "q:青海湖" in graph["adjacency"]
    assert "青海省" in graph["display"]


def test_e4_batches_passages_and_caches_each_source_separately(tmp_path: Path) -> None:
    class _BatchLLM:
        model = "test"
        last_request = {"status": "ok", "prompt_tokens": 100, "completion_tokens": 20}
        calls = 0

        def complete_json(self, prompt, **kwargs):
            self.calls += 1
            passages = json.loads(prompt.split("资料 JSON:\n", 1)[1])
            return {"items": [{"id": row["id"], "triples": [[
                "青海湖", "位于", "青海省"]]} for row in passages]}

    llm = _BatchLLM()
    receipts = []
    chunks = [{"title": "青海湖", "text": "青海湖位于青海省。"},
              {"title": "青海省", "text": "青海省包含青海湖。"}]
    extractor = Extractor(llm=llm, cache_path=tmp_path / "e4.jsonl", version="e4",
                          usage_callback=lambda key, usage: receipts.append((key, usage)))

    first = extractor.get_many(chunks)
    second = extractor.get_many(chunks)

    assert llm.calls == 1
    assert len(first) == 2
    assert second == first
    assert len(receipts) == 1
    assert set(json.loads((tmp_path / "e4.jsonl").read_text().splitlines()[0])) == {"k", "triples"}


def test_e4_observes_cancellation_before_sending_batch(tmp_path: Path) -> None:
    from kgrag.web_tasks import TaskCancelled

    class _NeverCall:
        def complete_json(self, *args, **kwargs):  # pragma: no cover - guard only
            raise AssertionError("cancelled batch must not call the model")

    extractor = Extractor(llm=_NeverCall(), cache_path=tmp_path / "e4.jsonl", version="e4",
                          cancel_check=lambda: (_ for _ in ()).throw(TaskCancelled("cancelled")))
    with pytest.raises(TaskCancelled, match="cancelled"):
        extractor.get_many([{"title": "test", "text": "青海湖"}])


@pytest.mark.parametrize("response", [{}, {"items": None}, {"items": "invalid"}, []])
def test_e4_malformed_response_does_not_cache_success(tmp_path, response):
    class Model:
        def complete_json(self, *args, **kwargs):
            return response

    extractor = Extractor(llm=Model(), cache_path=tmp_path / "e4.jsonl", version="e4")
    assert extractor.get_many([{"text": "青海湖位于青海省。"}]) == {}
    assert extractor.failed == 1
    assert not extractor.cache


def test_e4_partial_response_preserves_success_and_retries_only_missing(tmp_path):
    class Model:
        sizes = []

        def complete_json(self, prompt, **kwargs):
            rows = json.loads(prompt.split("资料 JSON:\n", 1)[1])
            self.sizes.append(len(rows))
            return {"items": [{"id": rows[0]["id"], "triples": []}]}

    model = Model()
    path = tmp_path / "e4.jsonl"
    chunks = [{"text": "青海湖位于青海省。"}, {"text": "长江注入东海。"}]
    first = Extractor(llm=model, cache_path=path, version="e4")
    first.get_many(chunks)
    assert first.failed == 1
    assert len(first.cache) == 1
    second = Extractor(llm=model, cache_path=path, version="e4")
    assert len(second.get_many(chunks)) == 2
    assert model.sizes == [2, 1]


def test_build_rejects_mismatched_cache_version(tmp_path: Path) -> None:
    chunks, paras = _corpus(tmp_path, ["Alpha is in Beta.", "Beta is in Gamma."])
    cache = tmp_path / "extract.jsonl"
    cache.write_text("\n".join(
        json.dumps({"k": _key("e1", t), "triples": [["Alpha", "located in", "Beta"]]})
        for t in ["Alpha is in Beta.", "Beta is in Gamma."]), encoding="utf-8")

    with pytest.raises(ValueError, match="coverage"):
        build(chunks, paras, cache, tmp_path / "graph.json", "stub-model",
              extract_version="e2")


def test_build_accepts_matching_cache_version(tmp_path: Path, monkeypatch) -> None:
    chunks, paras = _corpus(tmp_path, ["Alpha is in Beta.", "Beta is in Gamma."])
    cache = tmp_path / "extract.jsonl"
    cache.write_text("\n".join(
        json.dumps({"k": _key("e2", t), "triples": [["Alpha", "located in", "Beta"]]})
        for t in ["Alpha is in Beta.", "Beta is in Gamma."]), encoding="utf-8")

    # Embedding is irrelevant here; stub it so the test needs no model download.
    monkeypatch.setattr("kgrag.graph.build._synonym_edges", lambda *a, **k: 0)
    stats = build(chunks, paras, cache, tmp_path / "graph.json", "stub-model",
                  extract_version="e2")
    assert stats["extract_version"] == "e2"
    assert stats["cache_hit_rate"] == 1.0
