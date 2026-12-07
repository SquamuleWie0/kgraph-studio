"""The two-stage reader and its fallback arm, without any network calls.

The quality claim (`tsfb` >= both single arms) is measured by `kgr answer`; what
is pinned here is the dispatch, because the fallback is only a free lunch if it
really is "ts when it commits, v3 when it refuses" — a wrong condition would
either drop the gain or, worse, pay for three calls and return a ts refusal.
"""

from __future__ import annotations

from pathlib import Path

from kgrag.reader import Reader, _clean_evidence


class _StubLLM:
    """Answers by matching a marker inside the prompt; records what it was asked."""

    model = "stub"

    def __init__(self, locate: str, extract: str, single: str):
        self.locate, self.extract, self.single = locate, extract, single
        self.prompts: list[str] = []

    def complete(self, prompt: str, system: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 512, json_out: bool = False) -> str:
        self.prompts.append(prompt)
        if "Find the passages that state" in prompt:
            return self.locate
        if prompt.startswith("Evidence:"):
            return self.extract
        return self.single


def _reader(tmp_path: Path, llm: _StubLLM, style: str) -> Reader:
    return Reader(llm=llm, cache_path=tmp_path / "reader.jsonl", style=style)


def test_ts_commits_from_its_own_quotes(tmp_path):
    llm = _StubLLM(locate="[2] The castle was built by the Playter family.",
                   extract="Casa Loma", single="SHOULD-NOT-BE-USED")
    r = _reader(tmp_path, llm, "ts")
    assert r.get("q", "ctx") == "Casa Loma"
    # exactly two calls: locate + extract. No full-context call in the ts arm.
    assert len(llm.prompts) == 2
    assert r.quotes_for("q", "ctx").startswith("[2]")


def test_ts_refusal_does_not_pay_for_extraction(tmp_path):
    llm = _StubLLM(locate="none", extract="SHOULD-NOT-BE-USED", single="SHOULD-NOT-BE-USED")
    r = _reader(tmp_path, llm, "ts")
    # the locating stage already said the passages are off-topic: asking stage 2
    # would only invite it to answer from nothing
    assert r.get("q", "ctx") == "unanswerable"
    assert len(llm.prompts) == 1


def test_tsfb_falls_back_only_on_a_refusal(tmp_path):
    # commits -> ts answer, no third call
    llm = _StubLLM(locate="[1] quote", extract="Casa Loma", single="v3-answer")
    r = _reader(tmp_path, llm, "tsfb")
    assert r.get("q", "ctx") == "Casa Loma"
    assert len(llm.prompts) == 2

    # refuses -> the full-context single-stage answer is used instead
    llm2 = _StubLLM(locate="[1] quote", extract="unanswerable", single="v3-answer")
    r2 = _reader(tmp_path / "b", llm2, "tsfb")
    assert r2.get("q", "ctx") == "v3-answer"
    assert len(llm2.prompts) == 3
    # the third call must be the v3 body, not v1: v3 is the arm whose answers the
    # 399-question measurement actually compared against
    assert "END of the chain" in llm2.prompts[2]


def test_tsfb_shares_the_single_stage_cache(tmp_path):
    # a tsfb run must be able to reuse a v3 run's answers, otherwise every arm
    # pays twice for the same (question, context)
    llm = _StubLLM(locate="[1] quote", extract="unanswerable", single="v3-answer")
    r = _reader(tmp_path, llm, "tsfb")
    first = r.get("q", "ctx")
    r2 = _reader(tmp_path, llm, "v3")
    assert r2.get("q", "ctx") == first == "v3-answer"
    assert len(llm.prompts) == 3          # the second reader was served from cache


def test_output_budget_is_part_of_the_cache_key():
    # deepseek-v4-pro at 160 tokens spent the whole budget on hidden reasoning
    # tokens and returned "". Those empty answers were cached under the same key
    # as the 800-token run that followed, so the re-run finished in 19 seconds
    # with an EM of exactly 0.000 on 399 questions. The budget has to be in the
    # key; the default 40 must keep the historical key so old caches still hit.
    from kgrag.reader import Reader

    assert Reader._key("q", "c", "m", "v3", 800) != Reader._key("q", "c", "m", "v3", 40)
    assert Reader._key("q", "c", "m", "v3") == Reader._key("q", "c", "m", "v3", 40)


class _SequenceLLM:
    model = "sequence"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = 0

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=512,
                 json_out=False):
        self.calls += 1
        return next(self.replies)


def test_empty_reader_response_retries_without_caching(tmp_path):
    llm = _SequenceLLM(["", "  ", "correct answer"])
    r = Reader(llm=llm, cache_path=tmp_path / "reader.jsonl", style="v3")
    assert r.get("q", "ctx") == "correct answer"
    assert llm.calls == 3
    assert r.failed == 0
    assert len(r.cache) == 1


def test_reader_question_telemetry_marks_legacy_cache_as_unmeasured(tmp_path):
    r = Reader(llm=_SequenceLLM([]), cache_path=tmp_path / "reader.jsonl",
               style="tsfb", max_tokens=2048)
    assert r.telemetry_for("q", "ctx", "answer") == {
        "locate": {"measurement_status": "missing_historical_usage"},
    }


def test_reader_telemetry_sums_stage_metadata(tmp_path):
    r = Reader(llm=_SequenceLLM([]), cache_path=tmp_path / "reader.jsonl",
               style="tsfb", max_tokens=2048)
    key = r._key("q", "ctx", r.llm.model, "ts1", 2048)
    r.cache[key] = "[1] quote"
    r.request_metadata[key] = {"measurement_status": "exact_provider_usage",
                               "prompt_tokens": 20, "completion_tokens": 5,
                               "cost_usd": 0.001, "duration_ms": 30}
    telemetry = r.telemetry_for("q", "ctx", "answer")
    assert telemetry["locate"]["prompt_tokens"] == 20
    assert telemetry["extract"]["measurement_status"] == "missing_historical_usage"


def test_persisted_empty_cache_entry_is_ignored(tmp_path):
    path = tmp_path / "reader.jsonl"
    key = Reader._key("q", "ctx", "sequence", "v3", 40)
    path.write_text('{"k":"' + key + '","a":""}\n', encoding="utf-8")
    llm = _SequenceLLM(["recovered answer"])
    r = Reader(llm=llm, cache_path=path, style="v3")
    assert r.get("q", "ctx") == "recovered answer"
    assert llm.calls == 1


def test_repeated_empty_reader_response_fails_and_is_not_cached(tmp_path):
    llm = _SequenceLLM(["", "", ""])
    r = Reader(llm=llm, cache_path=tmp_path / "reader.jsonl", style="v3")
    assert r.get("q", "ctx") == ""
    assert llm.calls == r.EMPTY_RESPONSE_ATTEMPTS
    assert r.failed == 1
    assert not r.cache
    assert not r.path.exists()


class _BatchStub:
    model = "batch-stub:batch"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.stages = []
        self.calls = self.failed = 0
        self.errors = {}

    def complete_many(self, specs):
        self.stages.append(specs)
        out = next(self.replies)
        assert len(out) == len(specs)
        self.calls += sum(bool(x) for x in out)
        self.failed += sum(not x for x in out)
        return out


def test_batch_stages_dedupe_refuse_and_resume(tmp_path):
    llm = _BatchStub([["[1] evidence", "none", "[2] evidence"],
                      ["A", "unanswerable"], ["B", "C"]])
    items = [("q1", "ctx1"), ("q2", "ctx2"), ("q3", "ctx3"), ("q1", "ctx1")]
    r = Reader(llm=llm, cache_path=tmp_path / "r.jsonl", style="tsfb")
    assert r.run(items) == ["A", "B", "C", "A"]
    assert [len(s) for s in llm.stages] == [3, 2, 2]
    assert all("END of the chain" in s["prompt"] for s in llm.stages[-1])
    again = Reader(llm=_BatchStub([]), cache_path=r.path, style="tsfb")
    assert again.run(items) == ["A", "B", "C", "A"]


def test_failed_locate_does_not_become_refusal_or_fallback(tmp_path):
    llm = _BatchStub([["", "none"], ["fallback"]])
    r = Reader(llm=llm, cache_path=tmp_path / "r.jsonl", style="tsfb")
    assert r.run([("failed", "ctx"), ("refused", "ctx")]) == ["", "fallback"]
    assert r.failed == 1
    assert len(llm.stages[-1]) == 1


def test_batch_ts_does_not_fallback(tmp_path):
    r = Reader(llm=_BatchStub([["none"]]), cache_path=tmp_path / "r.jsonl", style="ts")
    assert r.run([("q", "ctx")]) == ["unanswerable"]


def test_evidence_cleaner_accepts_json_and_rejects_prose():
    assert _clean_evidence(
        '```json\n{"triples":[["Alpha","parent","Beta"]]}\n```'
    ) == '[["Alpha", "parent", "Beta"]]'
    assert _clean_evidence("Alpha is the parent of Beta") == ""


def test_batch_evidence_generation_is_cached_and_structured(tmp_path):
    llm = _BatchStub([['{"triples":[["Alpha","parent","Beta"]]}']])
    reader = Reader(llm=llm, cache_path=tmp_path / "r.jsonl", style="tsfb")

    assert reader.predict_evidence([
        ("Who is the parent?", "[1] Alpha is the parent of Beta.", "Alpha")
    ]) == [[["Alpha", "parent", "Beta"]]]
    assert len(llm.stages) == 1
    assert llm.stages[0][0]["max_tokens"] == 2048
    assert "country of citizenship" in llm.stages[0][0]["prompt"]

    resumed = Reader(llm=_BatchStub([]), cache_path=reader.path, style="tsfb")
    assert resumed.predict_evidence([
        ("Who is the parent?", "[1] Alpha is the parent of Beta.", "Alpha")
    ]) == [[["Alpha", "parent", "Beta"]]]


def test_evidence_prompt_revision_does_not_reuse_old_relation_format(tmp_path):
    question = "Who is the parent?"
    quotes = "[1] Alpha is the parent of Beta."
    answer = "Alpha"
    context = f"{quotes}\nANSWER: {answer}"
    path = tmp_path / "r.jsonl"
    llm = _BatchStub([])
    key = Reader._key(question, context, llm.model, "evidence1", 800)
    path.write_text(
        __import__("json").dumps({"k": key, "a": '[["Alpha","parent","Beta"]]'}) + "\n",
        encoding="utf-8",
    )
    reader = Reader(llm=_BatchStub([
        ['{"triples":[["Alpha","father","Beta"]]}']
    ]), cache_path=path, max_tokens=2048, style="tsfb")

    assert reader.predict_evidence([(question, quotes, answer)]) == [
        [["Alpha", "father", "Beta"]]
    ]
    assert reader.llm.stages


def test_invalid_batch_evidence_fails_instead_of_becoming_empty_metric(tmp_path):
    import pytest

    reader = Reader(
        llm=_BatchStub([["not JSON"]]),
        cache_path=tmp_path / "r.jsonl",
        style="tsfb",
    )

    with pytest.raises(RuntimeError, match="invalid or missing evidence"):
        reader.predict_evidence([("q", "[1] quote", "answer")])
    assert reader.failed == 1
    assert not reader.cache


def test_chain_abstention_ties_and_errors():
    import pytest
    from kgrag.reader import select_chain
    arms = {"v3": "Alpha", "v4": "The Nile", "v1": "Nile"}
    assert select_chain(arms) == "v3"
    assert select_chain(arms, vote=True) == "v4"
    arms["v3"] = "unanswerable"
    arms["v1"] = "Amazon"
    assert select_chain(arms, vote=True) == "v4"
    assert select_chain(dict.fromkeys(arms, "unanswerable"), vote=True) == "v3"
    with pytest.raises(ValueError):
        select_chain({"v3": "", "v4": "Nile"}, vote=True)
