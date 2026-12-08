"""CLI records a terminal event when an evaluation exits abnormally."""

from __future__ import annotations

import json

import kgrag.cli as cli


def test_run_ledger_records_keyboard_interrupt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    path = logs / "eval_test_123.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in [
        {"event": "run_started", "run_id": "test", "n_questions": 50},
        {"event": "question_complete", "index": 1, "qid": "q1"},
    ]) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_ACTIVE_PROGRESS_PATH", path)

    cli._record_unterminated_run(KeyboardInterrupt())

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "run_interrupted"
    assert events[-1]["n_completed"] == 1
    assert events[-1]["n_questions"] == 50


def test_run_ledger_does_not_append_duplicate_terminal_event(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    path = logs / "eval_test_123.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in [
        {"event": "run_started", "run_id": "test"},
        {"event": "run_finished", "n_completed": 1},
    ]) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_ACTIVE_PROGRESS_PATH", path)

    cli._record_unterminated_run(RuntimeError("failure"))

    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_candidate_trace_preserves_rank_and_pid_mapping():
    trace = cli._serialize_candidate_trace(
        {"ppr": ["chunk-b", "chunk-a"], "text": []},
        {"chunk-a": "pid-a", "chunk-b": "pid-b"},
    )

    assert trace == {
        "ppr": [
            {"rank": 1, "chunk_id": "chunk-b", "pid": "pid-b"},
            {"rank": 2, "chunk_id": "chunk-a", "pid": "pid-a"},
        ],
        "text": [],
    }
