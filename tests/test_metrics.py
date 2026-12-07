from kgrag.metrics import mrr, recall_at_k, recall_soft


def test_retrieval_cutoff_counts_unique_passages_not_chunks():
    ranked = ["a1", "a2", "b1", "c1"]
    chunk_to_pid = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}

    all_hit, soft = recall_at_k(ranked, chunk_to_pid, ["B", "C"], 2)
    assert all_hit == 0.0
    assert soft == 0.5
    assert recall_soft(ranked, chunk_to_pid, ["B", "C"], 2) == 0.5
    assert mrr(ranked, chunk_to_pid, ["B", "C"]) == 0.5


def test_retrieval_metrics_handle_missing_gold_and_empty_gold():
    ranked = ["a1"]
    chunk_to_pid = {"a1": "A"}
    assert recall_at_k(ranked, chunk_to_pid, ["Z"], 5) == (0.0, 0.0)
    assert recall_at_k(ranked, chunk_to_pid, [], 5) == (0.0, 0.0)
    assert mrr(ranked, chunk_to_pid, ["Z"]) == 0.0
