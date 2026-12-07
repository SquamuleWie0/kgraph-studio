from kgrag.data import _chunk_count


def test_chunk_count_matches_overlapping_split_boundaries():
    assert _chunk_count(0) == 1
    assert _chunk_count(400) == 1
    assert _chunk_count(401) == 2
    assert _chunk_count(736) == 2
    assert _chunk_count(737) == 3
