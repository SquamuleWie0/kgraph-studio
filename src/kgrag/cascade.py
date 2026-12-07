"""Planner styles and input budgets for refusal-triggered IRCoT retries."""
from copy import copy, deepcopy


def stages(size=240, adaptive=False):
    if adaptive and size != 240:
        raise ValueError("adaptive expansion starts with 240-character snippets")
    for budget in ((size, 480) if adaptive else (size,)):
        for style in ("v3", "v4", "v1"):
            yield budget, style


def with_budget(pipe, size):
    """Share immutable indexes, isolate planner instances and snippet settings."""
    result = copy(pipe)
    result.cfg = deepcopy(pipe.cfg)
    result.cfg.retrieval.ircot_snippet_chars = size
    result._ircot_by_style = {}
    return result
