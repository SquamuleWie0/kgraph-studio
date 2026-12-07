"""L2/L3 graph layer: extraction -> disambiguation -> phrase graph -> PPR.

Status: PPR and pruning are implemented and tested; the extractor needs an LLM
endpoint (see extract.py for the interface contract).
"""

from .ppr import personalize, prune  # noqa: F401
