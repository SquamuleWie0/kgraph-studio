# Project shortcuts: commands from REPRODUCE.md.

DATA ?= data_musique
CONFIG ?= ircot
K ?= 15
READER ?= tsfb
SAMPLE ?= 399

.PHONY: help sync test lint eval answer ablation ci web web-build clean-venv

help:
	@echo "make sync       install deps into .venv"
	@echo "make test       run the test suite"
	@echo "make eval       retrieval-only baselines (no LLM)"
	@echo "make answer     end-to-end on \$$(DATA), 1000 questions"
	@echo "make quick      same but 399-question sample (cheap, optimistic ~0.03)"
	@echo "make ablation   rerun the headline ablation arms"
	@echo "make ci         bootstrap CI + McNemar over results/*.json"
	@echo "make web        build and run the two-console web application"
	@echo ""
	@echo "override: DATA=data K=10 READER=ts CONFIG=hybrid"

sync:
	uv sync

test:
	PYTHONPATH=src .venv/bin/python -m pytest tests/ -q

eval:
	./kgr eval --data-dir $(DATA) --configs hybrid,dense,bm25

answer:
	./kgr answer --data-dir $(DATA) --configs $(CONFIG) --ircot-prompt v3 \
	  --top-k $(K) --reader-prompt $(READER) --show 0

quick:
	./kgr answer --data-dir $(DATA) --configs $(CONFIG) --ircot-prompt v3 \
	  --top-k $(K) --reader-prompt $(READER) --sample $(SAMPLE) --show 0

ablation:
	@echo "--- without IRCoT ---"
	./kgr answer --data-dir $(DATA) --configs hybrid --top-k $(K) --reader-prompt $(READER) --show 0
	@echo "--- without refusal fallback ---"
	./kgr answer --data-dir $(DATA) --configs ircot --ircot-prompt v3 --top-k $(K) --reader-prompt ts --show 0
	@echo "--- top_k 10 ---"
	./kgr answer --data-dir $(DATA) --configs ircot --ircot-prompt v3 --top-k 10 --reader-prompt $(READER) --show 0

ci:
	.venv/bin/python tools/ci.py

web-build:
	cd web && npm install && npm run build

web: web-build
	./kgr web
