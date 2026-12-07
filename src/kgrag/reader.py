"""Reader: the only generation step in the pipeline.

Fixed prompt, temperature 0, cache keyed by (question, context). Rationale:

* **Fixed reader** — the experiment measures retrieval. If the reader changes
  between arms, a delta in EM can no longer be attributed to the graph. So the
  reader never sees the config name, only the context; every arm runs through
  exactly the same prompt.
* **Refuse rather than guess** — "unanswerable" is a legal answer. Without it
  the model papers over a missing hop with world knowledge, and a retrieval bug
  turns into a fake EM point.
* **Cache on the context hash, not the question** — the same question with a
  different context is a different measurement, so it must not hit the cache.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .context import render, render_extract, render_locate
from .llm import LLM
from .metrics import normalize_answer

SYSTEM = (
    "You are a reading-comprehension component inside a retrieval system. "
    "Use only the provided passages. Never use outside knowledge. "
    "Answer with the shortest exact span that answers the question."
)

LOCATE_SYSTEM = (
    "You are the evidence-locating component of a retrieval system. "
    "Copy quotes verbatim from the passages. Never paraphrase, never answer."
)

EXTRACT_SYSTEM = (
    "You are a reading-comprehension component inside a retrieval system. "
    "Use only the quoted evidence. Never use outside knowledge. "
    "Answer with the shortest exact span that answers the question."
)

EVIDENCE_SYSTEM = (
    "You extract structured evidence from quoted passages. "
    "Use only the quotes and output JSON only."
)

EVIDENCE_PROMPT = """Question: {question}
Predicted answer: {answer}

Quoted evidence:
{quotes}

Extract every factual triple in the quotes that supports or contradicts the answer,
including each separate date or comparison fact. Split a sentence that states both
a birth date and a death date into separate triples.

Use the subject and object wording from the quotes. For the relation, use the
closest exact label from this 2Wiki vocabulary and do not invent other labels:
director, date of birth, date of death, father, mother, publication date,
country of citizenship, place of birth, spouse, place of death, country of origin,
country, performer, composer, educated at, place of burial, employer, inception,
award received, child, sibling, cause of death, founded by, producer, publisher,
occupation, creator, has part, editor, presenter, student of, place of detention,
manufacturer, doctoral advisor.

Do not add facts absent from the quotes. Keep separate triples separate; do not
compress two dates or two relations into one triple.
Output JSON exactly as: {{"triples": [["subject", "relation", "object"], ...]}}
If the quotes do not support a factual triple, output: {{"triples": []}}"""


def select_chain(answers: dict[str, str], vote: bool = False) -> str:
    """Primary-first ties. Refusals abstain; transport failures invalidate the run."""
    if not answers or any(not a.strip() for a in answers.values()):
        raise ValueError("empty chain answer")
    valid = [(k, normalize_answer(v)) for k, v in answers.items() if v.strip().lower() != "unanswerable"]
    if not valid:
        return next(iter(answers))
    if not vote:
        return valid[0][0]
    counts = Counter(v for _, v in valid)
    return max(valid, key=lambda item: counts[item[1]])[0]


class Reader:
    EMPTY_RESPONSE_ATTEMPTS = 3

    def __init__(self, llm: LLM | None = None,
                 cache_path: Path | str = "data/cache/reader.jsonl",
                 max_tokens: int = 40, style: str = "v1"):
        self.llm = llm or LLM()
        # prompt variant: part of the cache key, otherwise a v2 run would be
        # served v1 answers for every cached (question, context) pair
        self.style = style
        self.max_tokens = max_tokens
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        self.request_metadata: dict[str, dict] = {}
        self._local = threading.local()
        # stage-1 quotes kept per final-answer key, so a two-stage run can be
        # inspected without re-paying for the calls ("which sentence did it
        # decide to trust" is the only way to debug a wrong extract)
        self.traces: dict[str, str] = {}
        self._lock = threading.Lock()
        self.failed = 0
        self.errors: dict[str, int] = {}
        self.calls = 0
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                answer = r.get("a", "")
                if not answer:
                    continue
                self.cache[r["k"]] = answer
                if r.get("m"):
                    self.request_metadata[r["k"]] = dict(r["m"])
                if r.get("q1"):
                    self.traces[r["k"]] = r["q1"]

    @staticmethod
    def _key(question: str, context: str, model: str, style: str = "v1",
             budget: int = 40) -> str:
        raw = f"{model}|{style}|{question.strip().lower()}|{context}"
        # A bigger output budget changes what a reasoning model can say: at 160
        # tokens deepseek-v4-pro spent the whole budget on hidden tokens and
        # returned "", and those empty answers were cached under the same key as
        # the 800-token run that followed, so the whole re-run came back as a
        # 19-second table of zeros. Only a non-default budget is added, so every
        # existing (default-40) cache entry keeps its key.
        if budget != 40:
            raw += f"|mt{budget}"
        return hashlib.sha1(raw.encode()).hexdigest()[:20]

    def get(self, question: str, context: str) -> str:
        if self.style in ("ts", "tsfb"):
            ans = self._two_stage(question, context)
            if self.style == "ts" or not ans:
                return ans
            # tsfb: the two-stage reader answers first, and only where it refuses
            # does v3 get a full-context look. Final refusal rate is 107/1000 on
            # 2Wiki and 314/1000 on MuSiQue (v3: 139 and 388). The invariant is
            # "never worse than ts" — a ts refusal scored 0 anyway — not "never
            # worse than v3": against v3 it trades, +76/-35 per 1000 on 2Wiki and
            # +46/-43 on HotpotQA, i.e. a wash there. Measured, not assumed (§P7).
            if ans.strip().lower() != "unanswerable":
                return ans
            return self._single(question, context, "v3")
        return self._single(question, context, self.style)

    def _single(self, question: str, context: str, style: str) -> str:
        k = self._key(question, context, self.llm.model, style, self.max_tokens)
        with self._lock:
            if k in self.cache:
                return self.cache[k]
        try:
            ans = self._complete_clean(
                render(context, question, style), SYSTEM, self.max_tokens, _clean)
        except Exception as exc:     # a dead call must not kill a 1000-question run
            # ...but it must not be silent either: 803 failed calls once produced
            # a plausible-looking EM of 0.250 that was simply the balance running
            # out. The caller checks `failed` before reporting anything.
            self._fail(exc)
            return ""
        self._store(k, ans, getattr(self._local, "last_stage_metadata", None))
        return ans

    def _complete_clean(self, prompt: str, system: str, max_tokens: int, cleaner) -> str:
        """Retry successful-but-empty responses; never cache them as answers."""
        calls = []
        for _ in range(self.EMPTY_RESPONSE_ATTEMPTS):
            raw = self.llm.complete(prompt, system=system, temperature=0.0,
                                    max_tokens=max_tokens)
            self.calls += 1
            calls.append(dict(getattr(self.llm, "last_request", {}) or {}))
            answer = cleaner(raw)
            if answer:
                self._local.last_stage_metadata = self._sum_request_metadata(calls)
                return answer
        self._local.last_stage_metadata = self._sum_request_metadata(calls)
        raise RuntimeError(
            f"empty reader response after {self.EMPTY_RESPONSE_ATTEMPTS} attempts")

    @staticmethod
    def _sum_request_metadata(calls: list[dict]) -> dict:
        def total(field):
            values = [item.get(field) for item in calls if item.get(field) is not None]
            return sum(values) if values else None
        cost = total("cost_usd")
        return {
            "measurement_status": "exact_provider_usage" if calls and
                any(item.get("prompt_tokens") is not None for item in calls)
                else "provider_usage_missing",
            "prompt_tokens": total("prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "cost_usd": cost,
            "duration_ms": total("duration_ms"),
            "generation_ids": [item.get("generation_id") for item in calls
                               if item.get("generation_id")],
            "attempts": sum(int(item.get("attempts") or 0) for item in calls),
            "calls": len(calls),
        }

    # ---- two-stage ------------------------------------------------------
    def _two_stage(self, question: str, context: str) -> str:
        """Locate first (quotes only), then extract from the quotes alone.

        Both stages are cached under their own style tag, so a v3 run and a ts
        run can never serve each other's answers, and stage 2 is keyed on the
        quotes rather than on the full context: two questions that converge on
        the same sentences pay for the extraction once.
        """
        k1 = self._key(question, context, self.llm.model, "ts1", self.max_tokens)
        with self._lock:
            quotes = self.cache.get(k1)
        if quotes is None:
            try:
                quotes = self._complete_clean(
                    render_locate(context, question), LOCATE_SYSTEM,
                    # reasoning models spend part of the budget before emitting a
                    # single quote; 160 is the floor, not a cap (deepseek-v4-pro
                    # at 160 returned an empty string for every question)
                    max(160, self.max_tokens), _clean_quotes)
            except Exception as exc:
                self._fail(exc)
                return ""
            self._store(k1, quotes, getattr(self._local, "last_stage_metadata", None))

        k2 = self._key(question, quotes, self.llm.model, "ts2", self.max_tokens)
        with self._lock:
            final = self.cache.get(k2)
        if final is not None:
            return final
        # stage 1 said "none" (or produced nothing quotable): that is a refusal,
        # not a crash — paying for a stage-2 call on empty evidence only invites
        # an invented answer, and the reader is not allowed to invent
        if not quotes or quotes.strip().lower().startswith("none"):
            return "unanswerable"
        try:
            final = self._complete_clean(
                render_extract(quotes, question), EXTRACT_SYSTEM,
                self.max_tokens, _clean)
        except Exception as exc:
            self._fail(exc)
            return ""
        with self._lock:
            self.cache[k2] = final
            self.traces[k1] = quotes
            metadata = getattr(self._local, "last_stage_metadata", None)
            if metadata:
                self.request_metadata[k2] = metadata
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k2, "a": final, "q1": quotes,
                                **({"m": metadata} if metadata else {})},
                               ensure_ascii=False) + "\n")
        return final

    def quotes_for(self, question: str, context: str) -> str:
        """Stage-1 output for a question, for inspection ("" if not run yet)."""
        k1 = self._key(question, context, self.llm.model, "ts1", self.max_tokens)
        return self.cache.get(k1, "")

    def telemetry_for(self, question: str, context: str, answer: str) -> dict:
        """Return request telemetry for this question, marking legacy rows honestly."""
        stages: dict[str, dict] = {}
        quotes = self.quotes_for(question, context) if self.style in ("ts", "tsfb") else ""
        if self.style in ("ts", "tsfb"):
            locate_key = self._key(question, context, self.llm.model, "ts1", self.max_tokens)
            stages["locate"] = self.request_metadata.get(
                locate_key, {"measurement_status": "missing_historical_usage"})
            if quotes and quotes.lower().startswith("none"):
                stages["extract"] = {"measurement_status": "not_called"}
            elif quotes:
                extract_key = self._key(question, quotes, self.llm.model, "ts2", self.max_tokens)
                stages["extract"] = self.request_metadata.get(
                    extract_key, {"measurement_status": "missing_historical_usage"})
        if self.style not in ("ts", "tsfb") or (
                self.style == "tsfb" and answer.strip().lower() == "unanswerable"):
            style = "v3" if self.style == "tsfb" else self.style
            key = self._key(question, context, self.llm.model, style, self.max_tokens)
            stages["fallback" if self.style == "tsfb" else "reader"] = self.request_metadata.get(
                key, {"measurement_status": "missing_historical_usage"})
        if hasattr(self.llm, "metadata_for") and self.style in ("ts", "tsfb"):
            evidence_context = f"{quotes}\nANSWER: {answer}"
            for budget, tag in ((max(320, min(self.max_tokens, 800)), "evidence1"),
                                (max(2048, self.max_tokens), "evidence1_retry")):
                key = self._key(question, evidence_context, self.llm.model, tag, budget)
                if key in self.cache:
                    stages["evidence"] = self.request_metadata.get(
                        key, {"measurement_status": "missing_historical_usage"})
                    break
        return stages

    def _store(self, k: str, ans: str, metadata: dict | None = None) -> None:
        with self._lock:
            self.cache[k] = ans
            if metadata:
                self.request_metadata[k] = metadata
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "a": ans,
                                    **({"m": metadata} if metadata else {})},
                                   ensure_ascii=False) + "\n")

    def _fail(self, exc: Exception) -> None:
        with self._lock:
            self.failed += 1
            msg = f"{type(exc).__name__}: {str(exc)[:120]}"
            self.errors[msg] = self.errors.get(msg, 0) + 1

    def run(self, items: list[tuple[str, str]], workers: int = 8) -> list[str]:
        """items = [(question, context)] -> answers, in order."""
        if hasattr(self.llm, "complete_many"):
            return self._run_batch(items)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(lambda it: self.get(*it), items))

    def _batch_call(self, specs: list[dict]) -> list[str]:
        """Execute one batch stage and mirror transport failures on the reader."""
        before_failed = getattr(self.llm, "failed", 0)
        before_calls = getattr(self.llm, "calls", 0)
        outputs = self.llm.complete_many(specs)
        if len(outputs) != len(specs):
            raise ValueError("batch response count does not match request count")
        self.calls += getattr(self.llm, "calls", 0) - before_calls
        new_failed = getattr(self.llm, "failed", 0) - before_failed
        self.failed += new_failed
        if new_failed:
            for msg, count in getattr(self.llm, "errors", {}).items():
                self.errors[msg] = max(self.errors.get(msg, 0), count)
        return outputs

    def _batch_missing(self, entries: list[tuple[str, dict]], cleaner) -> None:
        """Fill unique cache keys in one batch, preserving existing paid work."""
        unique: dict[str, dict] = {}
        for key, spec in entries:
            if key not in self.cache:
                unique.setdefault(key, spec)
        if not unique:
            return
        keys = list(unique)
        outputs = self._batch_call([unique[k] for k in keys])
        for key, output in zip(keys, outputs):
            if not output:
                continue
            cleaned = cleaner(output)
            if not cleaned:
                self._fail(ValueError("batch response did not match the required format"))
                continue
            metadata = (self.llm.metadata_for(unique[key])
                        if hasattr(self.llm, "metadata_for") else None)
            self._store(key, cleaned, metadata)

    def predict_evidence(
        self, items: list[tuple[str, str, str]]
    ) -> list[list[list[str]]]:
        """Generate 2Wiki evidence triples from question, quotes and prediction.

        This is an optional scorer-output stage. It never changes retrieval or
        the answer and requires a resumable batch transport so a long evidence
        run cannot silently duplicate paid requests.
        """
        if not hasattr(self.llm, "complete_many"):
            raise ValueError("evidence generation requires a batch reader model")
        entries: list[tuple[str, dict]] = []
        keys: list[str] = []
        # The versioned key prevents old evidence prompts from being mistaken
        # for this scorer-aligned extraction prompt.
        retry_budget = max(2048, self.max_tokens)
        for question, quotes, answer in items:
            context = f"{quotes}\nANSWER: {answer}"
            key = self._key(question, context, self.llm.model,
                            "evidence2_canonical_relations", retry_budget)
            keys.append(key)
            entries.append((key, {
                "prompt": EVIDENCE_PROMPT.format(
                    question=question, answer=answer, quotes=quotes or "none"
                ),
                "system": EVIDENCE_SYSTEM,
                "temperature": 0.0,
                "max_tokens": retry_budget,
            }))
        self._batch_missing(entries, _clean_evidence)
        missing = [key for key in keys if key not in self.cache]
        if missing:
            raise RuntimeError(
                f"invalid or missing evidence responses: {len(missing)}/{len(keys)}"
            )
        return [json.loads(self.cache[key]) for key in keys]

    def _run_batch(self, items: list[tuple[str, str]]) -> list[str]:
        """Run reader stages as separate resumable OpenRouter batches."""
        if self.style not in ("ts", "tsfb"):
            entries = []
            for question, context in items:
                key = self._key(question, context, self.llm.model,
                                self.style, self.max_tokens)
                entries.append((key, {
                    "prompt": render(context, question, self.style),
                    "system": SYSTEM,
                    "temperature": 0.0,
                    "max_tokens": self.max_tokens,
                }))
            self._batch_missing(entries, _clean)
            return [self.cache.get(self._key(q, c, self.llm.model, self.style,
                                             self.max_tokens), "")
                    for q, c in items]

        locate_entries = []
        locate_keys = []
        for question, context in items:
            key = self._key(question, context, self.llm.model, "ts1", self.max_tokens)
            locate_keys.append(key)
            locate_entries.append((key, {
                "prompt": render_locate(context, question),
                "system": LOCATE_SYSTEM,
                "temperature": 0.0,
                "max_tokens": max(160, self.max_tokens),
            }))
        self._batch_missing(locate_entries, _clean_quotes)

        extract_entries = []
        extract_keys: list[str | None] = []
        for (question, _), locate_key in zip(items, locate_keys):
            quotes = self.cache.get(locate_key, "")
            if not quotes or quotes.lower().startswith("none"):
                extract_keys.append(None)
                continue
            key = self._key(question, quotes, self.llm.model, "ts2", self.max_tokens)
            extract_keys.append(key)
            extract_entries.append((key, {
                "prompt": render_extract(quotes, question),
                "system": EXTRACT_SYSTEM,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
            }))
        self._batch_missing(extract_entries, _clean)

        answers = [self.cache.get(k, "") if k else
                   ("unanswerable" if locate in self.cache else "")
                   for k, locate in zip(extract_keys, locate_keys)]
        if self.style == "ts":
            return answers

        fallback_entries = []
        fallback_keys: list[str | None] = []
        for (question, context), answer in zip(items, answers):
            if answer.strip().lower() != "unanswerable":
                fallback_keys.append(None)
                continue
            key = self._key(question, context, self.llm.model, "v3", self.max_tokens)
            fallback_keys.append(key)
            fallback_entries.append((key, {
                "prompt": render(context, question, "v3"),
                "system": SYSTEM,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
            }))
        self._batch_missing(fallback_entries, _clean)
        return [self.cache.get(key, "") if key else answer
                for answer, key in zip(answers, fallback_keys)]

    @property
    def cost_note(self) -> str:
        return f"{self.llm.cost_note} failed={self.failed} cached={len(self.cache)}"

    @property
    def failure_note(self) -> str:
        return "; ".join(f"{n}x {e}" for e, n in list(self.errors.items())[:3])


def _clean(ans: str) -> str:
    a = (ans or "").strip().split("\n")[0].strip()
    # models like to wrap the span in quotes or add a trailing period
    a = a.strip('"').strip("'").strip()
    if a.lower().startswith("answer:"):
        a = a.split(":", 1)[1].strip()
    return a


_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*")


def _clean_quotes(text: str) -> str:
    """Stage-1 output -> at most 4 quote lines, nothing else.

    The stage-1 model is told to quote, but it still likes to add "These are the
    relevant sentences:" or number the quotes. Every line that is not a quote is
    paid attention the extractor cannot afford, so the shape is enforced here
    rather than trusted to the prompt.
    """
    lines: list[str] = []
    for raw in (text or "").splitlines():
        s = _BULLET.sub("", raw.strip()).strip()
        if not s or s.lower().startswith(("here are", "these are", "the following")):
            continue
        if s.lower().strip('.').strip() == "none":
            return "none"
        if len(s.split()) > 60:                 # a quote, not a pasted paragraph
            s = " ".join(s.split()[:60])
        lines.append(s)
        if len(lines) == 4:
            break
    return "\n".join(lines)


def _clean_evidence(text: str) -> str:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    triples = data.get("triples") if isinstance(data, dict) else None
    if not isinstance(triples, list):
        return ""
    cleaned: list[list[str]] = []
    for triple in triples:
        if not isinstance(triple, list) or len(triple) != 3:
            return ""
        subject, relation, obj = (str(value).strip() for value in triple)
        if not subject or not relation or not obj:
            return ""
        cleaned.append([subject, relation, obj])
        if len(cleaned) == 8:
            break
    return json.dumps(cleaned, ensure_ascii=False)
