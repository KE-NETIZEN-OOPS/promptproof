"""Assertion evaluation.

Each assertion type returns an :class:`Outcome` (passed + human-readable detail).
The semantic-similarity assertion uses a *local, deterministic* embedding — a
hashed bag-of-words vector — so similarity scoring needs no network, no API key,
and no large dependency. It is lexical, not neural: good enough to catch "the
answer drifted off-topic" regressions while staying fully reproducible.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from .model import Message, Model
from .spec import (
    ContainsAssertion,
    LlmJudgeAssertion,
    RegexAssertion,
    SemanticSimilarityAssertion,
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_EMBED_DIM = 256


@dataclass(frozen=True)
class Outcome:
    """Result of evaluating one assertion."""

    passed: bool
    detail: str


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def embed(text: str, dim: int = _EMBED_DIM) -> list[float]:
    """Deterministic hashed bag-of-words embedding.

    Each token is hashed into one of ``dim`` buckets (md5 -> int, stable across
    runs and platforms, unlike Python's salted ``hash``). Term counts are summed,
    giving a sparse frequency vector that cosine-similarity can compare.
    """
    vec = [0.0] * dim
    for token, count in Counter(_tokens(text)).items():
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)  # noqa: S324 - not security
        vec[h % dim] += float(count)
    return vec


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity in [0, 1] for non-negative vectors (0 if either is empty)."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def eval_contains(a: ContainsAssertion, output: str) -> Outcome:
    haystack = output.casefold() if a.ignore_case else output
    needle = a.value.casefold() if a.ignore_case else a.value
    found = needle in haystack
    passed = (not found) if a.negate else found
    verb = "absent" if a.negate else "present"
    state = "ok" if passed else "FAILED"
    return Outcome(passed, f"contains[{verb}] {a.value!r}: {state}")


def eval_regex(a: RegexAssertion, output: str) -> Outcome:
    flags = re.IGNORECASE if a.ignore_case else 0
    matched = re.search(a.pattern, output, flags) is not None
    passed = (not matched) if a.negate else matched
    verb = "no-match" if a.negate else "match"
    state = "ok" if passed else "FAILED"
    return Outcome(passed, f"regex[{verb}] /{a.pattern}/: {state}")


def eval_semantic_similarity(a: SemanticSimilarityAssertion, output: str) -> Outcome:
    score = cosine(embed(output), embed(a.reference))
    passed = score >= a.threshold
    state = "ok" if passed else "FAILED"
    return Outcome(passed, f"semantic_similarity={score:.3f} (>= {a.threshold}): {state}")


def eval_llm_judge(a: LlmJudgeAssertion, output: str, model: Model) -> Outcome:
    """Ask the model to judge ``output`` against ``criteria``.

    The judge prompt is deterministic given the model; with :class:`FakeModel`
    the verdict is scripted, so this is fully testable offline.
    """
    judge_prompt = (
        "You are a strict evaluator. Given the CRITERIA and the OUTPUT, reply with "
        "exactly 'PASS' or 'FAIL' on the first line, optionally followed by a reason.\n\n"
        f"CRITERIA:\n{a.criteria}\n\nOUTPUT:\n{output}"
    )
    resp = model.complete([Message(role="user", content=judge_prompt)])
    verdict = resp.text.strip()
    passed = a.pass_if_contains.casefold() in verdict.casefold()
    state = "ok" if passed else "FAILED"
    first_line = verdict.splitlines()[0] if verdict else "(empty)"
    return Outcome(passed, f"llm_judge -> {first_line!r}: {state}")


def evaluate(assertion, output: str, model: Model) -> Outcome:
    """Dispatch one assertion to its evaluator."""
    if isinstance(assertion, ContainsAssertion):
        return eval_contains(assertion, output)
    if isinstance(assertion, RegexAssertion):
        return eval_regex(assertion, output)
    if isinstance(assertion, SemanticSimilarityAssertion):
        return eval_semantic_similarity(assertion, output)
    if isinstance(assertion, LlmJudgeAssertion):
        return eval_llm_judge(assertion, output, model)
    raise TypeError(f"unknown assertion type: {type(assertion).__name__}")  # pragma: no cover
