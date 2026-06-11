"""Spec format: YAML test specs validated with pydantic.

A spec is a named collection of *cases*. Each case sends a prompt (or a list of
``messages``) to the model and applies a list of *assertions* to the output.

Example::

    name: support-bot-regressions
    cases:
      - name: greeting-is-friendly
        prompt: "Say hello to a new customer."
        assertions:
          - type: contains
            value: "Hello"
          - type: semantic_similarity
            reference: "A warm welcome to a new customer."
            threshold: 0.2
"""

from __future__ import annotations

from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .model import Message


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ContainsAssertion(_Base):
    """Substring assertion. ``ignore_case`` controls casefolded comparison."""

    type: Literal["contains"]
    value: str
    ignore_case: bool = False
    # When True, the assertion passes if the value is *absent* (negative test).
    negate: bool = False


class RegexAssertion(_Base):
    """Regex assertion. Uses ``re.search`` semantics over the output."""

    type: Literal["regex"]
    pattern: str
    ignore_case: bool = False
    negate: bool = False


class SemanticSimilarityAssertion(_Base):
    """Cosine similarity over a local deterministic embedding (no API)."""

    type: Literal["semantic_similarity"]
    reference: str
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class LlmJudgeAssertion(_Base):
    """Delegate a pass/fail decision to the model itself (LLM-as-judge)."""

    type: Literal["llm_judge"]
    # The rubric the judge is asked to evaluate against.
    criteria: str
    # Phrase whose presence in the judge reply means PASS (case-insensitive).
    pass_if_contains: str = "PASS"


Assertion = Annotated[
    ContainsAssertion | RegexAssertion | SemanticSimilarityAssertion | LlmJudgeAssertion,
    Field(discriminator="type"),
]


class Case(_Base):
    """A single test case. Exactly one of ``prompt`` or ``messages`` is required."""

    name: str
    prompt: str | None = None
    messages: list[dict] | None = None
    system: str | None = None
    assertions: list[Assertion] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_input(self) -> Case:
        if self.prompt is None and self.messages is None:
            raise ValueError(f"case {self.name!r}: provide either 'prompt' or 'messages'")
        if self.prompt is not None and self.messages is not None:
            raise ValueError(f"case {self.name!r}: provide only one of 'prompt' or 'messages'")
        if self.messages is not None:
            for m in self.messages:
                if "role" not in m or "content" not in m:
                    raise ValueError(f"case {self.name!r}: each message needs 'role' and 'content'")
        return self

    def build_messages(self) -> list[Message]:
        """Normalize ``prompt``/``messages`` (+ optional ``system``) into Messages."""
        out: list[Message] = []
        if self.system:
            out.append(Message(role="system", content=self.system))
        if self.messages is not None:
            out.extend(Message(role=m["role"], content=m["content"]) for m in self.messages)
        else:
            out.append(Message(role="user", content=self.prompt or ""))
        return out


class Spec(_Base):
    """A whole spec file."""

    name: str
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_case_names(self) -> Spec:
        seen: set[str] = set()
        for c in self.cases:
            if c.name in seen:
                raise ValueError(f"duplicate case name: {c.name!r}")
            seen.add(c.name)
        return self


def load_spec(path_or_text: str, *, is_text: bool = False) -> Spec:
    """Load and validate a spec from a file path or, if ``is_text``, raw YAML.

    Raises :class:`pydantic.ValidationError` on a malformed spec and
    :class:`ValueError` if the YAML root is not a mapping.
    """
    if is_text:
        raw = path_or_text
    else:
        with open(path_or_text, encoding="utf-8") as fh:
            raw = fh.read()
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError("spec must be a YAML mapping at the top level")
    return Spec.model_validate(data)
