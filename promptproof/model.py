"""The :class:`Model` protocol and offline implementations.

Every LLM interaction in promptproof goes through :class:`Model`. This keeps the
runner, assertions, and CLI entirely network-free and deterministic in tests:
the default implementation is :class:`FakeModel`, which replays scripted
responses. A real provider (e.g. Anthropic) is wired in by implementing the same
two-method protocol — see ``AnthropicModel`` below and the README.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Message:
    """A single chat message. ``role`` is one of ``system``/``user``/``assistant``."""

    role: str
    content: str


@dataclass(frozen=True)
class ModelResponse:
    """A model completion plus optional provider metadata."""

    text: str
    meta: dict = field(default_factory=dict)


@runtime_checkable
class Model(Protocol):
    """The single seam between promptproof and any LLM.

    Implementations must be deterministic *for the same input* if they are to be
    used in tests. Real providers need not be deterministic; they are exercised
    only when explicitly configured outside the test suite.
    """

    def complete(self, messages: list[Message]) -> ModelResponse:
        """Return a completion for a chat-style list of messages."""
        ...

    @property
    def name(self) -> str:
        """A human-readable identifier for reports."""
        ...


def _key(messages: list[Message]) -> str:
    """Build a stable lookup key from a message list (role:content joined)."""
    return "\n".join(f"{m.role}:{m.content}" for m in messages)


class FakeModel:
    """A deterministic, offline model for tests and `--dry-run` style use.

    Two complementary scripting modes:

    * ``responses`` — keyed by the *last user message content* (most common case).
    * ``by_messages`` — keyed by the full serialized message list, for cases where
      the system prompt or history must disambiguate the reply.

    Lookup order: exact full-message match, then last-user-content match, then a
    configurable ``default``. If nothing matches and no default is set, a
    :class:`KeyError` is raised so missing scripts fail loudly rather than
    silently returning empty text.
    """

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        *,
        by_messages: dict[str, str] | None = None,
        default: str | None = None,
        name: str = "fake",
    ) -> None:
        self._responses = dict(responses or {})
        self._by_messages = dict(by_messages or {})
        self._default = default
        self._name = name
        self.calls: list[list[Message]] = []

    @property
    def name(self) -> str:
        return self._name

    def _last_user(self, messages: list[Message]) -> str | None:
        for m in reversed(messages):
            if m.role == "user":
                return m.content
        return messages[-1].content if messages else None

    def complete(self, messages: list[Message]) -> ModelResponse:
        self.calls.append(list(messages))

        full = _key(messages)
        if full in self._by_messages:
            return ModelResponse(self._by_messages[full], meta={"matched": "by_messages"})

        last = self._last_user(messages)
        if last is not None and last in self._responses:
            return ModelResponse(self._responses[last], meta={"matched": "last_user"})

        if self._default is not None:
            return ModelResponse(self._default, meta={"matched": "default"})

        raise KeyError(
            f"FakeModel has no scripted response for last-user={last!r}. "
            "Provide it in `responses`, `by_messages`, or set `default`."
        )


class AnthropicModel:
    """Reference adapter wiring the Anthropic Messages API behind :class:`Model`.

    This is **not** imported by the test suite and requires the optional
    ``anthropic`` extra plus an ``ANTHROPIC_API_KEY`` env var. It exists to show
    the protocol is real-provider-shaped; tests never construct it.
    """

    def __init__(self, model: str = "claude-3-5-haiku-latest", max_tokens: int = 1024) -> None:
        try:
            import anthropic  # noqa: PLC0415  (lazy import: optional dependency)
        except ImportError as exc:  # pragma: no cover - exercised only with extra installed
            raise ImportError(
                "AnthropicModel requires the 'anthropic' package. "
                "Install with: pip install 'promptproof[anthropic]'"
            ) from exc
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self._model = model
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return self._model

    def complete(self, messages: list[Message]) -> ModelResponse:  # pragma: no cover - network
        system = "\n".join(m.content for m in messages if m.role == "system") or None
        chat = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        kwargs: dict = {"model": self._model, "max_tokens": self._max_tokens, "messages": chat}
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        text = "".join(block.text for block in resp.content if block.type == "text")
        return ModelResponse(text, meta={"model": self._model, "id": getattr(resp, "id", "")})
