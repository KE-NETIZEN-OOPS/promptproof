from pathlib import Path

import pytest
from pydantic import ValidationError

from promptproof.model import Message
from promptproof.spec import (
    ContainsAssertion,
    LlmJudgeAssertion,
    RegexAssertion,
    SemanticSimilarityAssertion,
    load_spec,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_valid_spec_from_file():
    spec = load_spec(str(FIXTURES / "valid_spec.yaml"))
    assert spec.name == "fixture-spec"
    assert len(spec.cases) == 2
    first = spec.cases[0]
    assert first.name == "case-contains"
    assert isinstance(first.assertions[0], ContainsAssertion)


def test_assertion_discriminator_picks_right_types():
    spec = load_spec(
        """
        name: types
        cases:
          - name: c
            prompt: p
            assertions:
              - {type: contains, value: x}
              - {type: regex, pattern: y}
              - {type: semantic_similarity, reference: z}
              - {type: llm_judge, criteria: q}
        """,
        is_text=True,
    )
    kinds = [type(a) for a in spec.cases[0].assertions]
    assert kinds == [
        ContainsAssertion,
        RegexAssertion,
        SemanticSimilarityAssertion,
        LlmJudgeAssertion,
    ]


def test_build_messages_from_prompt_and_system():
    spec = load_spec(
        """
        name: s
        cases:
          - name: c
            system: sys
            prompt: hi
            assertions: [{type: contains, value: x}]
        """,
        is_text=True,
    )
    msgs = spec.cases[0].build_messages()
    assert msgs == [Message("system", "sys"), Message("user", "hi")]


def test_build_messages_from_message_list():
    spec = load_spec(str(FIXTURES / "valid_spec.yaml"))
    msgs = spec.cases[1].build_messages()
    assert msgs[0] == Message("system", "Be terse.")
    assert msgs[1] == Message("user", "ping")


def test_case_requires_prompt_or_messages():
    with pytest.raises(ValidationError):
        load_spec(
            "name: s\ncases:\n  - name: c\n    assertions: [{type: contains, value: x}]",
            is_text=True,
        )


def test_case_rejects_both_prompt_and_messages():
    with pytest.raises(ValidationError):
        load_spec(
            """
            name: s
            cases:
              - name: c
                prompt: hi
                messages: [{role: user, content: hi}]
                assertions: [{type: contains, value: x}]
            """,
            is_text=True,
        )


def test_duplicate_case_names_rejected():
    with pytest.raises(ValidationError):
        load_spec(
            """
            name: s
            cases:
              - {name: dup, prompt: a, assertions: [{type: contains, value: x}]}
              - {name: dup, prompt: b, assertions: [{type: contains, value: x}]}
            """,
            is_text=True,
        )


def test_unknown_assertion_field_forbidden():
    with pytest.raises(ValidationError):
        load_spec(
            """
            name: s
            cases:
              - name: c
                prompt: a
                assertions: [{type: contains, value: x, bogus: 1}]
            """,
            is_text=True,
        )


def test_empty_assertions_rejected():
    with pytest.raises(ValidationError):
        load_spec(
            "name: s\ncases:\n  - {name: c, prompt: a, assertions: []}",
            is_text=True,
        )


def test_non_mapping_root_rejected():
    with pytest.raises(ValueError):
        load_spec("- just\n- a\n- list", is_text=True)
