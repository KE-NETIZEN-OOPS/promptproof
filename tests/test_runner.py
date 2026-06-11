from promptproof.model import FakeModel, Model
from promptproof.runner import run_case, run_spec
from promptproof.spec import load_spec

SPEC_TEXT = """
name: runner-spec
cases:
  - name: pass-case
    prompt: greet
    assertions:
      - {type: contains, value: hello, ignore_case: true}
      - {type: semantic_similarity, reference: a warm hello greeting, threshold: 0.1}
  - name: fail-case
    prompt: refund
    assertions:
      - {type: contains, value: "30 days"}
"""


def _model() -> Model:
    return FakeModel(
        responses={
            "greet": "Hello, welcome friend!",
            "refund": "We do not offer refunds.",
        }
    )


def test_run_spec_aggregates_pass_and_fail():
    spec = load_spec(SPEC_TEXT, is_text=True)
    report = run_spec(spec, _model())
    assert report.total == 2
    assert report.passed_count == 1
    assert report.failed_count == 1
    assert not report.passed
    assert report.exit_code == 1
    assert report.model_name == "fake"


def test_run_spec_all_pass_exit_zero():
    spec = load_spec(
        "name: ok\ncases:\n"
        "  - {name: c, prompt: greet, assertions: [{type: contains, value: Hello}]}",
        is_text=True,
    )
    report = run_spec(spec, _model())
    assert report.passed
    assert report.exit_code == 0


def test_run_case_captures_model_error():
    # FakeModel with no script and no default raises KeyError -> captured, not propagated.
    spec = load_spec(
        "name: e\ncases:\n  - {name: c, prompt: x, assertions: [{type: contains, value: y}]}",
        is_text=True,
    )
    report = run_spec(spec, FakeModel())
    assert report.cases[0].error is not None
    assert not report.cases[0].passed
    assert report.exit_code == 1


def test_run_case_per_assertion_detail():
    spec = load_spec(SPEC_TEXT, is_text=True)
    result = run_case(spec.cases[0], _model())
    assert result.passed
    assert [a.type for a in result.assertions] == ["contains", "semantic_similarity"]


def test_runner_uses_llm_judge_via_same_model():
    spec = load_spec(
        """
        name: judge
        cases:
          - name: c
            prompt: q
            assertions:
              - {type: llm_judge, criteria: honest}
        """,
        is_text=True,
    )
    # Script the answer to "q" and the judge prompt (which starts with the rubric text).
    model = FakeModel(
        responses={"q": "an honest answer"},
        default="PASS",
    )
    report = run_spec(spec, model)
    assert report.passed
    # The judge call is the second model call.
    assert any("CRITERIA" in m[-1].content for m in model.calls)
