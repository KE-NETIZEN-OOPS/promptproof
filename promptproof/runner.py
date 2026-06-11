"""The runner: execute a spec against a :class:`Model` and collect results."""

from __future__ import annotations

from dataclasses import dataclass, field

from .assertions import evaluate
from .model import Model
from .spec import Case, Spec


@dataclass
class AssertionResult:
    """Outcome of a single assertion within a case."""

    type: str
    passed: bool
    detail: str


@dataclass
class CaseResult:
    """Aggregated outcome for one case."""

    name: str
    output: str
    assertions: list[AssertionResult] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        if self.error is not None:
            return False
        return all(a.passed for a in self.assertions)


@dataclass
class RunReport:
    """The full result of a run."""

    spec_name: str
    model_name: str
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.cases)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def failed_count(self) -> int:
        return self.total - self.passed_count

    @property
    def exit_code(self) -> int:
        """0 if all cases pass, 1 otherwise — for CI."""
        return 0 if self.passed else 1


def run_case(case: Case, model: Model) -> CaseResult:
    """Run a single case: call the model once, then evaluate every assertion.

    A model error is captured on the result (and fails the case) rather than
    aborting the whole run, so one flaky case can't mask the rest of the suite.
    """
    try:
        messages = case.build_messages()
        resp = model.complete(messages)
    except Exception as exc:  # noqa: BLE001 - surface any provider error as a case failure
        return CaseResult(name=case.name, output="", error=f"{type(exc).__name__}: {exc}")

    result = CaseResult(name=case.name, output=resp.text)
    for assertion in case.assertions:
        try:
            outcome = evaluate(assertion, resp.text, model)
            result.assertions.append(
                AssertionResult(type=assertion.type, passed=outcome.passed, detail=outcome.detail)
            )
        except Exception as exc:  # noqa: BLE001 - a judge/provider failure fails that assertion
            result.assertions.append(
                AssertionResult(
                    type=assertion.type,
                    passed=False,
                    detail=f"error: {type(exc).__name__}: {exc}",
                )
            )
    return result


def run_spec(spec: Spec, model: Model) -> RunReport:
    """Run all cases in ``spec`` against ``model`` and aggregate a report."""
    report = RunReport(spec_name=spec.name, model_name=model.name)
    for case in spec.cases:
        report.cases.append(run_case(case, model))
    return report
