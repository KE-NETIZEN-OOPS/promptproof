from promptproof.assertions import (
    cosine,
    embed,
    eval_contains,
    eval_llm_judge,
    eval_regex,
    eval_semantic_similarity,
)
from promptproof.model import FakeModel
from promptproof.spec import (
    ContainsAssertion,
    LlmJudgeAssertion,
    RegexAssertion,
    SemanticSimilarityAssertion,
)


# ---- contains ----
def test_contains_pass_and_fail():
    a = ContainsAssertion(type="contains", value="cat")
    assert eval_contains(a, "the cat sat").passed
    assert not eval_contains(a, "the dog sat").passed


def test_contains_ignore_case():
    a = ContainsAssertion(type="contains", value="CAT", ignore_case=True)
    assert eval_contains(a, "a cat").passed


def test_contains_negate():
    a = ContainsAssertion(type="contains", value="guarantee", negate=True)
    assert eval_contains(a, "no promises here").passed
    assert not eval_contains(a, "we guarantee it").passed


# ---- regex ----
def test_regex_match():
    a = RegexAssertion(type="regex", pattern=r"\d{3}-\d{4}")
    assert eval_regex(a, "call 555-1234").passed
    assert not eval_regex(a, "no number").passed


def test_regex_negate_and_ignorecase():
    a = RegexAssertion(type="regex", pattern="ERROR", ignore_case=True, negate=True)
    assert eval_regex(a, "all good").passed
    assert not eval_regex(a, "an error occurred").passed


# ---- embedding + cosine ----
def test_embed_is_deterministic_and_stable():
    assert embed("hello world") == embed("hello world")
    assert len(embed("x")) == 256


def test_cosine_identical_is_one_orthogonal_is_zero():
    v = embed("apples and oranges")
    assert abs(cosine(v, v) - 1.0) < 1e-9
    assert cosine(embed("apple"), embed("zebra")) == 0.0


def test_cosine_empty_is_zero():
    assert cosine([], []) == 0.0
    assert cosine(embed(""), embed("x")) == 0.0


# ---- semantic similarity ----
def test_semantic_similarity_passes_on_overlap():
    a = SemanticSimilarityAssertion(
        type="semantic_similarity", reference="the quick brown fox", threshold=0.4
    )
    assert eval_semantic_similarity(a, "a quick brown fox jumped").passed


def test_semantic_similarity_fails_off_topic():
    a = SemanticSimilarityAssertion(
        type="semantic_similarity", reference="weather forecast for tomorrow", threshold=0.5
    )
    assert not eval_semantic_similarity(a, "stock market crashed today").passed


# ---- llm judge ----
def test_llm_judge_pass_verdict():
    model = FakeModel(default="PASS — looks good")
    a = LlmJudgeAssertion(type="llm_judge", criteria="is polite")
    out = eval_llm_judge(a, "Thank you kindly!", model)
    assert out.passed
    assert len(model.calls) == 1


def test_llm_judge_fail_verdict():
    model = FakeModel(default="FAIL — rude tone")
    a = LlmJudgeAssertion(type="llm_judge", criteria="is polite")
    assert not eval_llm_judge(a, "go away", model).passed


def test_llm_judge_custom_pass_token():
    model = FakeModel(default="VERDICT: acceptable")
    a = LlmJudgeAssertion(type="llm_judge", criteria="ok", pass_if_contains="acceptable")
    assert eval_llm_judge(a, "fine", model).passed
