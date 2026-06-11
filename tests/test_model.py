import pytest

from promptproof.model import FakeModel, Message, Model, ModelResponse


def test_fakemodel_satisfies_protocol():
    assert isinstance(FakeModel(default="x"), Model)


def test_fakemodel_keys_on_last_user_message():
    m = FakeModel(responses={"hi": "hello there"})
    resp = m.complete([Message("system", "be nice"), Message("user", "hi")])
    assert isinstance(resp, ModelResponse)
    assert resp.text == "hello there"
    assert resp.meta["matched"] == "last_user"


def test_fakemodel_full_message_match_takes_priority():
    key = "system:s\nuser:hi"
    m = FakeModel(responses={"hi": "generic"}, by_messages={key: "specific"})
    resp = m.complete([Message("system", "s"), Message("user", "hi")])
    assert resp.text == "specific"


def test_fakemodel_default_fallback():
    m = FakeModel(default="fallback")
    assert m.complete([Message("user", "anything")]).text == "fallback"


def test_fakemodel_raises_when_unscripted():
    m = FakeModel()
    with pytest.raises(KeyError):
        m.complete([Message("user", "unknown")])


def test_fakemodel_records_calls():
    m = FakeModel(default="x")
    m.complete([Message("user", "a")])
    m.complete([Message("user", "b")])
    assert len(m.calls) == 2
