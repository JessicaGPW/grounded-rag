"""The Claude answerer, tested offline with a fake client (no extra, no API key, no cost)."""

from types import SimpleNamespace

from grounded_rag.answer import IDK, SYSTEM_PROMPT, AnthropicAnswerer
from grounded_rag.store import Hit

HITS = [
    Hit("a", "Raise HTTPException with status_code=404.", "errors.md", "Errors", 0.9),
    Hit("b", "Pass headers to HTTPException.", "errors.md", "Errors > Headers", 0.8),
    Hit("c", "Unrelated passage.", "cors.md", "CORS", 0.1),
]


class FakeClient:
    def __init__(self, reply: str) -> None:
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)
        self._reply = reply

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self._reply)])


def make(reply: str) -> tuple[AnthropicAnswerer, FakeClient]:
    client = FakeClient(reply)
    return AnthropicAnswerer("test-model", 300, min_score=0.5, client=client), client


def test_only_relevant_passages_are_sent_numbered_with_the_rules():
    answerer, client = make("Raise it [1].")
    answerer.answer("How do I return a 404?", HITS)
    call = client.calls[0]
    assert call["system"] == SYSTEM_PROMPT and call["model"] == "test-model"
    content = call["messages"][0]["content"]
    assert "[1] errors.md" in content and "[2] errors.md" in content
    assert "Unrelated passage" not in content  # below the threshold


def test_sources_are_the_cited_passages_in_citation_order():
    answerer, _ = make("Add headers [2], and raise the error [1][2].")
    result = answerer.answer("How do I add headers to a 404?", HITS)
    assert result.grounded
    assert [h.id for h in result.sources] == ["b", "a"]


def test_model_saying_i_dont_know_is_not_grounded():
    answerer, _ = make("I don't know based on the indexed documents.")
    result = answerer.answer("What is the capital of Australia?", HITS)
    assert (result.answer, result.sources, result.grounded) == (IDK, [], False)


def test_answer_without_valid_citations_is_refused():
    for reply in ("It is easy, just raise it.", "See passage [7]."):
        answerer, _ = make(reply)
        result = answerer.answer("How do I return a 404?", HITS)
        assert (result.answer, result.sources, result.grounded) == (IDK, [], False)


def test_weak_retrieval_never_calls_the_model():
    answerer, client = make("should not be used [1]")
    result = answerer.answer("Off topic", [HITS[2]])
    assert not result.grounded and client.calls == []
