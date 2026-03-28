from src.services.query_enhancement import QueryEnhancementService


class FakeCompletions:
    def __init__(self, responses, error: Exception | None = None) -> None:
        self.responses = list(responses)
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        content = self.responses.pop(0)
        return type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {"message": type("Message", (), {"content": content})()},
                    )
                ]
            },
        )()


class FakeClient:
    def __init__(self, responses, error: Exception | None = None) -> None:
        self.chat = type(
            "Chat",
            (),
            {"completions": FakeCompletions(responses=responses, error=error)},
        )()


def test_query_enhancement_service_generates_multi_query_list() -> None:
    service = QueryEnhancementService(client=FakeClient(["q1\nq2\nq3"]), model="test-model")

    queries = service.generate_multi_query("original", num_queries=2)

    assert queries == ["original", "q1", "q2"]


def test_query_enhancement_service_falls_back_to_original_query_on_error() -> None:
    service = QueryEnhancementService(
        client=FakeClient([], error=RuntimeError("boom")),
        model="test-model",
    )

    queries = service.generate_multi_query("original", num_queries=2)
    hypothetical = service.generate_hyde("original")

    assert queries == ["original"]
    assert hypothetical == "original"
