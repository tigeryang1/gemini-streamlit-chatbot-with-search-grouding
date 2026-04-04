from types import SimpleNamespace

from llm import stringify_response_content


def test_stringify_response_content_keeps_plain_strings() -> None:
    assert stringify_response_content("Hello") == "Hello"


def test_stringify_response_content_extracts_text_from_structured_parts() -> None:
    content = [
        {
            "type": "text",
            "text": "By population, New York City is the largest city in the United States.",
            "extras": {"signature": "abc"},
        }
    ]

    assert (
        stringify_response_content(content)
        == "By population, New York City is the largest city in the United States."
    )


def test_stringify_response_content_joins_multiple_text_parts() -> None:
    content = [
        {"type": "text", "text": "First paragraph."},
        SimpleNamespace(text="Second paragraph."),
    ]

    assert stringify_response_content(content) == "First paragraph.\n\nSecond paragraph."
