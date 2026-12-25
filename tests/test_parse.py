import time

import pytest

from hybridrag.parse import chunk, title_of


@pytest.mark.parametrize(
    "text",
    [
        "word " * 2400 + "\n\nNext paragraph.",
        ("A sentence of some length. " * 40 + "\n\n") * 6,
        "x" * 9000,
        "one\n\n" + "long " * 3000 + "\n\n" + "tail " * 900,
    ],
)
def test_no_chunk_is_longer_than_the_limit_and_no_text_is_lost(text):
    chunks = chunk(text, 2000)
    assert max(len(c.text) for c in chunks) <= 2000
    assert "".join("".join(c.text.split()) for c in chunks) == "".join(text.split())


def test_a_hostile_line_is_parsed_in_linear_time():
    start = time.monotonic()
    chunk("# a" + " " * 300_000 + "b\n" + "#" * 300_000 + "\n# a" + " #" * 150_000, 2000)
    assert time.monotonic() - start < 1


@pytest.mark.parametrize(
    ("line", "title"),
    [("# Plain", "Plain"), ("## Closed ##", "Closed"), ("# Learn C#", "Learn C#"), ("#tag", None)],
)
def test_headings(line, title):
    assert title_of(line) == title
