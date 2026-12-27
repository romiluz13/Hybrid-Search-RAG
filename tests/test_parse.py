import time

import pytest

from hybridrag.parse import chunk, read, title_of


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
    chunk("`" * 300_000 + "a" * 300_000 + "`\n" + " " * 300_000 + "~", 2000)
    assert time.monotonic() - start < 1


@pytest.mark.parametrize(
    ("line", "title"),
    [("# Plain", "Plain"), ("## Closed ##", "Closed"), ("# Learn C#", "Learn C#"), ("#tag", None)],
)
def test_headings(line, title):
    assert title_of(line) == title


def test_a_heading_with_nothing_under_it_is_kept():
    runbook = "# Runbook\n\nIntro.\n\n## Escalation: call Dana on 555-1234\n\n## Next\n\nBody."
    assert [c.text for c in chunk(runbook, 2000)] == [
        "Runbook\n\nIntro.",
        "Runbook > Escalation: call Dana on 555-1234",
        "Runbook > Next\n\nBody.",
    ]
    # A heading with headings under it is in the path of the first one, so it needs no chunk of its own.
    questions = "# FAQ\n## Is it free?\n## Does it scale?"
    assert [c.text for c in chunk(questions, 2000)] == [
        "FAQ > Is it free?",
        "FAQ > Does it scale?",
    ]


def test_a_very_long_heading_is_cut_between_words_and_the_rest_is_kept():
    words = " ".join(f"word{n}" for n in range(60))
    chunks = chunk(f"# {words}\n\n## Part\n\nBody.", 2000)
    assert " ".join(chunks[0].text.split()) == words
    assert len(chunks[0].heading) <= 200 and chunks[0].heading == title_of(f"# {words}")
    assert chunks[1].text == f"{chunks[0].heading} > Part\n\nBody."


def read_html(folder, html):
    (folder / "page.html").write_text(html, encoding="utf-8")
    return read(folder / "page.html")


def test_neighbouring_html_elements_are_not_joined_into_one_word(tmp_path):
    rows = "<table><tr><th>Code</th><th>Meaning</th></tr><tr><td>KX-4480</td><td>Locked</td></tr></table>"
    assert read_html(tmp_path, rows).split() == ["Code", "Meaning", "KX-4480", "Locked"]
    for tag in ("dt", "dd", "blockquote", "header", "nav", "main", "footer", "figcaption", "title"):
        found = read_html(tmp_path, f"one<{tag}>two</{tag}>three")
        assert found.split() == ["one", "two", "three"], tag
    assert read_html(tmp_path, "<p>un<b>break</b>able</p>").split() == ["unbreakable"]


def test_html_that_ends_in_the_middle_of_something_keeps_its_last_words(tmp_path):
    assert read_html(tmp_path, "<p>Yearly report: Profit R&D").split()[-2:] == ["Profit", "R&D"]


@pytest.mark.parametrize("name", ["a.md", "a.html"])
def test_a_byte_order_mark_does_not_hide_the_first_heading(name, tmp_path):
    (tmp_path / name).write_text("# Keys\n\nRotate them.", encoding="utf-8-sig")
    (found,) = chunk(read(tmp_path / name), 2000)
    assert "\ufeff" not in found.text
    if name == "a.md":
        assert found.heading == "Keys"


@pytest.mark.parametrize(
    "code",
    [
        "````markdown\n```bash\n# not a heading\n```\n# nor this\n````",
        "~~~\n```\n# not a heading\n~~~",
        "```bash\n# not a heading\n``` not the end\n# nor this\n```",
    ],
)
def test_a_code_block_ends_only_at_its_own_fence(code):
    chunks = chunk(f"{code}\n\n# Real\n\nBody.", 2000)
    assert [c.heading for c in chunks] == [None, "Real"]
    assert title_of(f"{code}\n\n# Real") == "Real"


def test_a_line_that_starts_with_inline_code_opens_no_code_block():
    chunks = chunk("```uv sync``` installs it.\n\n# Next\n\nBody.", 2000)
    assert [c.heading for c in chunks] == [None, "Next"]


def test_preformatted_html_keeps_its_lines(tmp_path):
    page = "<h2>Config</h2><pre class='yaml'><code>\n# ports\na:\n  <b>b</b>: 1<br>c: &lt;2&gt;\n```\n</code></pre><p>After."
    (found,) = chunk(read_html(tmp_path, page), 2000)
    assert "# ports\na:\n  b: 1\nc: <2>\n```\n" in found.text
    assert found.heading == "Config" and found.text.endswith("After.")
    assert "last" in read_html(tmp_path, "<pre>\n# one\nlast")
    assert read_html(tmp_path, "<pre> </pre>").strip() == ""
