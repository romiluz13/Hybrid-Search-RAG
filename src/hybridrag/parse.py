"""Files to text, and text to chunks that keep their headings."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from .types import ConfigError

TEXT = {".md", ".markdown", ".mdx", ".txt", ".rst"}
HTML = {".html", ".htm"}
OFFICE = {".docx", ".pptx", ".xlsx"}
SUPPORTED = TEXT | HTML | {".pdf"}
# Raise this when the same text gives other chunks, so that sources ingested before are cut again.
CHUNKER = 2
MAX_HEADING = 200
_HEADING = re.compile(r"(#{1,6})\s+(\S.*)")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})(.*)")


@dataclass
class Chunk:
    text: str
    heading: str | None


class _Html(HTMLParser):
    """Keeps readable text and turns headings into Markdown headings."""

    SKIP = frozenset({"script", "style", "template", "noscript", "svg"})
    # What a browser shows on a line of its own, and what it shows apart on the same line.
    BLOCK = frozenset({
        "address", "article", "aside", "blockquote", "body", "br", "caption", "center", "dd",
        "details", "dialog", "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure",
        "footer", "form", "header", "hgroup", "hr", "legend", "li", "main", "menu", "nav", "ol",
        "optgroup", "p", "pre", "search", "section", "summary", "table", "tbody", "tfoot",
        "thead", "title", "tr", "ul",
    })  # fmt: skip
    APART = frozenset({"td", "th", "button", "option"})

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.skipping = 0
        self.pre: int | None = None  # where in `out` the open <pre> starts

    def _separate(self, tag: str) -> None:
        if tag in self.APART:
            self.out.append(" ")
        elif tag not in self.BLOCK and not re.fullmatch(r"h[1-6]", tag):
            return
        elif self.pre is None:
            self.out.append("\n\n")
        elif tag == "br" or not "".join(self.out[-1:]).endswith("\n"):
            self.out.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.skipping += 1
            return
        self._separate(tag)
        if self.pre is None and tag == "pre":
            self.pre = len(self.out)
        elif self.pre is None and re.fullmatch(r"h[1-6]", tag):
            self.out.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self.skipping = max(0, self.skipping - 1)
        elif tag == "pre" and self.pre is not None:
            self._fence(self.pre)
        elif tag != "br":
            self._separate(tag)

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.out.append(re.sub(r"\s+", " ", data) if self.pre is None else data)

    def close(self) -> None:
        super().close()
        if self.pre is not None:
            self._fence(self.pre)

    def _fence(self, start: int) -> None:
        """Make a code block of the preformatted text, so that "# a comment" in it is not a heading."""
        text = "".join(self.out[start:]).strip("\n")
        mark = "`" * max(3, 1 + max(map(len, re.findall("`+", text)), default=0))
        self.out[start:] = [f"{mark}\n{text}\n{mark}\n\n"] if text.strip() else []
        self.pre = None


def read(path: Path) -> str:
    """Return a file's text as Markdown. Raises if the file cannot be read as its type."""
    suffix = path.suffix.lower()
    if suffix in TEXT:
        return path.read_text(encoding="utf-8-sig")
    if suffix in HTML:
        parser = _Html()
        parser.feed(path.read_text(encoding="utf-8-sig"))
        parser.close()
        return "".join(parser.out)
    if suffix == ".pdf" or suffix in OFFICE:
        try:
            from docling.document_converter import DocumentConverter  # ty: ignore[import-not-found]
        except ImportError:
            if suffix in OFFICE:
                raise ConfigError(
                    f'{suffix} files need Docling: pip install "mongodb-hybridrag[docling]"'
                ) from None
        else:
            return DocumentConverter().convert(path).document.export_to_markdown()
        from pypdf import PdfReader

        text = "\n\n".join(page.extract_text() for page in PdfReader(path).pages)
        if not text.strip():
            raise ConfigError(
                "this PDF has no text layer (a scan?); install the docling extra to read it"
            )
        return text
    raise ConfigError(f"{suffix or 'files without an extension'} is not supported")


def _heading(line: str) -> tuple[int, str, str] | None:
    """The level and text of a Markdown heading, and what is too long for a heading path.

    Closing marks only count after a space, so "C#" stays.
    """
    match = _HEADING.match(line)
    if not match:
        return None
    text = match[2].rstrip()
    bare = text.rstrip("#")
    if bare and bare[-1].isspace():
        text = bare.rstrip()
    if len(text) <= MAX_HEADING:
        return len(match[1]), text, ""
    end = text.rfind(" ", 0, MAX_HEADING + 1)
    end = end if end > 0 else MAX_HEADING
    return len(match[1]), text[:end].rstrip(), text[end:].strip()


def _lines(markdown: str) -> Iterator[tuple[str, tuple[int, str, str] | None]]:
    """Every line, with its heading if it is one. Lines inside a code block are not headings."""
    fence = ""
    for line in markdown.replace("\r\n", "\n").split("\n"):
        mark = _FENCE.match(line)
        if fence:
            # It ends at the same mark, at least as long and alone on its line.
            if mark and mark[1].startswith(fence) and not mark[2].strip():
                fence = ""
        elif mark and not (mark[1][0] == "`" and "`" in mark[2]):
            fence = mark[1]
        yield line, None if fence else _heading(line)


def _pieces(text: str, limit: int) -> list[str]:
    """Split text that is too long at the best boundary available: paragraph, line, sentence, word."""
    text = text.strip()
    if len(text) <= limit:
        return [text]
    for separator in ("\n\n", "\n", ". ", " "):
        parts = text.split(separator)
        if len(parts) > 1:
            break
    else:
        return [text[i : i + limit] for i in range(0, len(text), limit)]
    pieces, current = [], ""
    for i, part in enumerate(parts):
        part += separator if i < len(parts) - 1 else ""
        if current and len(current) + len(part) > limit:
            pieces.append(current)
            current = ""
        current += part
    pieces.append(current)
    return [small for piece in pieces for small in _pieces(piece, limit)]


def chunk(markdown: str, limit: int) -> list[Chunk]:
    """Split by heading, then by size. Each chunk starts with its heading path."""
    sections: list[tuple[int, str | None, list[str]]] = [(0, None, [])]
    trail: list[tuple[int, str]] = []
    for line, heading in _lines(markdown):
        if heading:
            level, text, rest = heading
            trail = [(n, t) for n, t in trail if n < level] + [(level, text)]
            sections.append((level, " > ".join(t for _, t in trail), [rest] if rest else []))
        else:
            sections[-1][2].append(line)
    chunks = []
    levels = [level for level, _, _ in sections[1:]] + [0]
    for (level, path, lines), following in zip(sections, levels, strict=True):
        body = "\n".join(lines).strip()
        if not body:
            # The path of a deeper heading repeats this one. Without one, this is the only place it can be found.
            if path and following <= level:
                chunks.append(Chunk(text=path, heading=path))
            continue
        for piece in _pieces(body, limit):
            if piece:
                text = f"{path}\n\n{piece}" if path else piece
                chunks.append(Chunk(text=text, heading=path))
    return chunks


def title_of(markdown: str) -> str | None:
    return next((heading[1] for _, heading in _lines(markdown) if heading), None)
