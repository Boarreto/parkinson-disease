"""MkDocs hooks for external repository links and page descriptions.

The docs are written to work on GitHub, where ``../outputs/x.json`` is a valid relative link.
The site only contains docs/, so those links are rewritten to the file on the main branch.
"""

import re
from html.parser import HTMLParser
from textwrap import shorten

REPO = "https://github.com/VirusHacks/parkinson-disease/blob/main/"
_OUTSIDE = re.compile(r"\]\(\.\./([^)\s]+)\)")
_FENCE = re.compile(r" {0,3}(?P<marker>`{3,}|~{3,})(?P<info>.*)")
# A closing run must be exactly as long as the opening run.
_CODE_SPAN = re.compile(r"(?<![\\`])(`+)(?!`).*?(?<!`)\1(?!`)", re.DOTALL)
_VOID = frozenset(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    ]
)
_DESCRIPTION_LIMIT = 160


class _SummaryParser(HTMLParser):
    """Read the first non-empty top-level paragraph from rendered Markdown."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.parts = None
        self.summary = ""

    def handle_starttag(self, tag, attrs):
        if self.summary:
            return
        if tag == "p" and not self.stack:
            self.parts = []
        if tag == "br" and self.parts is not None:
            self.parts.append(" ")
        if tag not in _VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.summary or tag not in self.stack:
            return
        while self.stack.pop() != tag:
            pass
        if tag == "p" and self.parts is not None and not self.stack:
            self.summary = " ".join("".join(self.parts).split())
            self.parts = None

    def handle_data(self, data):
        if self.parts is not None:
            self.parts.append(data)


def extract_description(html):
    """Return a plain-text summary of at most 160 characters, or an empty string."""
    parser = _SummaryParser()
    parser.feed(html)
    parser.close()
    return shorten(parser.summary, width=_DESCRIPTION_LIMIT, placeholder="…")


def _rewrite_paragraph(text):
    def rewrite(prose):
        return _OUTSIDE.sub(lambda m: f"]({REPO}{m.group(1)})", prose)

    parts = []
    start = 0
    for span in _CODE_SPAN.finditer(text):
        parts.append(rewrite(text[start : span.start()]))
        parts.append(span.group())
        start = span.end()
    parts.append(rewrite(text[start:]))
    return "".join(parts)


def on_page_markdown(markdown, page, config, files):
    """Rewrite repository links outside code spans and fenced examples."""
    if page.file.src_uri.count("/"):  # pages are top-level in docs/
        return markdown

    output = []
    paragraph = []
    fence = None
    for line in markdown.splitlines(keepends=True):
        match = _FENCE.match(line)
        if fence is not None:
            output.append(line)
            # A closing fence must use the same marker and be at least as long.
            if match and match["marker"].startswith(fence) and not match["info"].strip():
                fence = None
            continue

        if match and (match["marker"].startswith("~") or "`" not in match["info"]):
            fence = match["marker"]
        if fence is not None or not line.strip():
            output.append(_rewrite_paragraph("".join(paragraph)))
            paragraph.clear()
            output.append(line)
        else:
            paragraph.append(line)
    output.append(_rewrite_paragraph("".join(paragraph)))
    return "".join(output)


def on_page_content(html, page, config, files):
    # MkDocs has already parsed front matter and rendered Markdown at this point.
    # Material reads page.meta.description when rendering the page template.
    if "description" not in page.meta:
        description = extract_description(html)
        if description:
            page.meta["description"] = description
    return html
