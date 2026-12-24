"""Read question banks and keep a reference to each record or page range."""

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

QUESTION = re.compile(r"^(?:Q(?:uestion)?\s*)?(\d{1,4})[.):]\s+(.+)", re.I)
PAGE = re.compile(r"(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?", re.I)


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    source: str
    uncertain: bool = False


def content_lines(pages):
    """Skip repeated page furniture without dropping numbered questions."""
    lines = [[line.strip() for line in page.splitlines() if line.strip()] for page in pages]
    edges = Counter()
    for page in lines:
        # A one-line page counts once, even though its first and last lines coincide.
        edges.update({s.casefold() for s in page[:1] + page[-1:]})

    for number, page in enumerate(lines, 1):
        for i, line in enumerate(page):
            at_edge = i == 0 or i == len(page) - 1
            if at_edge and PAGE.fullmatch(line):
                continue
            if at_edge and edges[line.casefold()] >= 2 and not QUESTION.match(line):
                continue
            yield number, line


def parse_pages(pages, filename):
    rows = []
    pieces = []

    def finish_question():
        span = f"p. {start}" if start == end else f"pp. {start}-{end}"
        rows.append(Question(
            id=f"{len(rows) + 1}:{label}",
            text=" ".join(pieces),
            source=f"{filename}, {span}",
            uncertain=uncertain,
        ))

    for page, line in content_lines(pages):
        match = QUESTION.match(line)
        if match or not pieces:
            if pieces:
                finish_question()
            start = page
            label = match[1] if match else f"fragment-{page}"
            pieces = [match[2] if match else line]
            uncertain = match is None
        else:
            if page != end or pieces[-1].endswith("?"):
                uncertain = True
            pieces.append(line)
        end = page
    if pieces:
        finish_question()
    return rows


def read_csv(path):
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if header.count("id") != 1 or header.count("question") != 1:
            raise ValueError(f"{path.name} needs one id and one question column.")
        for index, row in enumerate(reader, 1):
            source = f"{path.name}, record {index}"
            if None in row:
                raise ValueError(f"{source} has extra fields. Quote questions containing commas.")
            key = (row["id"] or "").strip()
            text = (row["question"] or "").strip()
            if not key or not text:
                raise ValueError(f"{source} needs both an ID and a question.")
            if key in seen:
                raise ValueError(f"{source} repeats ID {key!r}.")
            seen.add(key)
            rows.append(Question(key, text, source))
    return rows


def load(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        for n, text in enumerate(pages, 1):
            if not text.strip():
                raise ValueError(f"{path.name}, page {n} has no text. Check for a scan or blank page.")
        rows = parse_pages(pages, path.name)
    elif path.suffix.lower() == ".csv":
        rows = read_csv(path)
    else:
        raise ValueError("Use a PDF or CSV input.")
    if not rows:
        raise ValueError(f"No questions found in {path.name}.")
    return rows
