"""Read question banks while retaining stable IDs and source page ranges."""
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    source: str
    uncertain: bool = False


NUMBER = re.compile(r"^(?:Q(?:uestion)?\s*)?(\d{1,4})[.):]\s+(.*)", re.I)


def parse_pages(pages, filename):
    lines = [[line.strip() for line in page.splitlines() if line.strip()] for page in pages]
    def edge_key(line):
        return re.sub(r"\b\d+\b", "#", line.lower())
    edges = Counter(key for page in lines for key in
                    {edge_key(s) for s in page[:1]+page[-1:] if not NUMBER.match(s)})
    records = []
    current = None
    for page_no, page in enumerate(lines, 1):
        for index, line in enumerate(page):
            if re.fullmatch(r"(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?", line, re.I):
                continue
            if index in {0, len(page)-1} and edges[edge_key(line)] >= 2 and not NUMBER.match(line):
                continue
            match = NUMBER.match(line)
            if match or current is None:
                current = {"id": match[1] if match else f"fragment-{page_no}-{index+1}",
                           "pieces": [], "start": page_no, "end": page_no, "uncertain": not match}
                records.append(current)
            elif page_no != current["end"]:
                current["uncertain"] = True
            if not match and current["pieces"] and current["pieces"][-1].endswith("?"):
                current["uncertain"] = True
            current["pieces"].append(match[2] if match else line)
            current["end"] = page_no
    return [Question(f"{i+1}:{r['id']}", " ".join(r["pieces"]),
                     f"{filename}, pp. {r['start']}-{r['end']}", r["uncertain"]) for i, r in enumerate(records)]


def load(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        if not pages or any(not page.strip() for page in pages):
            raise ValueError(f"{path.name} has an empty or image-only page. Supply a text PDF or CSV.")
        rows = parse_pages(pages, path.name)
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"id", "question"} <= set(reader.fieldnames or []):
                raise ValueError("CSV requires id and question columns")
            rows = [Question(r["id"].strip(), r["question"].strip(), f"{path.name}, record {i}")
                    for i, r in enumerate(reader, 1)]
    else:
        raise ValueError("Use a PDF or CSV input.")
    if not rows or any(not r.id or not r.text for r in rows) or len({r.id for r in rows}) != len(rows):
        raise ValueError("Each bank needs nonempty questions and unique, nonempty IDs.")
    return rows
