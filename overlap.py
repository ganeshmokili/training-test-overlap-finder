"""Compare training and test questions and save a review page that works offline."""

import argparse
import difflib
import re
from collections import Counter
from html import escape
from pathlib import Path
from string import Template

from banks import load
from model import DEFAULT_DIR, encode

TEMPLATE = Path(__file__).with_name("review_template.html")
WORD_THRESHOLD = 0.62
COSINE_THRESHOLD = 0.75
TOKENS = re.compile(r"\w+|[^\w\s]")
NEGATION = {"not", "never", "except", "without", "least", "false", "incorrect"}
NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()
NUMBERS = {word: str(i) for i, word in enumerate(NUMBER_WORDS)}
UNIT_NAMES = {
    "mm": "millimetre millimeter", "cm": "centimetre centimeter",
    "m": "metre meter", "km": "kilometre kilometer",
    "ms": "millisecond", "sec": "second", "min": "minute", "hr": "hour",
    "g": "gram", "kg": "kilogram", "l": "litre liter", "%": "percent",
}
UNITS = {unit: unit for unit in UNIT_NAMES}
for unit, names in UNIT_NAMES.items():
    for name in names.split():
        UNITS[name] = UNITS[name + "s"] = unit


def tokenize(text):
    return TOKENS.findall(text.casefold())


def lexical(a, b):
    """Sørensen-Dice overlap counts repeated tokens up to their shared frequency."""
    shared = Counter(a) & Counter(b)
    return 2 * shared.total() / (len(a) + len(b))


def quantities(tokens):
    return Counter(
        NUMBERS.get(word, word) for word in tokens
        if word in NUMBERS or any(char.isdigit() for char in word)
    )


def warnings(a, b):
    result = []
    left, right = Counter(a), Counter(b)
    if any(left[word] != right[word] for word in NEGATION):
        result.append("negation")
    if quantities(a) != quantities(b):
        result.append("number")
    units_a = Counter(UNITS[word] for word in a if word in UNITS)
    units_b = Counter(UNITS[word] for word in b if word in UNITS)
    if units_a != units_b:
        result.append("unit")
    return result


def candidates(train, test, mode="hybrid", folder=DEFAULT_DIR):
    if mode not in {"lexical", "semantic", "hybrid"}:
        raise ValueError(f"Unknown matching mode {mode!r}")
    vectors = None
    if mode != "lexical":
        vectors = encode([q.text for q in train + test], folder)
    left = [tokenize(q.text) for q in train]
    right = [tokenize(q.text) for q in test]
    hits = []
    for j, question in enumerate(test):
        for i, original in enumerate(train):
            word = lexical(left[i], right[j])
            cosine = None
            if vectors is not None:
                cosine = float(vectors[i] @ vectors[len(train) + j])
            word_match = mode != "semantic" and word >= WORD_THRESHOLD
            meaning_match = cosine is not None and cosine >= COSINE_THRESHOLD
            if not (word_match or meaning_match):
                continue

            flags = warnings(left[i], right[j])
            if original.uncertain or question.uncertain:
                flags.append("PDF boundary")
            hits.append({
                "train": original.id,
                "test": question.id,
                "left": original.text,
                "right": question.text,
                "origin": [original.source, question.source],
                "lexical": word,
                "semantic": cosine,
                "warnings": flags,
            })

    def order(hit):
        if mode == "semantic":
            score = hit["semantic"]
        else:
            score = max(hit["lexical"], hit["semantic"] or 0)
        return -score, hit["train"], hit["test"]

    return sorted(hits, key=order)


def highlight(original, other):
    a, b = original.split(), other.split()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    chunks = []
    for action, lo, hi, _, _ in matcher.get_opcodes():
        segment = escape(" ".join(a[lo:hi]))
        if segment:
            chunks.append(segment if action == "equal" else f"<mark>{segment}</mark>")
    return " ".join(chunks)


def render_pair(hit, index):
    train_id, test_id = escape(hit["train"]), escape(hit["test"])
    train_source, test_source = map(escape, hit["origin"])
    scores = [f"Word overlap {hit['lexical']:.2f}"]
    if hit["semantic"] is not None:
        scores.append(f"Cosine {hit['semantic']:.2f}")
    checks = ", ".join(escape(flag) for flag in hit["warnings"])
    warning = f'<span class="warning">Check {checks}</span>' if checks else ""
    return f"""
    <article data-train="{train_id}" data-test="{test_id}">
      <header><strong>Pair {index:02}</strong> {warning}</header>
      <div class="questions">
        <section>
          <h2>Training <code>{train_id}</code></h2>
          <p>{highlight(hit['left'], hit['right'])}</p>
          <small>{train_source}</small>
        </section>
        <section>
          <h2>Test <code>{test_id}</code></h2>
          <p>{highlight(hit['right'], hit['left'])}</p>
          <small>{test_source}</small>
        </section>
      </div>
      <footer>
        <small>{" · ".join(scores)}</small>
        <label>Decision
          <select aria-label="Decision for pair {index}">
            <option>Unreviewed</option>
            <option>Duplicate</option>
            <option>Distinct</option>
            <option>Needs context</option>
          </select>
        </label>
      </footer>
    </article>"""


def render(hits):
    template = Template(TEMPLATE.read_text(encoding="utf-8"))
    pairs = "".join(render_pair(hit, n) for n, hit in enumerate(hits, 1))
    return template.substitute(pairs=pairs, count=len(hits))


def check_output(path, train, test):
    if path.exists() and any(path.samefile(source) for source in (train, test, TEMPLATE)):
        raise ValueError("Choose a separate output file. The input banks and template are read-only.")
    if path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Use an .html file for --out.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--mode", choices=["lexical", "semantic", "hybrid"], default="hybrid")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--out", type=Path, default=Path("review.html"))
    args = parser.parse_args()
    try:
        check_output(args.out, args.train, args.test)
        hits = candidates(load(args.train), load(args.test), args.mode, args.model_dir)
        args.out.write_text(render(hits), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(hits)} pairs to review in {args.out}")


if __name__ == "__main__":
    main()
