"""Find cross-split candidates and produce an offline human review page."""
import argparse
from collections import Counter
import difflib
import html
import json
from pathlib import Path
import re

from banks import load
from model import DEFAULT_DIR, encode

TOKENS = re.compile(r"\w+|[^\w\s]", re.UNICODE)
NEGATION = {"not", "never", "except", "without", "least", "false", "incorrect"}
UNITS = set("mm cm m km ms seconds minutes hours grams kg litres meters kilograms percent %".split())


def tokenize(text):
    return TOKENS.findall(text.casefold())


def lexical(a, b):
    first, second = Counter(a), Counter(b)
    return 2 * sum((first & second).values()) / (len(a) + len(b))


def warnings(a, b):
    result = []
    for label, match in [("negation", lambda word: word in NEGATION),
                         ("number", lambda word: any(c.isdigit() for c in word)),
                         ("unit", lambda word: word in UNITS)]:
        if Counter(filter(match, a)) != Counter(filter(match, b)):
            result.append(label)
    return result


def candidates(train, test, mode="hybrid", folder=DEFAULT_DIR):
    vectors = None
    if mode != "lexical":
        vectors = encode([q.text for q in train + test], folder)
    left = [tokenize(q.text) for q in train]
    right = [tokenize(q.text) for q in test]
    hits = []
    for j, b in enumerate(test):
        for i, a in enumerate(train):
            word = lexical(left[i], right[j])
            semantic = float(vectors[i] @ vectors[len(train)+j]) if vectors is not None else None
            if ((mode != "semantic" and word >= 0.62) or (semantic is not None and semantic >= 0.75)):
                hits.append({"train": a.id, "test": b.id, "left": a.text, "right": b.text,
                             "origin": [a.source, b.source], "lexical": round(word, 4),
                             "semantic": round(semantic, 4) if semantic is not None else None,
                             "warnings": warnings(left[i], right[j]) +
                             (["check PDF boundaries"] if a.uncertain or b.uncertain else [])})
    return sorted(hits, key=lambda h: (-max(h["lexical"], h["semantic"] or 0), h["train"], h["test"]))


def highlight(original, other):
    a, b = original.split(), other.split()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    chunks = []
    for action, lo, hi, _, _ in matcher.get_opcodes():
        segment = html.escape(" ".join(a[lo:hi]))
        if segment:
            chunks.append(segment if action == "equal" else f"<mark>{segment}</mark>")
    return " ".join(chunks)


def render(hits):
    cards = []
    for h in hits:
        sources = " · ".join(html.escape(s) for s in h["origin"])
        risk = ", ".join(h["warnings"]) or "none"
        cards.append(f'''<article data-train="{html.escape(h['train'], quote=True)}" data-test="{html.escape(h['test'], quote=True)}">
<small>{sources}</small><div><p><b>Training</b><br>{highlight(h['left'],h['right'])}</p>
<p><b>Test</b><br>{highlight(h['right'],h['left'])}</p></div>
<small>Lexical {h['lexical']:.2f} · Semantic {h['semantic']} · Checks: {risk}</small>
<label>Decision <select><option>Unreviewed</option><option>Duplicate</option><option>Distinct</option><option>Needs context</option></select></label></article>''')
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Overlap review</title><style>body{max-width:900px;margin:40px auto;padding:0 18px;background:#f4f7f6;color:#183b39;font:16px/1.5 system-ui}article{background:white;border:1px solid #c4d8d1;padding:18px;margin:14px 0;border-radius:8px}article div{display:grid;grid-template-columns:1fr 1fr;gap:16px}mark{background:#ffebaa}label{display:block;margin:10px 0}button,select{padding:6px} @media(max-width:600px){article div{display:block}}</style>
<h1>Cross-split question review</h1><p>Review the highlighted differences. Export decisions before closing this page.</p>
<button id="save">Export decisions</button>''' + f"<p>{len(hits)} candidate pairs</p>" + "".join(cards) + '''
<script>document.querySelector('#save').onclick=()=>{
const records=Array.from(document.querySelectorAll('article'),a=>({train:a.dataset.train,test:a.dataset.test,decision:a.querySelector('select').value}));
const url=URL.createObjectURL(new Blob([JSON.stringify(records,null,2)],{type:'application/json'}));
const link=document.createElement('a');link.href=url;link.download='decisions.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--mode", choices=["lexical","semantic","hybrid"], default="hybrid")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--out", type=Path, default=Path("review.html"))
    args = parser.parse_args()
    hits = candidates(load(args.train), load(args.test), args.mode, args.model_dir)
    args.out.write_text(render(hits), encoding="utf8")
    print(f"{len(hits)} candidates for human review in {args.out}")


if __name__ == "__main__":
    main()
