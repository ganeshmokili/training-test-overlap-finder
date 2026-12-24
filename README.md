# Training–Test Overlap Finder

Review question pairs that may have leaked from a training bank into a test bank. The Python tool loads CSVs or numbered questions from text PDFs, combines word overlap with a local sentence encoder, and writes an interactive HTML review. The original banks are read-only inputs.

## Try it

Use Python 3.12 in a virtual environment. The bundled examples include a three-question PDF with a question split across two pages.

```sh
python -m pip install -r requirements.txt
python model.py
python overlap.py examples/train.csv examples/test.csv --out review.html
python overlap.py examples/train.csv examples/split-question.pdf --out pdf-review.html
python benchmark.py
python -m unittest -v
```

Open the HTML in a browser. Each candidate shows the two texts, highlighted edits, page or record references, scores and warnings. Choose a decision for each pair and export the JSON before closing the page. For a quick offline pass without model files, supply `--mode lexical`.

For your own CSV, use a unique `id` and a nonempty `question` column in each bank. For PDFs, use selectable text and numbered questions such as `1. Question`. Use the page references to inspect uncertain boundaries. Image-only pages need OCR before import.

## Measured results

The authored example contains 12 training questions and 20 test questions, giving 240 possible pairs. Ten pairs are labeled duplicates and six deliberately similar pairs have different answers. All other cross-bank pairs are labeled distinct. The figures below measure candidate generation before human review.

| Method | Duplicates found | False alerts | Pairs to review |
| --- | ---: | ---: | ---: |
| Word overlap | 2 / 10 | 8 | 10 |
| MiniLM embeddings | 8 / 10 | 4 | 12 |
| Either method | 8 / 10 | 8 | 16 |

On this small fixture, embeddings alone found the same eight duplicates with four fewer false alerts. Both semantic modes missed the paraphrases about solubility and returning website visitors. Thresholds are fixed at 0.62 word overlap and 0.75 cosine similarity. Evaluate a separate, representative bank before relying on either threshold.

## Three failure modes

1. **A changed word reverses the answer.** The tool highlights word-level edits and flags changed negations, digit sequences and common units. A reviewer decides whether each candidate is a duplicate. Every deliberate near-miss was surfaced by the combined method, making human review important.
2. **A paraphrase shares few words.** A pinned, quantized MiniLM sentence encoder runs locally using ONNX Runtime. The benchmark reports misses and false alerts for word, embedding and combined matching separately.
3. **PDF structure looks like content.** Repeated page-edge headers and page numbers are filtered. Cross-page continuations retain their page range and receive a boundary warning. A real, two-page fixture exercises extraction in the test suite. Multi-column pages and unusual numbering may still require manual cleanup.

The pairwise search is designed for small banks. Scores are similarity measures. The HTML and exported decisions work offline after the initial model download.

## Model and reproducibility

`model.py` downloads the tokenizer and quantized ONNX weights at a fixed revision on first setup. Question texts remain on the machine. GitHub Actions runs the tests and the demonstration benchmark on pushes and pull requests. [MiniLM ONNX model](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9)
