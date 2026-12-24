# Training–Test Overlap Finder

| Training question | Test question |
| --- | --- |
| Convert a length of 15 **cm** to metres. | Convert a length of 15 **km** to metres. |

The two questions have a cosine similarity of **0.90**. Their answers differ by a factor of 100,000. This is why the script puts likely matches in a review page and leaves the decision to the reviewer.

## Compare two question banks

For a first pass, use Python 3.12 and the two CSV files in [examples](examples). Word matching runs with the standard library alone.

```sh
python overlap.py examples/train.csv examples/test.csv --mode lexical
```

Open `review.html` in a browser. Each pair shows the original wording, highlighted edits and the two source records. Mark a pair **Duplicate**, **Distinct** or **Needs context**. Filter by decision to find the remaining work. **Export decisions** saves every pair to `decisions.json`, including any hidden by the filter. Save before closing the page.

### Find paraphrases

Install the dependencies in a virtual environment and download the [MiniLM encoder](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9) once.

```sh
python -m pip install -r requirements.txt
python model.py
python overlap.py examples/train.csv examples/test.csv --mode semantic
```

The encoder runs locally. Only `model.py` downloads the model files. The default mode, `hybrid`, keeps a pair if either word overlap reaches 0.62 or cosine similarity reaches 0.75.

### Read a PDF

```sh
python overlap.py examples/train.csv examples/split-question.pdf --out pdf-review.html
```

In [the sample PDF](examples/split-question.pdf), the question about minutes starts on one page and ends on the next. The review shows both page numbers and flags the boundary. Check the source if a page has multiple columns or unusual numbering.

For your own files, use a CSV with unique `id` values and a `question` column, or a text PDF with numbered questions such as `1. What is ...?`. Scans need OCR first. Each question in one bank is compared with every question in the other, so start with small banks.

## Which matches were worth reviewing?

`python benchmark.py` compares 12 training questions with 20 test questions. Of the 240 possible pairs, [ten are marked as duplicates](benchmark.py). Six others deliberately change the answer while keeping much of the wording.

| Method | Duplicates found | False alerts | Pairs to review |
| --- | ---: | ---: | ---: |
| Word overlap | 2 of 10 | 8 | 10 |
| MiniLM | 8 of 10 | 4 | 12 |
| Either method | 8 of 10 | 8 | 16 |

MiniLM alone gave the shortest list that still caught eight duplicates. Adding word matches meant checking four extra pairs without finding another duplicate. Both methods missed the paraphrases about solubility and returning website visitors. The thresholds are starting points for this small example.

Run `python -m unittest -v` to check parsing, score ordering, change warnings and the review page without downloading the encoder.
