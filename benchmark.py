"""Compare three matching rules against the labelled pairs in examples/."""

import argparse
import json
from pathlib import Path

from banks import load
from model import DEFAULT_DIR
from overlap import COSINE_THRESHOLD, WORD_THRESHOLD, candidates

EXAMPLES = Path(__file__).resolve().parent / "examples"
# e01 to e10 are paraphrases or copies of t01 to t10, respectively.
GOLD = {(f"t{i:02}", f"e{i:02}") for i in range(1, 11)}
# Each pair below looks similar but requires a different answer.
TRAPS = {
    ("t02", "e11"),  # dissolve / not dissolve
    ("t04", "e12"),  # cm / km
    ("t01", "e13"),  # two / three hours
    ("t09", "e14"),  # freezing / boiling
    ("t11", "e15"),  # hexagon / pentagon
    ("t12", "e16"),  # median / mean
}


def measure(hits):
    pairs = {(hit["train"], hit["test"]) for hit in hits}
    return {
        "duplicates_found": len(pairs & GOLD),
        "duplicates_total": len(GOLD),
        "false_alerts": len(pairs - GOLD),
        "candidates": len(pairs),
        "hard_negatives_flagged_for_review": len(pairs & TRAPS),
        "missed_pairs": sorted(GOLD - pairs),
    }


def benchmark(folder):
    train = load(EXAMPLES / "train.csv")
    test = load(EXAMPLES / "test.csv")
    # Hybrid is the union of the other two sets. Encode the questions once.
    hits = candidates(train, test, "hybrid", folder)
    return {
        "lexical": measure(hit for hit in hits if hit["lexical"] >= WORD_THRESHOLD),
        "semantic": measure(hit for hit in hits if hit["semantic"] >= COSINE_THRESHOLD),
        "hybrid": measure(hits),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    print(json.dumps(benchmark(parser.parse_args().model_dir), indent=2))
