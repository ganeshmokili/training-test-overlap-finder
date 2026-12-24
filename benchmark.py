"""Score candidate generation against the authored demonstration pairs."""
import argparse
from pathlib import Path
import json
from banks import load
from model import DEFAULT_DIR
from overlap import candidates

ROOT = Path(__file__).resolve().parent
# Each of the first ten test items asks the same question as its numbered training item.
# All other cross-bank pairs are distinct, including the six near-identical distractors.
GOLD = {(f"t{i:02}", f"e{i:02}") for i in range(1, 11)}
TRAPS = {("t02", "e11"), ("t04", "e12"), ("t01", "e13"),
         ("t09", "e14"), ("t11", "e15"), ("t12", "e16")}


def measure(hits):
    pairs = {(h["train"], h["test"]) for h in hits}
    return {"duplicates_found": len(pairs & GOLD), "duplicates_total": len(GOLD),
            "false_alerts": len(pairs - GOLD), "candidates": len(pairs),
            "hard_negatives_flagged_for_review": len(pairs & TRAPS),
            "missed_pairs": sorted(GOLD - pairs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    train, test = [load(ROOT / "examples" / f"{s}.csv") for s in ("train", "test")]
    print(json.dumps({m: measure(candidates(train, test, m, args.model_dir))
                      for m in ("lexical", "semantic", "hybrid")}, indent=2))
