import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from banks import Question, load, parse_pages
from benchmark import EXAMPLES, measure
from overlap import candidates, check_output, render, tokenize, warnings


class BankTests(unittest.TestCase):
    def test_repeated_headers_and_cross_page_question(self):
        pages = [
            "Exam Guide\n1. Why does a plant\nPage 1",
            "Exam Guide\nneed sunlight?\n2. Name a tree.\nPage 2",
        ]
        rows = parse_pages(pages, "demo.pdf")
        self.assertEqual([q.text for q in rows], ["Why does a plant need sunlight?", "Name a tree."])
        self.assertTrue(rows[0].uncertain)
        self.assertIn("1-2", rows[0].source)
        self.assertFalse(rows[1].uncertain)

    def test_unmarked_line_after_question_flagged(self):
        rows = parse_pages(["1. Is it blue?\nName two examples."], "q.pdf")
        self.assertTrue(rows[0].uncertain)

    def test_standalone_number_in_the_middle_is_content(self):
        rows = parse_pages(["1. What is\n12\nplus 6?"], "math.pdf")
        self.assertEqual(rows[0].text, "What is 12 plus 6?")

    def test_pdf_fixture_retains_complete_question(self):
        rows = load(EXAMPLES / "split-question.pdf")
        split = [q for q in rows if q.uncertain]
        self.assertEqual([q.text for q in split], ["How many minutes are in two hours?"])
        self.assertIn("pp. 1-2", split[0].source)
        self.assertEqual(rows[-1].text, "Name a musical instrument.")
        self.assertFalse(any("Practice questions" in q.text for q in rows))

    def test_bad_csv_reports_the_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "questions.csv"
            for row in ("a,What?", "b", "b,What, exactly?", ",Question"):
                with self.subTest(row=row):
                    path.write_text(f"id,question\na,Why?\n{row}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "record 2"):
                        load(path)

    def test_protects_both_input_banks(self):
        train = EXAMPLES / "train.csv"
        test = EXAMPLES / "test.csv"
        for path in (train, test):
            with self.assertRaisesRegex(ValueError, "separate output"):
                check_output(path, train, test)


class MatchingTests(unittest.TestCase):
    def test_negation_unit_and_number(self):
        flags = warnings(tokenize("do not use 5 kg"), tokenize("do use 6 grams"))
        self.assertEqual(flags, ["negation", "number", "unit"])

    def test_number_words_and_unit_spellings(self):
        self.assertEqual(warnings(tokenize("two hours"), tokenize("three hours")), ["number"])
        self.assertEqual(warnings(tokenize("15 cm"), tokenize("fifteen centimetres")), [])
        self.assertEqual(warnings(tokenize("15 cm"), tokenize("15 km")), ["unit"])

    def test_offline_word_matching(self):
        train, test = load(EXAMPLES / "train.csv"), load(EXAMPLES / "test.csv")
        with patch("overlap.encode") as encoder:
            hits = candidates(train, test, "lexical")
            encoder.assert_not_called()
        report = measure(hits)
        self.assertEqual((report["duplicates_found"], report["false_alerts"]), (2, 8))
        self.assertNotIn("Cosine", render(hits))

    def test_semantic_mode_sorts_by_cosine_even_if_word_order_disagrees(self):
        train = [Question("a", "Exact wording", "bank"), Question("b", "Same idea", "bank")]
        test = [Question("c", "Exact wording", "test")]
        vectors = np.array([[0.8, 0.6], [1.0, 0.0], [1.0, 0.0]])
        with patch("overlap.encode", return_value=vectors):
            hits = candidates(train, test, "semantic")
        self.assertEqual([hit["train"] for hit in hits], ["b", "a"])

    def test_html_escapes_text_ids_and_sources(self):
        questions = [Question('x"y', "Is <script>alert(0)</script> valid?", "<sample>")]
        page = render(candidates(questions, questions, "lexical"))
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("x&quot;y", page)
        self.assertIn("&lt;sample&gt;", page)
        self.assertNotIn("<script>alert", page)


if __name__ == "__main__":
    unittest.main()
