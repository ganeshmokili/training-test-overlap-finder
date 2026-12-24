from pathlib import Path
import tempfile
import unittest
from banks import load, parse_pages
from overlap import candidates, render, tokenize, warnings


class OverlapTests(unittest.TestCase):
    def test_negation_unit_and_number(self):
        self.assertEqual(warnings(tokenize("do not use 5 kg"), tokenize("do use 6 grams")),
                         ["negation", "number", "unit"])

    def test_pdf_headers_and_cross_page_question(self):
        q = parse_pages(["Exam Guide\n1. Why does a plant\nPage 1",
                         "Exam Guide\nneed sunlight?\n2. Name a tree.\nPage 2"], "demo.pdf")
        self.assertEqual([x.text for x in q], ["Why does a plant need sunlight?", "Name a tree."])
        self.assertTrue(q[0].uncertain)
        self.assertIn("1-2", q[0].source)

    def test_unmarked_line_after_question_flagged(self):
        self.assertTrue(parse_pages(["1. Is it blue?\nName two examples."], "q.pdf")[0].uncertain)

    def test_real_pdf_fixture(self):
        path = Path(__file__).parent / "examples" / "split-question.pdf"
        q = load(path)
        self.assertEqual(q[0].text, "How many minutes are in two hours?")
        self.assertTrue(q[0].uncertain)
        self.assertEqual(len(q), 3)

    def test_duplicate_csv_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bank.csv"
            path.write_text("id,question\na,X\na,Y\n")
            with self.assertRaises(ValueError):
                load(path)

    def test_render_keeps_source_inert(self):
        q = parse_pages(["1. Is <script>alert(0)</script> valid?"], "x.pdf")
        html = render(candidates(q, q, "lexical"))
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>alert", html)


if __name__ == "__main__":
    unittest.main()
