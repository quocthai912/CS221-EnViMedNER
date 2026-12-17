import csv
import json
import tempfile
import unittest
from pathlib import Path

from envimedner.decoding import VALID_TAGS, decode_tagged_text
from envimedner.experiments import examples, judgments, translation_scores, vietnamese_scores
from envimedner.output import NAMES, export, render


class OutputTests(unittest.TestCase):
    def test_review_groups_and_flags(self):
        from envimedner.app import review_examples

        records = examples()
        html = review_examples(records)
        self.assertEqual(html.count("<details"), len({r["sample_id"] for r in records}))
        self.assertEqual(html.count("<article>"), len(records))
        self.assertEqual(html.count("Cần rà soát"), sum(r["needs_review"] for r in records))
        self.assertEqual(html.count('class="verdict '), sum(len(judgments(r)) for r in records))

    def test_saved_tables(self):
        self.assertEqual(len(vietnamese_scores()), 4)
        self.assertEqual(
            {row[0] for row in translation_scores()}, {"NLLB-M1", "NLLB-M2", "umT5-M1", "umT5-M2"}
        )
        labels = {row[-1] for r in examples() for row in judgments(r)}
        self.assertTrue({"Đúng", "Sai nhãn", "Bỏ sót"} <= labels)

    def test_render_and_export(self):
        self.assertEqual(VALID_TAGS, set(NAMES))
        raw = "<T103>aspirin</T103> và <T017>tim</T017>"
        record = {
            **decode_tagged_text(raw),
            "mode": "M1",
            "source": "=1+1",
            "generated_text": raw,
            "seconds": 0.1,
            "device": "cpu",
            "loading_seconds": 0,
            "warnings": [],
        }
        html = render([record], ["T103"])
        self.assertIn("Chất hóa học", html)
        self.assertNotIn("Cấu trúc giải phẫu", html)
        self.assertIn("&lt;T103&gt;", html)
        for cleared in ([], None):
            restored = render([record], cleared)
            self.assertEqual(restored.count("<mark "), 2)
            self.assertIn("Cấu trúc giải phẫu", restored)
        with tempfile.TemporaryDirectory() as folder:
            data, sheet = export([record], folder)
            result = json.loads(Path(data).read_text(encoding="utf8"))[0]
            self.assertEqual(result["entities"][1]["text"], "tim")
            with Path(sheet).open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["source"], "'=1+1")
            self.assertEqual(rows[1]["type_vi"], "Cấu trúc giải phẫu")
            self.assertEqual(rows[1]["start"], "11")
