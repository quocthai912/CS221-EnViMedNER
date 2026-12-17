import json
import unittest

from envimedner.decoding import build_offset_map, decode_predictions, decode_tagged_text
from envimedner.resources import CROSS


class DecoderTests(unittest.TestCase):
    def test_offsets_and_first_piece(self):
        text = "  hóa  học EZH2."
        segmented = "hoá_học EZH2 ."
        sample = {
            "id": "test",
            "text": text,
            "segmented_text": segmented,
            "offset_map": build_offset_map(text, segmented),
        }
        result = decode_predictions(
            sample,
            [None, 0, 0, 1, 1, 1, 2, None],
            ["O", "B-T103", "O", "B-T017", "O", "O", "I-T038", "O"],
        )
        self.assertEqual(
            result["predicted_entities"],
            [
                {"start": 2, "end": 10, "text": "hóa  học", "label": "T103"},
                {"start": 11, "end": 15, "text": "EZH2", "label": "T017"},
            ],
        )
        self.assertEqual(result["invalid_bio_entities"][0]["text"], ".")
        with self.assertRaises(ValueError):
            build_offset_map("hóa", "họa")

    def test_recovery(self):
        result = decode_tagged_text("H&E: <CHEMICAL>aspirin</CHEMICAL> và <CHEMICAL>")
        self.assertFalse(result["format_valid"])
        self.assertEqual(
            result["entities"], [{"start": 5, "end": 12, "text": "aspirin", "label": "T103"}]
        )
        self.assertFalse(decode_tagged_text("<T017>x<T103>y</T017></T103>")["entities"])
        self.assertFalse(decode_tagged_text("<CHEMICAL>x")["entities"])
        empty = decode_tagged_text("Không có thẻ.")
        self.assertTrue(empty["format_valid"])
        self.assertFalse(empty["entities"])

    def test_outermost_and_aliases(self):
        result = decode_tagged_text(
            "<PROFESSIONAL_GROUP>a<T017>b</T017></PROFESSIONAL_GROUP>"
            "<BIOMEDICAL_DISCIPLINE>ab</BIOMEDICAL_DISCIPLINE>"
        )
        self.assertTrue(result["is_valid"])
        self.assertEqual(
            [(e["label"], e["start"]) for e in result["entities"]], [("T097", 0), ("T091", 2)]
        )

    def test_saved_samples(self):
        for path in (CROSS / "predictions").glob("*.jsonl"):
            with path.open(encoding="utf8") as file:
                for _ in range(5):
                    saved = json.loads(next(file))
                    decoded = decode_tagged_text(saved["generated_text"])
                    for key in ("text", "entities", "format_valid"):
                        self.assertEqual(decoded[key], saved[key], saved["id"])
