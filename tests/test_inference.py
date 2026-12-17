"""Targeted runtime checks. Only the opt-in cases generate predictions."""

import json
import os
import unittest

from envimedner.inference import GEN, PREFIX, InputError, check_length, predict
from envimedner.resources import CROSS, SMALL


class InputTests(unittest.TestCase):
    def test_empty(self):
        for mode in [SMALL, "M1", "M2", "both"]:
            with self.assertRaises(InputError):
                predict(" \n ", mode)

    def test_limits(self):
        check_length(256, GEN["max_source_tokens"], "M1")
        with self.assertRaises(InputError):
            check_length(257, GEN["max_source_tokens"], "M2")
        with self.assertRaises(InputError):
            predict("a" * 10001, SMALL)
        self.assertEqual(PREFIX["translation"], "")
        self.assertEqual(PREFIX["ner_vi"], "recognize Vietnamese named entities: ")


@unittest.skipUnless(os.getenv("EXPLORER_LIVE") == "1", "Requires local model files")
class LocalModelTests(unittest.TestCase):
    def test_encoded_length(self):
        for mode, word in [(SMALL, "thuốc "), ("M1", "aspirin "), ("M2", "aspirin ")]:
            with self.assertRaisesRegex(InputError, "đơn vị mã hóa"):
                predict(word * 550, mode)

    def test_real_models(self):
        vi = predict("Bệnh nhân được điều trị bằng aspirin sau nhồi máu cơ tim.", SMALL)
        pair = predict(
            "Our study may benefit further research on adenosine metabolism for the treatment of sepsis.",
            "both",
        )
        self.assertEqual([r["mode"] for r in pair], ["M1", "M2"])
        self.assertTrue(pair[1]["translation_text"])
        for result in pair:
            filename = f"nllb_{result['mode'].lower()}_mini-test.jsonl"
            with (CROSS / "predictions" / filename).open(encoding="utf8") as file:
                expected = next(r for r in map(json.loads, file) if r["id"] == "abs0600_sent12")
            for field in ("generated_text", "text", "entities", "translation_text"):
                self.assertEqual(result.get(field), expected.get(field))
        self.assertEqual(vi[0]["source"], vi[0]["text"])
        for result in vi + pair:
            print(
                result["mode"],
                result["device"],
                round(result["seconds"], 2),
                result["text"],
                result["entities"],
                result["warnings"],
                flush=True,
            )
            self.assertTrue(result["entities"])
            for entity in result["entities"]:
                self.assertEqual(result["text"][entity["start"] : entity["end"]], entity["text"])
