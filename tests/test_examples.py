import json
import unittest

from envimedner.experiments import sample_cases
from envimedner.resources import CROSS, VI, read_json


class ExampleTests(unittest.TestCase):
    def test_curated_inputs_and_outcomes(self):
        references = {
            row["sample_id"]: row
            for row in read_json(CROSS / "judge_results.json")["records"]
            if row["family"] == "NLLB" and row["setting"] == "M1"
        }
        with (VI / "predictions/vipubmeddeberta-xsmall_mini-test.jsonl").open(encoding="utf8") as f:
            predictions = {r["id"]: r["predicted_entities"] for r in map(json.loads, f)}
        for english in [False, True]:
            cases = sample_cases(english)
            self.assertEqual(len(cases), 4)
            for index, (key, case) in enumerate(cases.items()):
                reference = references[key]
                self.assertEqual(case.gold["text"], reference["gold"]["text"])
                self.assertEqual(
                    case.source,
                    reference["english_source"] if english else reference["gold"]["text"],
                )
                if not english:
                    gold = [
                        {k: v for k, v in entity.items() if k != "id"}
                        for entity in case.gold["entities"]
                    ]
                    self.assertEqual(gold == predictions[key], index < 2)
                else:

                    def mention_pairs(items):
                        return sorted((e["text"], e["label"]) for e in items)

                    for mode in ("m1", "m2"):
                        with (CROSS / f"predictions/nllb_{mode}_mini-test.jsonl").open(
                            encoding="utf8"
                        ) as f:
                            saved = next(r for r in map(json.loads, f) if r["id"] == key)
                        matched = mention_pairs(saved["entities"]) == mention_pairs(
                            case.gold["entities"]
                        )
                        self.assertEqual(matched, index < 2 or (index == 2 and mode == "m2"))
