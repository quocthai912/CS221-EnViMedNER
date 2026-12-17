"""Read accepted tables and individual judgments without rescoring."""

import csv

from .resources import CROSS, VI, read_json


def rows(directory, filename):
    with (directory / filename).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def vietnamese_scores():
    paper = {
        (r["Model"], r["Split"]): r["Paper"]
        for r in rows(VI, "paper_comparison.csv")
        if r["Metric"] == "micro_f1"
    }
    return [
        [
            r["Model"],
            r["Split"],
            r["Samples"],
            r["Excluded"],
            r["Precision"],
            r["Recall"],
            r["Micro-F1"],
            paper[r["Model"], r["Split"]],
            r["Macro-F1"],
        ]
        for r in rows(VI, "evaluation_summary.csv")
    ]


def translation_scores():
    paper = {
        (r["Family"], r["Setting"], r["Metric"]): r["Paper"]
        for r in rows(CROSS, "paper_comparison.csv")
    }
    results = []
    for row in rows(CROSS, "evaluation_summary.csv"):
        key = row["family"], row["setting"]
        results.append(
            [
                "-".join(key),
                row["samples"],
                row["bleu"],
                paper[*key, "BLEU"],
                row["exact_text_micro_f1"],
                paper[*key, "Exact F1"],
                row["judge_micro_f1"],
                paper[*key, "Judge-F1"],
                row["needs_review_samples"],
            ]
        )
    return results


def examples():
    records = read_json(CROSS / "judge_results.json")["records"]
    # Keep the same short source across M1 and M2 for side-by-side inspection.
    return [
        r
        for r in records
        if r["family"] == "NLLB" and r["sample_id"] in ("abs0541_sent10", "abs0600_sent12")
    ]


def judgments(record):
    gold = {e["id"]: e for e in record["gold"]["entities"]}
    predicted = {e["id"]: e for e in record["prediction"]["entities"]}

    def describe(entity):
        return f"{entity['text']} · {entity['label']}"

    output = []
    for match in record["matches"]:
        verdict = "Đúng"
        if not match["label_correct"]:
            verdict = "Sai nhãn"
        elif not match["meaning_correct"]:
            verdict = "Sai nghĩa"
        output.append(
            [describe(gold[match["gold_id"]]), describe(predicted[match["pred_id"]]), verdict]
        )
    output.extend([describe(gold[i]), "—", "Bỏ sót"] for i in record["unmatched_gold_ids"])
    output.extend(
        ["—", describe(predicted[i]), "Dự đoán thừa"] for i in record["unmatched_pred_ids"]
    )
    return output
