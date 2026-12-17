"""Read accepted tables and individual judgments without rescoring."""

import csv
from dataclasses import dataclass
from functools import cache

from .resources import CROSS, VI, read_json


@dataclass(frozen=True)
class Example:
    sample_id: str
    title: str
    source: str
    gold: dict
    note: str


VI_CASES = [
    (
        "abs2088_sent12",
        "Nhịp tim chậm",
        "xsmall nhận đúng cả ba cụm, tách riêng “điều trị” và tên thuốc “atropine”.",
    ),
    (
        "abs4147_sent07",
        "Bệnh tim mạch",
        "xsmall khớp cả năm thực thể, gồm ba nhóm dân cư và hai bệnh.",
    ),
    (
        "abs0816_sent11",
        "Chẩn đoán khi nhập viện",
        "xsmall lấy thiếu “đơn lẻ” ở lần chẩn đoán thứ hai và gán T037 cho “tổn thương thận cấp” thay vì T038.",
    ),
    (
        "abs0600_sent12",
        "Chuyển hóa adenosine",
        "xsmall tách “chuyển hóa adenosine” thành hai thực thể. Đáp án giữ cả cụm với mã T038.",
    ),
]
EN_CASES = [
    (
        "abs1172_sent11",
        "Voriconazole",
        "Cả M1 và M2 khớp nguyên văn và nhãn của hai thực thể dù cách dịch cả câu khác nhau.",
    ),
    (
        "abs2613_sent04",
        "COPD và PE",
        "Cả hai mô hình giữ đúng hai chữ viết tắt và gán cùng mã T038 như đáp án.",
    ),
    (
        "abs2088_sent12",
        "Điều trị bằng atropine",
        "M1 gộp thuốc vào cụm điều trị. M2 tách đúng “điều trị” và “atropine” như đáp án.",
    ),
    (
        "abs0600_sent12",
        "Chuyển hóa adenosine",
        "M1 gắn thừa nhãn cho “Nghiên cứu” đầu câu. M2 bỏ sót cụm nghiên cứu ở giữa câu.",
    ),
]


@cache
def sample_cases(english):
    cases = EN_CASES if english else VI_CASES
    wanted = {key for key, _, _ in cases}
    records = {
        r["sample_id"]: r
        for r in read_json(CROSS / "judge_inputs.json")["records"]
        if r["family"] == "NLLB" and r["setting"] == "M1" and r["sample_id"] in wanted
    }
    return {
        key: Example(
            key,
            title,
            records[key]["english_source"] if english else records[key]["gold"]["text"],
            records[key]["gold"],
            note,
        )
        for key, title, note in cases
    }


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
