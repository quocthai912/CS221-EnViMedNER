"""Render escaped text and export complete, unfiltered predictions."""

import csv
import json
import tempfile
from html import escape
from pathlib import Path

NAMES = {
    "T005": "Vi-rút",
    "T007": "Vi khuẩn",
    "T017": "Cấu trúc giải phẫu",
    "T022": "Hệ cơ quan",
    "T031": "Chất trong cơ thể",
    "T033": "Phát hiện",
    "T037": "Chấn thương hoặc ngộ độc",
    "T038": "Chức năng sinh học",
    "T058": "Hoạt động chăm sóc sức khỏe",
    "T062": "Hoạt động nghiên cứu",
    "T074": "Thiết bị y tế",
    "T082": "Khái niệm không gian",
    "T091": "Nghề hoặc chuyên ngành y sinh",
    "T092": "Tổ chức",
    "T097": "Nhóm nghề nghiệp",
    "T098": "Nhóm dân cư",
    "T103": "Chất hóa học",
    "T168": "Thực phẩm",
    "T170": "Sản phẩm trí tuệ",
    "T201": "Thuộc tính lâm sàng",
    "T204": "Sinh vật nhân thực",
}
HUES = dict(
    zip(
        NAMES,
        (
            344,
            85,
            213,
            26,
            185,
            274,
            4,
            158,
            38,
            252,
            194,
            66,
            134,
            315,
            15,
            295,
            228,
            100,
            50,
            328,
            120,
        ),
        strict=True,
    )
)


def table(headers, rows):
    def cell(header, v):
        if header == "Kết quả":
            tone = "correct" if v == "Đúng" else "incorrect"
            return f'<td><span class="verdict {tone}">{escape(v)}</span></td>'
        if v in HUES:
            return f'<td><span class="code" style="--h:{HUES[v]}">{v}</span></td>'
        return f"<td>{escape(str(v))}</td>"

    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(cell(h, v) for h, v in zip(headers, row, strict=True)) + "</tr>"
        for row in rows
    )
    return f'<div class="gridbox"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def highlight(result, labels):
    text = result["text"]
    entities = [e for e in result["entities"] if not labels or e["label"] in labels]
    parts = []
    cursor = 0
    rows = []
    for entity in entities:
        start, end, code = entity["start"], entity["end"], entity["label"]
        if start < cursor or text[start:end] != entity["text"]:
            raise ValueError("Invalid entity offsets")
        parts.append(escape(text[cursor:start]))
        parts.append(
            f'<mark style="--h:{HUES[code]}" title="{NAMES[code]}">'
            f"{escape(entity['text'])}<b>{code}</b></mark>"
        )
        cursor = end
        rows.append([entity["text"], code, NAMES[code], start, end])
    parts.append(escape(text[cursor:]))
    count = (
        f"{len(rows)} thực thể"
        if not labels
        else f"{len(rows)} / {len(result['entities'])} thực thể"
    )
    details = table(["Thực thể", "Mã", "Loại", "Bắt đầu", "Kết thúc"], rows) if rows else ""
    return f'<div class="passage">{"".join(parts)}</div><p class="count">{count}</p>{details}'


def render(results, labels=None):
    panels = []
    for result in results:
        title = result["mode"]
        if title in {"M1", "M2"}:
            title = "NLLB-" + title
        loading = result["loading_seconds"]
        timing = f"{result['seconds']:.2f} giây · {result['device']}"
        if loading:
            timing += f" · gồm {loading:.2f} giây nạp trọng số"
        body = f'<div class="heading"><strong>{title}</strong><span>{timing}</span></div>'
        for warning in result["warnings"]:
            body += f'<p class="notice">{escape(warning)}</p>'
        if result.get("generated_text") is not None:
            body += "<h4>Bản dịch sau giải mã</h4>"
        if not result["entities"]:
            body += '<p class="notice">Không tìm thấy thực thể hợp lệ.</p>'
        body += highlight(result, labels)
        if result.get("translation_text"):
            body += (
                '<h4>Bản dịch trung gian</h4><div class="plain">'
                + escape(result["translation_text"])
                + "</div>"
            )
        heading, raw = (
            ("Đầu ra có thẻ", result["generated_text"])
            if "generated_text" in result
            else ("Phân đoạn từ", result["segmented_text"])
        )
        body += (
            f'<details><summary>{heading}</summary><div class="plain">{escape(raw)}</div></details>'
        )
        panels.append(f'<section class="prediction">{body}</section>')
    original = ""
    if results and results[0]["mode"] in {"M1", "M2"}:
        original = (
            '<div class="original"><b>Câu đã dịch</b> · ' + escape(results[0]["source"]) + "</div>"
        )
    return original + '<div class="panels">' + "".join(panels) + "</div>"


def spreadsheet_text(value):
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def export(results, parent=None):
    folder = Path(tempfile.mkdtemp(prefix="envimedner-", dir=parent))
    data = folder / "envimedner.json"
    sheet = folder / "envimedner.csv"
    enriched = [
        {**r, "entities": [{**e, "type_vi": NAMES[e["label"]]} for e in r["entities"]]}
        for r in results
    ]
    data.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    with sheet.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "model",
                "source",
                "translation_text",
                "text",
                "entity",
                "label",
                "type_vi",
                "start",
                "end",
            ]
        )
        for result in enriched:
            context = [
                spreadsheet_text(result.get(key) or "")
                for key in ("mode", "source", "translation_text", "text")
            ]
            for entity in result["entities"] or [{}]:
                writer.writerow(
                    [
                        *context,
                        spreadsheet_text(entity.get("text", "")),
                        *(entity.get(k, "") for k in ("label", "type_vi", "start", "end")),
                    ]
                )
    return str(data), str(sheet)
