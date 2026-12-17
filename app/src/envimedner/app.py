"""Gradio entry point for EnViMedNER Explorer."""

import logging
import math
import os
import tempfile
from html import escape
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr

from .experiments import examples, judgments, sample_cases, translation_scores, vietnamese_scores
from .inference import InputError, predict
from .output import NAMES, export, highlight, render, table
from .resources import CROSS, META, SMALL, VI

LOGGER = logging.getLogger(__name__)
EXPORTS = tempfile.TemporaryDirectory(prefix="envimedner-")
PROGRESS = gr.Progress()


def analyze(text, mode, progress=PROGRESS):
    try:
        progress(0, desc="Đang chuẩn bị tài nguyên")
        results = predict(text, mode, lambda message: progress(None, desc=message))
        codes = sorted({e["label"] for r in results for e in r["entities"]})
        paths = export(results, EXPORTS.name)
        total = sum(r["seconds"] for r in results)
        status = (
            f"**Suy luận trực tiếp · {total:.2f} giây** · Lọc theo loại hoặc tải toàn bộ kết quả."
        )
        return (
            results,
            status,
            gr.update(visible=True),
            gr.update(
                choices=[(f"{k} · {NAMES[k]}", k) for k in codes], value=[], visible=bool(codes)
            ),
            render(results),
            *paths,
        )
    except Exception as exc:
        if isinstance(exc, InputError):
            message = str(exc)
        else:
            LOGGER.exception("Inference failed")
            if "out of memory" in str(exc).lower():
                message = "Thiếu bộ nhớ. Hãy đóng ứng dụng đang dùng GPU và thử lại."
            elif isinstance(exc, (ImportError, OSError)):
                message = "Không nạp được tài nguyên. Hãy chạy lại bước chuẩn bị trong README."
            else:
                message = (
                    "Không thể xử lý câu này. Hãy thử câu khác hoặc kiểm tra cửa sổ chạy ứng dụng."
                )
        return [], "⚠ " + message, gr.update(visible=False), gr.update(value=[]), "", None, None


def masthead():
    # Two interwoven strands, drawn locally so the header also works offline.
    strands = []
    for i in range(63):
        x = i * 8
        delta = 27 * math.sin(i * math.pi / 13)
        near, far = 40 + delta, 40 - delta
        strands.append(
            f'<path d="M{x} {near}V{far}" stroke="#506e9b"/>'
            f'<circle cx="{x}" cy="{near}" r="2.7" fill="#98e3ca"/>'
            f'<circle cx="{x}" cy="{far}" r="2.7" fill="#a6baff"/>'
        )
    return (
        '<header class="mast"><div><span class="eyebrow">CS221 / Xử lý ngôn ngữ tự nhiên</span>'
        "<h1>EnViMedNER <i>Explorer</i></h1></div>"
        '<svg aria-hidden="true" viewBox="0 0 506 80">' + "".join(strands) + "</svg></header>"
    )


def case_note(example):
    if not example:
        return (
            '<aside class="note"><small>Văn bản tự nhập</small>'
            "<p>Kết quả chỉ để tham khảo. Không có đáp án đối chiếu.</p></aside>"
        )
    return (
        f'<aside class="note"><small>Thực nghiệm đã lưu</small><p>{escape(example.note)}</p>'
        f"<code>{example.sample_id}</code></aside>"
    )


def reference(example):
    if not example:
        return ""
    return (
        '<section class="answer"><div class="heading"><strong>Đáp án tham chiếu</strong>'
        "<span>En-ViMedNER · mini-test</span></div>" + highlight(example.gold, None) + "</section>"
    )


def live_tab(english):
    cases = sample_cases(english)
    first = next(iter(cases.values()))
    with gr.Tab("Anh → Việt" if english else "Tiếng Việt"):
        with gr.Row(elem_classes="workspace"):
            with gr.Column(scale=1, min_width=248, elem_classes="library"):
                gr.HTML('<div class="sidehead">Câu ví dụ <small>mini-test</small></div>')
                sample = gr.Radio(
                    [(case.title, key) for key, case in cases.items()],
                    value=first.sample_id,
                    interactive=True,
                    label="Câu ví dụ",
                    show_label=False,
                    container=False,
                    elem_classes="cases",
                )
                custom_label = "＋ Nhập văn bản của bạn"
                custom = gr.Button(custom_label, elem_classes="custom")
                note = gr.HTML(case_note(first))
            with gr.Column(scale=3, min_width=320, elem_classes="desk"):
                title = "Dịch và nhận diện" if english else "Nhận diện thực thể"
                model = "NLLB · 600M" if english else SMALL
                gr.HTML(f'<div class="task"><h2>{title}</h2><span>{model}</span></div>')
                if english:
                    mode = gr.Radio(
                        [
                            ("M1 · Dịch và nhận diện cùng lúc", "M1"),
                            ("M2 · Dịch rồi nhận diện", "M2"),
                            ("So sánh M1 và M2", "both"),
                        ],
                        value="M1",
                        label="Cấu hình NLLB",
                        show_label=False,
                        container=False,
                        elem_classes="modes",
                    )
                else:
                    mode = gr.State(SMALL)
                with gr.Column(elem_classes="editor", min_width=0):
                    editor_id = "source-en" if english else "source-vi"
                    source = gr.Textbox(
                        elem_id=editor_id,
                        value=first.source,
                        label="Văn bản tiếng Anh" if english else "Văn bản tiếng Việt",
                        lines=3,
                        max_lines=8,
                        container=False,
                        show_label=False,
                        placeholder="Nhập hoặc dán văn bản tiếng "
                        + ("Anh…" if english else "Việt…"),
                        html_attributes=gr.InputHTMLAttributes(spellcheck=False, autocorrect="off"),
                        interactive=True,
                    )
                    with gr.Row(elem_classes="actionbar"):
                        gr.HTML(
                            '<span class="lang">'
                            + ("Tiếng Anh → Tiếng Việt" if english else "Tiếng Việt")
                            + "</span>"
                        )
                        run = gr.Button(
                            "Dịch và nhận diện" if english else "Nhận diện thực thể",
                            variant="primary",
                            scale=0,
                            min_width=190,
                            elem_classes="run",
                        )
                status = gr.Markdown(elem_classes="feedback")
                state = gr.State([])
                with gr.Column(visible=False, min_width=0, elem_classes="live") as panel:
                    with gr.Row(elem_classes="tools"):
                        gr.HTML('<span class="lang">Lọc loại</span>', scale=0, min_width=64)
                        labels = gr.Dropdown(
                            [],
                            multiselect=True,
                            value=[],
                            interactive=True,
                            scale=5,
                            label="Lọc loại thực thể",
                            show_label=False,
                            container=False,
                            min_width=180,
                        )
                        json_file = gr.DownloadButton("↓ JSON", min_width=84, scale=0)
                        csv_file = gr.DownloadButton("↓ CSV", min_width=84, scale=0)
                    output = gr.HTML()
                    gr.Markdown(
                        "Vị trí tính từ 0 trên câu tiếng Việt. Bao gồm ký tự bắt đầu, loại trừ ký tự kết thúc."
                    )
                gold = gr.HTML(reference(first))

        def select_case(key=None):
            text = cases[key].source if key else ""
            return text, *edit(text, key)

        def edit(text, key):
            case = cases.get(key)
            if case and case.source != text:
                case = None
            return (
                case.sample_id if case else None,
                case_note(case),
                reference(case),
                gr.update(value=custom_label if case or not text else "Xóa văn bản"),
                gr.update(visible=False),
                "",
            )

        quick = {"queue": False, "show_progress": "hidden"}
        context = [sample, note, gold, custom, panel, status]
        sample.input(select_case, sample, [source, *context], **quick)
        custom.click(select_case, outputs=[source, *context], **quick).then(
            None,
            js=f"() => document.querySelector('#{editor_id} textarea')?.focus()",
            **quick,
        )
        source.change(edit, [source, sample], context, trigger_mode="always_last", **quick)
        if english:
            mode.input(lambda: (gr.update(visible=False), ""), outputs=[panel, status], **quick)
        controls = [run, source, sample, custom] + ([mode] if english else [])

        def busy():
            return [
                "**Đang xử lý** · Đang chuẩn bị mô hình và chạy suy luận…",
                gr.update(visible=False),
                gr.update(value="Đang xử lý…", interactive=False),
                *(gr.update(interactive=False) for _ in controls[1:]),
            ]

        def ready():
            return [
                gr.update(value=title, interactive=True),
                *(gr.update(interactive=True) for _ in controls[1:]),
            ]

        run.click(busy, outputs=[status, panel, *controls], **quick).then(
            analyze,
            [source, mode],
            [state, status, panel, labels, output, json_file, csv_file],
            concurrency_id="models",
            concurrency_limit=1,
            show_progress_on=status,
        ).then(ready, outputs=controls, **quick)
        labels.change(render, [state, labels], output, trigger_mode="always_last", **quick)


def archives():
    with gr.Tab("Kết quả thực nghiệm", elem_classes="archive"):
        gr.Markdown(
            "### Nhận diện tiếng Việt\nKết quả đã lưu trong `results/` · Thang điểm 0-100. "
            "Cột có dấu * lấy từ bài báo."
        )
        gr.HTML(
            table(
                [
                    "Mô hình",
                    "Tập",
                    "Chấm",
                    "Loại",
                    "Chính xác",
                    "Bao phủ",
                    "Micro-F1",
                    "Micro-F1*",
                    "Macro-F1",
                ],
                vietnamese_scores(),
            )
        )
        gr.Markdown(
            "Nhóm chấm IOB2 nghiêm ngặt theo ký tự, yêu cầu đúng cả vị trí và nhãn. "
            "Các câu chồng lấn khác nhãn bị loại. Chưa xác minh danh sách câu và căn chỉnh "
            "giống hệt bài báo (Bảng 2 và 10)."
        )
        gr.Markdown("### Dịch và nhận diện Anh → Việt · mini-test")
        gr.HTML(
            table(
                [
                    "Cấu hình",
                    "Câu",
                    "BLEU",
                    "BLEU*",
                    "F1 nguyên văn",
                    "F1 nguyên văn*",
                    "F1 ngữ nghĩa",
                    "F1 ngữ nghĩa*",
                    "Cần rà soát",
                ],
                translation_scores(),
            )
        )
        gr.Markdown(
            "BLEU đo mức trùng khớp bản dịch. Nhóm ghép nguyên văn và nhãn trong từng câu, "
            "giữ số lần xuất hiện. Bài báo dùng BIO và seqeval. Nhóm phục hồi cặp thẻ hoàn chỉnh "
            "trong câu lỗi và dùng ChatGPT chấm ngữ nghĩa ngoài notebook. "
            f"Vẫn tính {META['judge_records_requiring_review']} đầu ra cần rà soát. "
            "Khác biệt về giám khảo và xử lý lỗi khiến chênh lệch với Bảng 3 chưa đủ để kết luận vượt tác giả."
        )
        gr.Markdown("### Ví dụ đã chấm ngữ nghĩa")
        gr.HTML(review_examples(examples()))
        gr.Markdown("### So sánh với bài báo")
        charts = {
            "Tiếng Việt · test": VI / "figures/paper_comparison_test.png",
            "Anh → Việt · mini-test": CROSS / "figures/paper_comparison.png",
        }
        with gr.Column(elem_classes="charts"):
            chart = gr.Radio(
                list(charts),
                value=next(iter(charts)),
                label="Biểu đồ",
                show_label=False,
                container=False,
                elem_classes="modes",
            )
            figure = gr.Image(
                value=str(next(iter(charts.values()))),
                show_label=False,
                interactive=False,
                buttons=["fullscreen", "download"],
                format="png",
            )
            chart.input(lambda title: str(charts[title]), chart, figure, show_progress="hidden")


def review_examples(records):
    groups = {}
    for record in records:
        groups.setdefault(record["sample_id"], []).append(record)
    sections = []
    for index, (key, group) in enumerate(groups.items()):
        first = group[0]
        columns = []
        for record in group:
            flag = '<span class="flag">Cần rà soát</span>' if record["needs_review"] else ""
            columns.append(
                f'<article><div class="review-title">NLLB-{escape(record["setting"])}{flag}</div>'
                f"<p>{escape(record['prediction']['text'])}</p>"
                + table(["Tham chiếu", "Dự đoán", "Kết quả"], judgments(record))
                + "</article>"
            )
        expanded = " open" if index == 0 else ""
        sections.append(
            f'<details class="review"{expanded}><summary>'
            f"<span>{escape(first['english_source'])}</span><small>{escape(key)}</small></summary>"
            f'<div class="baseline"><strong>Tham chiếu</strong>{escape(first["gold"]["text"])}</div>'
            f'<div class="comparison">{"".join(columns)}</div></details>'
        )
    return "".join(sections)


def build():
    with gr.Blocks(title="EnViMedNER Explorer", delete_cache=(3600, 86400)) as app:
        gr.HTML(masthead())
        live_tab(False)
        live_tab(True)
        archives()
        gr.Markdown(
            "Ứng dụng minh họa phục vụ học tập. Không dùng kết quả để chẩn đoán hoặc điều trị.",
            elem_classes="foot",
        )
    return app.queue(default_concurrency_limit=1)


def main():
    build().launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=os.getenv("EXPLORER_BROWSER", "1") == "1",
        footer_links=[],
        theme=gr.themes.Base(
            primary_hue="indigo", neutral_hue="slate", font=["Segoe UI", "sans-serif"]
        ),
        css_paths=[Path(__file__).with_name("style.css")],
    )


if __name__ == "__main__":
    main()
