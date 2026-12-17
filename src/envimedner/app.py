"""Gradio entry point for EnViMedNER Explorer."""

import logging
import os
import tempfile
from html import escape
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr

from .experiments import examples, judgments, translation_scores, vietnamese_scores
from .inference import InputError, predict
from .output import NAMES, export, render, table
from .resources import CROSS, META, SMALL, VI

LOGGER = logging.getLogger(__name__)
EXPORTS = tempfile.TemporaryDirectory(prefix="envimedner-")
PROGRESS = gr.Progress()
VI_EXAMPLES = [
    "Nhóm chẩn đoán phổ biến nhất dẫn đến nhập viện là các bệnh lý tim mạch.",
    "Bệnh nhân được điều trị bằng aspirin sau nhồi máu cơ tim.",
    "Nghiên cứu đánh giá tác dụng của insulin ở bệnh nhân đái tháo đường típ 2.",
]
EN_EXAMPLES = [
    "Our study may benefit further research on adenosine metabolism for the treatment of sepsis.",
    "Aspirin reduces pain and inflammation.",
    "Simultaneous bilateral (RR = 0.3) AAU is more frequent in HLA-B27 negative form.",
]


def analyze(text, mode, progress=PROGRESS):
    try:
        progress(0, desc="Đang chuẩn bị tài nguyên")
        results = predict(text, mode, lambda message: progress(None, desc=message))
        codes = sorted({e["label"] for r in results for e in r["entities"]})
        paths = export(results, EXPORTS.name)
        total = sum(r["seconds"] for r in results)
        status = f"**Suy luận trực tiếp · {total:.2f} giây** · Tệp tải xuống chứa tất cả thực thể."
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


def live_tab(english):
    samples = EN_EXAMPLES if english else VI_EXAMPLES
    with gr.Tab("Anh → Việt" if english else "Tiếng Việt"):
        if english:
            mode = gr.Radio(
                [
                    ("M1 · Dịch kèm thẻ", "M1"),
                    ("M2 · Dịch rồi nhận diện", "M2"),
                    ("So sánh M1 và M2", "both"),
                ],
                value="M1",
                label="Cấu hình NLLB",
            )
        else:
            mode = gr.State(SMALL)
        with gr.Row():
            source = gr.Textbox(
                value=samples[0],
                label="Văn bản tiếng Anh" if english else "Văn bản tiếng Việt",
                lines=4,
                max_lines=8,
                html_attributes=gr.InputHTMLAttributes(spellcheck=False, autocorrect="off"),
                scale=3,
                interactive=True,
            )
            with gr.Column(scale=1, min_width=250):
                sample = gr.Dropdown(
                    list(
                        zip(
                            ["Chuyển hóa adenosine", "Aspirin", "AAU và HLA-B27"]
                            if english
                            else ["Bệnh tim mạch", "Aspirin", "Đái tháo đường"],
                            samples,
                            strict=True,
                        )
                    ),
                    label="Câu ví dụ",
                    value=samples[0],
                    filterable=False,
                )
                run = gr.Button(
                    "Dịch và nhận diện" if english else "Nhận diện thực thể", variant="primary"
                )
        status = gr.Markdown(
            "Suy luận trực tiếp · "
            + ("NLLB" if english else SMALL)
            + " · Lần đầu cần thêm thời gian nạp mô hình."
        )
        state = gr.State([])
        with gr.Column(visible=False) as panel:
            with gr.Row():
                labels = gr.Dropdown(
                    [],
                    multiselect=True,
                    value=[],
                    interactive=True,
                    scale=3,
                    label="Lọc loại thực thể",
                    info="Để trống để xem tất cả.",
                )
                json_file = gr.DownloadButton("Tải JSON", min_width=110)
                csv_file = gr.DownloadButton("Tải CSV", min_width=110)
            output = gr.HTML()
            gr.Markdown(
                "Vị trí tính từ 0 trên văn bản tiếng Việt hiển thị. Tính ký tự bắt đầu, bỏ ký tự kết thúc."
            )
        sample.input(lambda value: value, sample, source, queue=False)
        source.input(lambda: None, outputs=sample, queue=False, show_progress="hidden")
        run.click(
            analyze,
            [source, mode],
            [state, status, panel, labels, output, json_file, csv_file],
            concurrency_id="models",
            concurrency_limit=1,
        )
        labels.input(render, [state, labels], output, queue=False)


def archives():
    with gr.Tab("Kết quả thực nghiệm"):
        gr.Markdown(
            "### Nhận diện tiếng Việt\nKết quả đã lưu trong `results/` · Thang điểm 0–100. "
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
        for record in examples():
            title = f"NLLB-{record['setting']} · {record['sample_id']}"
            if record["needs_review"]:
                title += " · Cần rà soát"
            with gr.Accordion(title, open=False):
                gr.HTML(
                    "<p>"
                    + escape(record["english_source"])
                    + "</p><p><b>Tham chiếu</b> · "
                    + escape(record["gold"]["text"])
                    + "</p><p><b>Dự đoán</b> · "
                    + escape(record["prediction"]["text"])
                    + "</p>"
                    + table(["Tham chiếu", "Dự đoán", "Kết quả"], judgments(record))
                )
        with gr.Accordion("Biểu đồ từ các sổ tay", open=False):
            for folder, file, title in [
                (VI, "paper_comparison_test", "Tiếng Việt · test"),
                (CROSS, "paper_comparison", "Anh → Việt · mini-test"),
            ]:
                gr.Image(
                    value=str(folder / "figures" / f"{file}.png"), label=title, interactive=False
                )


def build():
    with gr.Blocks(title="EnViMedNER Explorer", delete_cache=(3600, 86400)) as app:
        gr.HTML(
            '<header class="banner"><div class="emblem">En<span>Vi</span></div>'
            "<div><h1>EnViMedNER Explorer</h1><p>Nhận diện thực thể y sinh · CS221</p></div></header>"
        )
        live_tab(False)
        live_tab(True)
        archives()
        gr.Markdown(
            "Ứng dụng minh họa phục vụ học tập. Không dùng kết quả để chẩn đoán hoặc điều trị."
        )
    return app.queue(default_concurrency_limit=1)


def main():
    build().launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=os.getenv("EXPLORER_BROWSER", "1") == "1",
        footer_links=[],
        theme=gr.themes.Soft(
            primary_hue="teal", neutral_hue="slate", font=["Segoe UI", "sans-serif"]
        ),
        css_paths=[Path(__file__).with_name("style.css")],
    )


if __name__ == "__main__":
    main()
