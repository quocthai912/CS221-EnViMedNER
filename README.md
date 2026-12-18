<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin" style="border: none;">
    <img src="https://i.imgur.com/WmMnSRt.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology">
  </a>
</p>

<h1 align="center">CS221 - XỬ LÝ NGÔN NGỮ TỰ NHIÊN</h1>

# En-ViMedNER | Nhận diện thực thể y sinh tiếng Việt và Anh → Việt

![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Library-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=white)
![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)
![Gradio](https://img.shields.io/badge/Demo-Gradio-F97316?style=flat-square&logo=gradio&logoColor=white)
![QLoRA](https://img.shields.io/badge/Fine--Tuning-QLoRA-8E75FF?style=flat-square)

Đồ án **CS221 - Xử lý ngôn ngữ tự nhiên** tái hiện một phần thực nghiệm của [Vo và cộng sự, En-ViMedNER](https://arxiv.org/abs/2608.29890) và mở rộng bằng cách tinh chỉnh **Qwen2.5-3B-Instruct** với QLoRA. Toàn bộ thực nghiệm nằm trong bốn sổ tay Kaggle. Ứng dụng **EnViMedNER Explorer** dùng để xem ví dụ và thử mô hình trên máy cá nhân.

| Bạn muốn làm gì? | Bắt đầu ở đâu? |
|---|---|
| Kiểm tra số liệu mà không cần máy có GPU | [Kết quả](#ket-qua) và [kiểm chứng nhanh](#kiem-chung) |
| Chọn thư viện cần cài | [Cài đặt theo từng sổ tay](#moi-truong) · [Cây thư mục](#cau-truc) |
| Chạy lại từ dữ liệu gốc | [Chuẩn bị Kaggle](#moi-truong) → [01](#nb01) → [02](#nb02) → [03](#nb03) → [04](#nb04) |
| Chỉ tinh chỉnh Qwen | Chuẩn bị dữ liệu theo [01](#nb01), sau đó chạy thẳng [04](#nb04) |
| Nạp kết quả Judge-F1 Score hoặc chấm dự đoán mới | [Hướng dẫn chấm](#cham) |
| Chạy ứng dụng trên Windows | [EnViMedNER Explorer](#demo) |

## 1. Bài toán và phạm vi

Giả sử câu tiếng Việt là “Bệnh nhân dùng aspirin.” và câu tiếng Anh tương ứng là “The patient takes aspirin.” Hai tác vụ có thể cùng trả về thực thể `aspirin` thuộc loại `T103` (chất hóa học), nhưng khác nhau ở đầu vào và cách xác định vị trí.

| Tác vụ | Đầu vào | Đầu ra cần có |
|---|---|---|
| 1. Nhận diện tiếng Việt | Câu tiếng Việt | Thực thể, mã loại và vị trí chính xác trong câu gốc. Ví dụ `aspirin` nằm ở đoạn `[15, 22)`, tính từ 0 và không gồm ký tự ở vị trí 22. |
| 2. Dịch kèm nhận diện | Câu tiếng Anh | Bản dịch tiếng Việt kèm nhãn, ví dụ `Bệnh nhân dùng <T103>aspirin</T103>.` Vị trí thực thể thuộc bản dịch do mô hình sinh. |

Nhóm sử dụng bộ dữ liệu song ngữ, 21 loại ngữ nghĩa UMLS và các trọng số đã công bố. Nhóm tự xây dựng quy trình kiểm tra dữ liệu, ánh xạ vị trí, giải mã, chấm điểm, so sánh và xuất kết quả. Sổ tay 02 và 03 dùng trực tiếp trọng số đã tinh chỉnh của tác giả. Sổ tay 04 huấn luyện hai bộ tham số bổ sung riêng cho Qwen.

Ở tác vụ 2, **M1** sinh thẳng bản dịch có nhãn. **M2** dịch trước rồi đưa bản dịch qua mô hình nhận diện tiếng Việt cùng họ, với bộ trọng số riêng. Nhóm chưa xác định được trọng số dịch giữ nhãn cho M3 nên chỉ báo cáo M1 và M2 theo chiều Anh → Việt.

<a id="cau-truc"></a>

### Cấu trúc kho mã

| Thành phần | Nội dung |
|---|---|
| [requirements.txt](requirements.txt) và [requirements/](requirements/) | Cài thư viện cho từng sổ tay hoặc toàn bộ thực nghiệm |
| [notebooks/](notebooks/) | Bốn sổ tay có mã nguồn và đầu ra của lần chạy báo cáo |
| [results/data_preparation/](results/data_preparation/) | Số lượng, phân bố nhãn và danh sách bất thường |
| [results/vietnamese_ner/](results/vietnamese_ner/) | Kết quả ViPubMedDeBERTa trên hai tập kiểm thử |
| [results/cross_lingual_ner/](results/cross_lingual_ner/) | Bốn cấu hình sinh, bản dịch, thực thể và Judge-F1 Score |
| [results/qwen_lora/](results/qwen_lora/) | Thông tin huấn luyện, dự đoán, điểm hai tác vụ và biểu đồ Qwen |
| [docs/experiments.md](docs/experiments.md) | Phân tích chi tiết sổ tay 01–03 và khác biệt với bài báo |
| [app/src/envimedner/](app/src/envimedner/) và [tests/](tests/) | Mã ứng dụng và kiểm thử |

<details>
<summary>Xem toàn bộ cây thư mục và tên tệp của dự án</summary>

```text
CS221-EnViMedNER/
├── app/
│   └── src/
│       └── envimedner/
│           ├── __init__.py
│           ├── app.py
│           ├── decoding.py
│           ├── experiments.py
│           ├── inference.py
│           ├── output.py
│           ├── resources.py
│           └── style.css
├── docs/
│   └── experiments.md
├── notebooks/
│   ├── 01-data-preparation.ipynb
│   ├── 02-vietnamese-ner.ipynb
│   ├── 03-cross-lingual-ner.ipynb
│   └── 04-qwen-lora.ipynb
├── requirements/
│   ├── common.txt
│   ├── cross-lingual-ner.txt
│   ├── qwen-lora.txt
│   └── vietnamese-ner.txt
├── results/
│   ├── cross_lingual_ner/
│   │   ├── figures/
│   │   │   ├── experimental_results.png
│   │   │   ├── inference_throughput.png
│   │   │   └── paper_comparison.png
│   │   ├── predictions/
│   │   │   ├── nllb_m1_mini-test.jsonl
│   │   │   ├── nllb_m2_mini-test.jsonl
│   │   │   ├── umt5_m1_mini-test.jsonl
│   │   │   └── umt5_m2_mini-test.jsonl
│   │   ├── evaluation_results.json
│   │   ├── evaluation_summary.csv
│   │   ├── experiment_metadata.json
│   │   ├── inference_performance.csv
│   │   ├── inference_stats.json
│   │   ├── judge_inputs.json
│   │   ├── judge_results.json
│   │   ├── judge_summary.csv
│   │   ├── paper_comparison.csv
│   │   └── paper_results.json
│   ├── data_preparation/
│   │   ├── audit_errors.json
│   │   ├── audit_summary.csv
│   │   ├── dataset_summary.json
│   │   ├── label_distribution.csv
│   │   └── label_distribution.png
│   ├── qwen_lora/
│   │   ├── figures/
│   │   │   ├── group_model_comparison.png
│   │   │   ├── task1_paper_comparison.png
│   │   │   └── task2_paper_comparison.png
│   │   ├── predictions/
│   │   │   ├── task1_mini-test.jsonl
│   │   │   └── task2_mini-test.jsonl
│   │   ├── experiment_summary.json
│   │   ├── inference_performance.csv
│   │   ├── judge_inputs.json
│   │   ├── judge_results.json
│   │   ├── output_diagnostics.csv
│   │   ├── paper_comparison.csv
│   │   ├── task1_results.csv
│   │   ├── task2_results.csv
│   │   └── training_summary.csv
│   └── vietnamese_ner/
│       ├── figures/
│       │   ├── inference_throughput.png
│       │   ├── paper_comparison_mini-test.png
│       │   └── paper_comparison_test.png
│       ├── predictions/
│       │   ├── vipubmeddeberta-base_mini-test.jsonl
│       │   ├── vipubmeddeberta-base_test.jsonl
│       │   ├── vipubmeddeberta-xsmall_mini-test.jsonl
│       │   └── vipubmeddeberta-xsmall_test.jsonl
│       ├── evaluation_results.json
│       ├── evaluation_summary.csv
│       ├── experiment_metadata.json
│       ├── inference_performance.csv
│       ├── inference_stats.json
│       ├── paper_comparison.csv
│       └── paper_results.json
├── tests/
│   ├── test_decoding.py
│   ├── test_examples.py
│   ├── test_inference.py
│   └── test_output.py
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── run.bat
├── setup.bat
└── uv.lock
```

Cây trên liệt kê các tệp của dự án sau khi bổ sung năm tệp thư viện. Môi trường ảo, bộ nhớ đệm, dữ liệu tải về và trọng số cục bộ không thuộc kho mã.

</details>

<a id="ket-qua"></a>

## 2. Kết quả cần tái lập

Các điểm dùng thang 0–100, làm tròn đến hai chữ số. Cột “Bài báo” lấy từ Bảng 2 và 3. Với Qwen, mốc đối chiếu là mô hình gốc được cung cấp ba ví dụ trong lời nhắc. Mô hình của nhóm đã học trên dữ liệu huấn luyện và không nhận ví dụ khi suy luận.

### Tác vụ 1 - Nhận diện thực thể tiếng Việt

| Mô hình | Tập | Câu được chấm | Precision | Recall | Micro-F1 Score | Macro-F1 Score | Micro-F1 Score (bài báo) |
|---|---|---:|---:|---:|---:|---:|---:|
| ViPubMedDeBERTa-xsmall | mini-test | 450 | 53,58 | 52,93 | **53,25** | 47,78 | 53,78 |
| ViPubMedDeBERTa-base | mini-test | 450 | 53,22 | 52,40 | 52,81 | 47,67 | 53,62 |
| Qwen2.5-3B + QLoRA | mini-test | 450 | 46,73 | 38,08 | 41,96 | 30,14 | 3,50 |
| ViPubMedDeBERTa-xsmall | test | 8.887 | 51,56 | 51,90 | 51,73 | 48,23 | 52,54 |
| ViPubMedDeBERTa-base | test | 8.887 | 52,02 | 51,69 | **51,85** | 48,52 | 52,70 |

Một thực thể chỉ đúng khi khớp cả vị trí bắt đầu, kết thúc và mã loại. Nhóm sử dụng bốn chỉ số sau.

- **Precision** là tỷ lệ thực thể đúng trong số các thực thể mô hình dự đoán.
- **Recall** là tỷ lệ thực thể được nhận diện đúng trong số các thực thể tham chiếu.
- **Micro-F1 Score** được tính sau khi cộng TP, FP và FN trên toàn tập, theo công thức `2 × TP / (2 × TP + FP + FN)`.
- **Macro-F1 Score** là trung bình cộng F1 Score của 21 loại thực thể. Mỗi loại có trọng số như nhau.

Trong công thức trên, TP là số thực thể nhận diện đúng, FP là số dự đoán sai hoặc thừa và FN là số thực thể tham chiếu bị bỏ sót.

Hai bản ViPubMedDeBERTa lệch dưới một điểm Micro-F1 Score so với bài báo. Trên `test`, nhóm đã suy luận đủ 8.947 câu nhưng loại 60 câu khỏi phép chấm do xung đột chú giải. Cần đọc chênh lệch cùng quy tắc này.

Nguồn số liệu: [ViPubMedDeBERTa](results/vietnamese_ner/evaluation_summary.csv) · [Qwen](results/qwen_lora/task1_results.csv).

### Tác vụ 2 - Dịch Anh → Việt kèm nhận diện

Mỗi dòng sử dụng cùng 450 câu của `mini-test`. Không loại câu sinh sai cấu trúc.

| Cấu hình | BLEU Score (nhóm) | BLEU Score (bài báo) | Exact-text F1 Score | Judge-F1 Score (nhóm) | Judge-F1 Score (bài báo) | Needs Review |
|---|---:|---:|---:|---:|---:|---:|
| NLLB-600M M1 | 49,49 | 48,63 | **33,53** | **49,27** | 45,44 | 55 |
| NLLB-600M M2 | **52,12** | 51,83 | 33,40 | 46,00 | 40,87 | 103 |
| umT5-base M1 | 28,49 | 29,85 | 14,31 | 24,36 | 26,88 | 82 |
| umT5-base M2 | 33,05 | 35,98 | 16,04 | 28,62 | 24,62 | 99 |
| Qwen2.5-3B + QLoRA | 42,03 | 38,73 | 22,83 | 33,59 | 6,18 | 180 |

- **BLEU Score** đo độ trùng khớp các cụm từ của bản dịch sau khi bỏ thẻ với bản tham chiếu trên toàn tập. NLLB-M2 đạt BLEU Score cao nhất.
- **Exact-text F1 Score** yêu cầu khớp cả chuỗi văn bản và mã loại trong từng câu, có tính số lần lặp. Nhóm không yêu cầu cùng vị trí giữa hai bản dịch. Để tính **Exact-F1** trong bài báo, tác giả chuyển kết quả về chuỗi nhãn BIO. Hai cách chấm có thể cho kết quả khác nhau.
- **Judge-F1 Score** cho phép cách diễn đạt tương đương nếu đúng loại. Ví dụ “tăng huyết áp” và “cao huyết áp” có thể được ghép theo nghĩa nhưng không khớp nguyên văn. NLLB-M1 đạt Judge-F1 Score cao nhất trong thực nghiệm của nhóm.
- **Needs Review** là số câu cần rà soát thêm. Các câu này vẫn được tính vào kết quả.

Qwen sau tinh chỉnh cao hơn mốc ba ví dụ **38,46 điểm Micro-F1 Score** ở tác vụ 1 và **3,30 điểm BLEU Score** ở tác vụ 2. Đây là so sánh giữa hai thiết lập khác nhau về dữ liệu học, lời nhắc và định dạng sinh. Chưa thể quy toàn bộ mức tăng cho QLoRA. Chênh lệch Judge-F1 Score chỉ dùng để tham khảo vì giám khảo và cách xử lý thẻ lỗi khác nhau.

Nguồn số liệu: [NLLB và umT5](results/cross_lingual_ner/evaluation_summary.csv) · [Qwen](results/qwen_lora/task2_results.csv) · Đối chiếu bài báo [02](results/vietnamese_ner/paper_comparison.csv), [03](results/cross_lingual_ner/paper_comparison.csv), [04](results/qwen_lora/paper_comparison.csv).

<a id="kiem-chung"></a>

## 3. Tải mã và kiểm chứng nhanh

### 3.1. Kiểm tra công cụ và tải dự án

Để tính lại điểm từ các tệp có sẵn, chỉ cần Python 3. Ví dụ dưới đây dùng Python 3.12 hoặc 3.13. Các mô-đun `json`, `collections` và `pathlib` đi kèm Python. **Không cần cài thư viện ngoài, Jupyter, Java hay GPU cho bước này.**

```bash
git --version
python --version
```

Nếu thiếu công cụ, cài [Python](https://www.python.org/downloads/) hoặc [Git](https://git-scm.com/downloads) và mở lại cửa sổ dòng lệnh. Trên Windows có thể dùng `py`, trên Linux có thể dùng `python3` thay cho `python`.

```bash
git clone https://github.com/quocthai912/CS221-EnViMedNER.git
cd CS221-EnViMedNER
```

Nếu không dùng Git, tải [bản nén của nhánh chính](https://github.com/quocthai912/CS221-EnViMedNER/archive/refs/heads/master.zip), giải nén và mở cửa sổ dòng lệnh ở thư mục chứa `results/`. Nếu đã có mã nguồn, chỉ cần mở đúng thư mục đó. Dữ liệu báo cáo có thể đối chiếu tại [phiên bản đã kiểm tra](https://github.com/quocthai912/CS221-EnViMedNER/tree/814953d75bf04220841b60f83df22c9f4a2b33da). Hãy dùng phiên bản có đủ năm tệp thư viện cho mục 4.

### 3.2. Tính lại Judge-F1 Score

Tại thư mục gốc, lưu đoạn mã dưới đây vào tệp tạm `verify_scores.py` và chạy `python verify_scores.py`. Đoạn mã cộng số đếm từ các quyết định đã lưu, không gọi dịch vụ chấm hoặc tải mô hình.

```python
import json
from collections import defaultdict
from pathlib import Path

for folder, expected in [("cross_lingual_ner", 1800), ("qwen_lora", 450)]:
    path = Path("results") / folder / "judge_results.json"
    rows = json.loads(path.read_text(encoding="utf-8-sig"))["records"]
    assert len(rows) == len({r["record_id"] for r in rows}) == expected
    groups = defaultdict(list)
    for r in rows:
        key = (r["family"], r["setting"]) if folder == "cross_lingual_ner" else ("Qwen", r["task"])
        groups[key].append(r)
    for key, group in groups.items():
        assert len(group) == len({r["sample_id"] for r in group}) == 450
        tp, fp, fn = [sum(r[k] for r in group) for k in ("tp", "fp", "fn")]
        assert tp + fn == 2080
        print(*key, f"{200 * tp / (2 * tp + fp + fn):.4f}")
```

Kết quả mong đợi theo cấu hình: NLLB M1 `49.2747`, NLLB M2 `45.9979`, umT5 M1 `24.3590`, umT5 M2 `28.6216`, Qwen tác vụ 2 `33.5882`. Cách này kiểm tra phép tổng hợp, chưa xác minh từng quyết định ngữ nghĩa.

<a id="moi-truong"></a>

## 4. Chuẩn bị môi trường và cài thư viện

### 4.1. Chọn đúng nhóm thư viện

**Nếu chỉ kiểm chứng Judge-F1 Score ở mục 3, hãy bỏ qua mục này.** Nếu chạy ứng dụng Windows, đi thẳng đến [mục 10](#demo). Để chạy thực nghiệm, ưu tiên Kaggle vì các sổ tay dùng dữ liệu, khóa bí mật và phần cứng của nền tảng này.

| Nhu cầu | Tệp cài đặt | Thành phần chính |
|---|---|---|
| 01. Chuẩn bị dữ liệu | [common.txt](requirements/common.txt) | Hugging Face Hub, NumPy, pandas, Matplotlib, Requests, IPython |
| 02. Nhận diện tiếng Việt | [vietnamese-ner.txt](requirements/vietnamese-ner.txt) | Thư viện chung, PyTorch, Transformers, VnCoreNLP, seqeval |
| 03. Dịch và nhận diện | [cross-lingual-ner.txt](requirements/cross-lingual-ner.txt) | Thư viện chung, PyTorch, Transformers, SacreBLEU, Jinja2 cho bảng kết quả |
| 04. Tinh chỉnh Qwen | [qwen-lora.txt](requirements/qwen-lora.txt) | Thư viện chung, PyTorch, Transformers, PEFT, Accelerate, bitsandbytes, datasets, TRL và các bộ chấm |
| Chuẩn bị cả bốn nhóm | [requirements.txt](requirements.txt) | Nạp ba tệp chuyên biệt, mỗi tệp đã bao gồm `common.txt` |

Chỉ cần chọn **một** dòng. Khi tải riêng các tệp, giữ nguyên cấu trúc thư mục vì lệnh `-r` tham chiếu tới tệp khác theo đường dẫn tương đối.

### 4.2. Chạy nguyên bản trên Kaggle

1. Mở [Kaggle Code](https://www.kaggle.com/code), tạo sổ tay riêng cho từng tệp trong `notebooks/`, rồi nhập tệp `.ipynb` tương ứng. Bật kết nối Internet để tải trọn bộ tài nguyên.
2. Chọn phần cứng theo bảng dưới. Kiểm tra đầu ra ô đầu tiên sau khi mở phiên mới. Cấu hình phần cứng trong tệp tải về có thể khác phiên chạy.
3. Với 02 và 03, tạo [khóa Hugging Face](https://huggingface.co/settings/tokens) có quyền đọc. Trong Kaggle, vào **Add-ons → Secrets**, đặt tên `HF_TOKEN` và cấp quyền cho từng sổ tay. Hai sổ tay đọc khóa ngay tại ô 1.
4. Dùng **Add Input** để gắn bộ dữ liệu đã chuẩn bị ở 01. Mỗi sổ tay dùng một phiên riêng, không kế thừa biến từ sổ tay trước. Thư mục `/kaggle/input` chứa đầu vào, `/kaggle/working` chứa kết quả tạm. Tải kết quả về trước khi kết thúc phiên.

| Sổ tay | Phần cứng | Môi trường tham chiếu |
|---|---|---|
| 01 | CPU | Python 3.13.18, Git, Hugging Face Hub |
| 02 | Một Tesla T4 dùng cho suy luận | Python 3.13.16, PyTorch 2.11.0+cu130, Java, VnCoreNLP, seqeval |
| 03 | Một Tesla T4 dùng cho suy luận | Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.20.2, SacreBLEU 2.6.0 |
| 04 | **Hai Tesla T4**, mỗi chiếc có 14,56 GiB bộ nhớ | Như 03, thêm PEFT 0.21.2, Accelerate 1.15.0, bitsandbytes 0.51.0, datasets 4.8.5, TRL 1.20.0, seqeval 1.2.2 |

**Trước khi cài thêm**, chạy ô kiểm tra môi trường của sổ tay. Nếu đã đủ thư viện và các bước kiểm tra đều đạt, tiếp tục theo hướng dẫn của từng sổ tay. Sổ tay 02 và 03 tự cài một số gói còn thiếu. Sổ tay 04 kiểm tra các gói nền, bổ sung gói huấn luyện rồi thử phép tính NF4 theo cả hai chiều ở ô 2.

Nếu thiếu thư viện hoặc cần đối chiếu phiên bản, đưa `requirements.txt` và thư mục `requirements/` lên cùng một bộ dữ liệu Kaggle, giữ nguyên cấu trúc, rồi gắn vào sổ tay. Trong một ô tạm trước ô 1, chạy đoạn sau. Đổi `selected` theo dòng tương ứng ở mục 4.1. Ô tạm này không tính vào số thứ tự các ô bên dưới.

```python
from pathlib import Path
import subprocess
import sys

selected = "requirements/vietnamese-ner.txt"
roots = [
    p.parent for p in Path("/kaggle/input").rglob("requirements.txt")
    if (p.parent / "requirements/common.txt").is_file()
]
assert len(roots) == 1, roots
target = roots[0] / selected
assert target.is_file(), target
subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "-r", str(target)], check=True)
```

Lệnh trên chỉ xem trước kế hoạch cài đặt. Nếu kế hoạch yêu cầu thay PyTorch hoặc các gói CUDA đang hoạt động, hãy kiểm tra lại phiên bản môi trường trước khi cài. Khi đã xác nhận đúng nhóm gói, bỏ `"--dry-run",` khỏi dòng cuối rồi chạy lại ô tạm. Khởi động lại nhân Python nếu đã thay phiên bản gói đang được nạp, sau đó chạy từ ô 1. Đừng thay môi trường giữa lúc huấn luyện.

### 4.3. Chuẩn bị thư viện trên máy cá nhân

Dùng phần này khi muốn kiểm tra các thư viện hoặc chuyển mã thực nghiệm sang máy riêng. Ví dụ dưới đây dùng Python 3.13 và tạo môi trường `.venv-experiments` riêng để tránh ảnh hưởng đến `.venv` của ứng dụng. Chạy tại thư mục gốc của dự án.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv-experiments
.\.venv-experiments\Scripts\Activate.ps1
```

Nếu PowerShell chặn kích hoạt, có thể thay `python` trong các lệnh bên dưới bằng `.\.venv-experiments\Scripts\python.exe`.

**Linux**

```bash
python3.13 -m venv .venv-experiments
source .venv-experiments/bin/activate
```

Sau khi kích hoạt, **chọn một lệnh cài đặt** trong bảng, rồi chạy `python -m pip check` để tìm xung đột giữa các gói đã cài.

| Phạm vi | Lệnh |
|---|---|
| Chỉ 01 | `python -m pip install -r requirements/common.txt` |
| 02 | `python -m pip install -r requirements/vietnamese-ner.txt` |
| 03 | `python -m pip install -r requirements/cross-lingual-ner.txt` |
| 04 | `python -m pip install -r requirements/qwen-lora.txt` |
| Toàn bộ thư viện thực nghiệm | `python -m pip install -r requirements.txt` |

### 4.4. Những gì cần chuẩn bị ngoài các tệp cài đặt

- **Phiên bản:** các gói có dấu `==` dùng phiên bản tham chiếu từ [môi trường 03](results/cross_lingual_ner/experiment_metadata.json) và [môi trường 04](results/qwen_lora/experiment_summary.json). Nhóm dùng các phiên bản chung đó làm mốc cho 01–02 khi phù hợp. Các gói chưa ghi nhận phiên bản được để mở. Năm tệp này liệt kê phụ thuộc trực tiếp và một số gói hỗ trợ, không khóa toàn bộ phụ thuộc gián tiếp.
- **PyTorch và CUDA:** `torch==2.11.0` chấp nhận bản `2.11.0+cu130` đã có trên Kaggle. Trên máy riêng, chọn bản PyTorch tương thích với GPU và trình điều khiển trước khi cài nhóm 02–04. Kiểm tra bằng `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"`. Mã chạy song song ở 04 cần hai GPU CUDA.
- **Dữ liệu và hệ thống:** 01 dùng Git để tải dữ liệu gốc. 02 cần Java và tài nguyên VnCoreNLP tải ở ô 4. Các tệp thư viện không chứa trọng số mô hình, dữ liệu hoặc kết quả giám khảo.
- **Chuyển sang máy riêng:** cài thêm `python -m pip install jupyterlab` nếu cần mở sổ tay, rồi chạy `python -m jupyterlab`. Thay các đường dẫn `/kaggle/input` và `/kaggle/working` bằng đường dẫn thực tế, kể cả các đoạn tìm tệp chấm. Ở 02 và 03, bỏ phần nhập `kaggle_secrets` và lời gọi `UserSecretsClient`, đặt biến môi trường `HF_TOKEN` trước khi mở sổ tay. Không ghi khóa vào mã. Chỉ cài các gói Python chưa đủ để chạy nguyên bản ngoài Kaggle.

**Quy ước đánh số** trong hướng dẫn này chỉ đếm ô mã từ trên xuống, bắt đầu từ 1. Bỏ qua ô văn bản và số thứ tự thực thi do Kaggle hiển thị sau khi chạy lại.

<a id="nb01"></a>

## 5. Sổ tay 01 - Chuẩn bị dữ liệu dùng chung

Mở [01-data-preparation.ipynb](notebooks/01-data-preparation.ipynb). Có hai cách chuẩn bị.

- **Đã có bản Kaggle**: nếu truy cập được [bộ dữ liệu của nhóm](https://www.kaggle.com/datasets/quocthai912/en-vimedner-dataset), gắn vào sổ tay, chạy ô 1–2 rồi chuyển đến ô 5.
- **Tạo từ nguồn**: chạy ô 1–4. Tải `/kaggle/working/En-ViMedNER.zip`, tạo bộ dữ liệu Kaggle từ nội dung đã giải nén rồi gắn lại vào sổ tay. Nếu phiên bị khởi động lại, chạy lại ô 1–2 trước ô 5.

Trong cả hai cách, tại ô 2 thay dòng `DATASET_REVISION = dataset_info.sha` bằng dòng dưới để cố định [phiên bản dữ liệu](https://huggingface.co/datasets/nhuvo/En-ViMedNER/tree/b5201d36bed87b246d2be8f87be4fe6bc1e097da).

```python
DATASET_REVISION = "b5201d36bed87b246d2be8f87be4fe6bc1e097da"
```

Chạy ô 5–13. Ô 5 cần tìm thấy đúng một thư mục có `dataset_metadata.json` và bốn thư mục con sau.

| Thư mục | Số cặp câu | Cách sử dụng |
|---|---:|---|
| `train/` | 27.013 | Huấn luyện Qwen |
| `dev/` | 8.932 | Chuẩn bị và kiểm tra, không chọn mô hình trong lần chạy rút gọn |
| `test/` | 8.947 | Kiểm thử đầy đủ ở 02 |
| `mini-test/` | 450 | Tập con của `test`, dùng để so sánh chung |

**Mốc kiểm tra:** 44.892 cặp câu trong ba tập chính. Khi tính thêm bản sao 450 câu, có 45.342 tệp câu. Ba tệp có bất thường trùng với nguồn công bố gồm một chú giải “Mỹ” thiếu ký tự cuối và hai thực thể tiếng Việt trống. Xem [danh sách lỗi](results/data_preparation/audit_errors.json). Giữ nguyên dữ liệu gốc.

Tập nhỏ có 2.086 chú giải thô, so với 2.085 trong bài báo. Sau khi bỏ trùng, giữ đoạn ngoài cùng và hợp nhất các đoạn chồng lấn cùng loại, nhóm chấm trên **2.080 thực thể**. Kết quả kiểm tra nằm ở `/kaggle/working/results/data_preparation/`.

### Dùng lại dữ liệu và cố định trọng số ở 02–03

Trong ô 1 của cả hai sổ tay, đặt `DATA_DIR` tới thư mục chứa trực tiếp `dataset_metadata.json`. Đường dẫn của nhóm là `/kaggle/input/datasets/quocthai912/en-vimedner-dataset`.

Để tránh tự lấy trọng số mới hơn, tải tệp thông tin của [02](results/vietnamese_ner/experiment_metadata.json) và [03](results/cross_lingual_ner/experiment_metadata.json) từ kho mã. Đổi tên bản sao lần lượt thành `versions02.json` và `versions03.json`, đưa lên Kaggle và gắn vào sổ tay tương ứng. Thêm hàm sau **ở đầu ô 3 của 02 và ô 2 của 03**.

```python
import json
from pathlib import Path

def saved_revisions(filename):
    paths = list(Path("/kaggle/input").rglob(filename))
    assert len(paths) == 1, paths
    return json.loads(paths[0].read_text(encoding="utf-8-sig"))["model_revisions"]
```

Trong cùng ô, thay dòng `info = api.model_info(model_id)` bên trong vòng lặp bằng đoạn tương ứng, giữ thụt lề. Các dòng phía sau vẫn dùng `info.sha` để nạp đúng tệp.

**Sổ tay 02**

```python
rev = saved_revisions("versions02.json")[model_name]
info = api.model_info(model_id, revision=rev)
assert info.sha == rev
```

**Sổ tay 03**

```python
rev = saved_revisions("versions03.json")[family][component]
info = api.model_info(model_id, revision=rev)
assert info.sha == rev
```

<a id="nb02"></a>

## 6. Sổ tay 02 - Nhận diện tiếng Việt

Mở [02-vietnamese-ner.ipynb](notebooks/02-vietnamese-ner.ipynb). Sổ tay này có thể chạy độc lập khi đã gắn dữ liệu và khóa đọc.

| Ô mã | Việc thực hiện | Dấu hiệu đúng |
|---|---|---|
| 1–3 | Kiểm tra dữ liệu, đọc cấu hình ViPubMedDeBERTa-xsmall và base | 43 nhãn gồm `O` và hai nhãn bắt đầu, tiếp nối cho mỗi loại |
| 4–6 | Tách từ bằng VnCoreNLP, ánh xạ vị trí về câu gốc | 8.947 và 450 câu đều ánh xạ được |
| 7–10 | Thử xsmall, giải mã và chấm trên tập nhỏ | 450 câu, 2.080 thực thể tham chiếu, 2.055 dự đoán |
| 11–12 | Chạy hai mô hình trên hai tập, dùng lại dự đoán xsmall đã có | Bốn tổ hợp mô hình và tập dữ liệu |
| 13–15 | So sánh, trực quan hóa, xuất kết quả | `/kaggle/working/vietnamese_ner_results.zip` |

Ví dụ, `đột biến` được tách thành `đột_biến`. Nếu mô hình chia một từ thành nhiều đơn vị mã hóa, nhóm lấy nhãn của đơn vị đầu tiên. Bộ giải mã chỉ mở thực thể bằng `B-`, nối bằng `I-` cùng loại rồi trả vị trí về câu tiếng Việt ban đầu. Nhãn `I-` đứng ngay sau `O` không tự mở thực thể.

Trên `test`, 60 câu có các đoạn chồng lấn khác loại chưa xử lý được nên không tham gia chấm. Hai chú giải trống ở 01 được bỏ riêng, giữ các câu tương ứng. Xem [số đếm và mã câu](results/vietnamese_ner/evaluation_results.json).

<a id="nb03"></a>

## 7. Sổ tay 03 - Dịch và nhận diện Anh → Việt

Mở [03-cross-lingual-ner.ipynb](notebooks/03-cross-lingual-ner.ipynb). Chạy theo thứ tự vì các ô sau dùng lại hàm và dự đoán đã tạo trước đó.

| Ô mã | Việc thực hiện |
|---|---|
| 1–6 | Kiểm tra các thành phần NLLB và umT5, nạp 450 cặp câu và mã hóa đầu vào. Giới hạn đầu vào 256 đơn vị, không câu nào bị cắt. |
| 7–10 | Chạy thử NLLB-M1 với giới hạn sinh 256, kiểm tra các câu có thẻ lỗi. Đây là kết quả trung gian. |
| 11–14 | Tăng giới hạn sinh lên 512, giữ các cặp thẻ hoàn chỉnh, giải mã lại và chấm tự động. Câu không tìm thấy thực thể vẫn được tính. |
| 15–17 | Dùng lại NLLB-M1, chạy NLLB-M2, umT5-M1 và umT5-M2. Mỗi lượt xử lý tối đa 8 câu. |
| 18 | Xuất `/kaggle/working/results/cross_lingual_ner/judge_inputs.json` gồm 4 × 450 bản ghi. |
| 19–24 | [Nạp kết quả chấm](#cham), tổng hợp, đối chiếu bài báo, vẽ hình và xuất `/kaggle/working/cross_lingual_ner_results.zip`. |

**Điểm dừng:** nếu chỉ cần BLEU Score và Exact-text F1 Score, xem kết quả tự động đến hết ô 17. Từ ô 19 cần kết quả chấm để tính Judge-F1 Score. Ô 24 đối chiếu cả chuỗi sinh và thực thể với dữ liệu đã chấm.

<a id="nb04"></a>

## 8. Sổ tay 04 - Tinh chỉnh Qwen bằng QLoRA

Mở [04-qwen-lora.ipynb](notebooks/04-qwen-lora.ipynb), gắn dữ liệu từ 01 và chọn **T4 × 2**. Hai tác vụ chạy trên hai GPU riêng. Không cần nạp trọng số từ 02 hoặc 03.

1. **Ô 1–4:** kiểm tra môi trường, nạp bộ mã hóa và cấu hình. Trong ô 3, thay dòng `model_info = HfApi().model_info(MODEL_ID)` bằng đoạn dưới, giữ thụt lề. Nếu đã có `model_metadata.json`, kiểm tra phiên bản in ra trước khi tiếp tục.

   ```python
   model_info = HfApi().model_info(
       MODEL_ID, revision="aa8e72537993ba99e69dfaafa59ed015b17504d1"
   )
   ```

2. **Ô 5–7:** sau chuẩn hóa còn 26.815 câu huấn luyện, 8.864 câu phát triển và đủ 450 câu kiểm thử nhỏ. Hai tác vụ dùng chung đáp án tiếng Việt có thẻ `<Txxx>`. Phần hướng dẫn, câu hỏi và phần đệm nhận nhãn `-100` để chỉ tính lỗi trên đáp án.
3. **Ô 8–10:** nạp mô hình 4 bit, kiểm tra lan truyền ngược và chạy **50 bước đầu của tác vụ 1**. Giữ nguyên `checkpoint-50` trong phiên. Không cộng thêm 50 bước sau khi đã đạt đích 250.
4. **Ô 11–12:** kiểm tra dữ liệu xuất theo đúng thứ tự, rồi chạy song song. Tác vụ 1 tiếp tục từ bước 50, tác vụ 2 bắt đầu từ 0. Đợi cả hai báo `Final optimizer step: 250` và `Target reached: True`. Nếu dừng do giới hạn giờ, ghi nhận số bước thực tế.
5. **Ô 13–17:** nạp hai bộ tham số đã học, thử một câu, giải mã, suy luận đủ 450 câu mỗi tác vụ rồi chấm tự động. Ô 16 tạo `Judge.json` gồm 900 bản ghi. Ô 17 tính Precision, Recall, Micro-F1 Score và Macro-F1 Score dựa trên vị trí và nhãn trong câu gốc cho tác vụ 1, BLEU Score và Exact-text F1 Score cho tác vụ 2.
6. **Ô 18–23:** [nạp kết quả chấm để tính Judge-F1 Score cho tác vụ 2](#cham), tổng hợp bảng, vẽ ba hình và xuất kết quả. Tải riêng cả hai tệp `qwen_lora_results.zip` và `qwen_lora_adapters.zip` từ `/kaggle/working/`. Tệp thứ hai chứa tham số đã học, cần lưu riêng nếu muốn dùng lại mô hình.

### Cấu hình thực tế

| Tham số | Giá trị |
|---|---|
| Mô hình gốc | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), cố định trọng số gốc |
| Lượng tử hóa | NF4, lượng tử hóa hai lần, tính toán FP16 |
| LoRA | Hạng 16, hệ số 32, tỷ lệ bỏ 0,05, áp dụng cho `all-linear` |
| Mỗi bước cập nhật | 2 câu × 8 lượt tích lũy = 16 lượt mẫu |
| Lịch học | Tốc độ học đặt trước 0,0001, khởi động 151 bước, giữ lịch ban đầu 5.028 bước |
| Ngân sách | 250 bước mỗi tác vụ, khoảng 4.000 lượt mẫu, tương đương 0,149 vòng dữ liệu. Giới hạn 2,5 giờ cho mỗi tiến trình ở ô 12. |
| Chọn mô hình | Lấy trạng thái cuối ngân sách, không đánh giá trên `dev` để chọn phiên bản |
| Suy luận | Không kèm ví dụ, chọn đơn vị có xác suất cao nhất mỗi bước, tối đa 768 đơn vị sinh, tối đa 8 câu/lượt |

**Ba vòng dữ liệu là kế hoạch ban đầu tại ô 9.** Lần báo cáo dừng ở 250 bước mỗi tác vụ. Trên hai T4, 50 bước đầu mất khoảng 14 phút. Hai tiến trình ở ô 12 chạy đồng thời trong 55,39 và 72,43 phút. Suy luận song song mất khoảng 42 phút. Nên dự trù thêm thời gian tải, chuẩn bị và chấm ngoài sổ tay.

Ở tác vụ 1, 14 câu không ánh xạ được về nguyên văn được giữ lại với dự đoán rỗng. Ở tác vụ 2, ba câu lỗi cấu trúc vẫn được xét các cặp thẻ hoàn chỉnh. Xem [chẩn đoán](results/qwen_lora/output_diagnostics.csv) và [cấu hình đầy đủ](results/qwen_lora/experiment_summary.json).

<a id="cham"></a>

## 9. Nạp kết quả chấm và tính Judge-F1 Score

Hai sổ tay **không tự gọi giám khảo**. Có thể kiểm chứng Judge-F1 Score đã công bố ở mục 3, hoặc tiếp tục phiên Kaggle theo một trong hai trường hợp dưới đây. Nên gắn tệp chấm từ đầu phiên để tránh phải khởi động lại sau khi suy luận.

### 9.1. Dự đoán trùng với lần báo cáo

**Sổ tay 03, ô 19.** Tạo một bộ dữ liệu Kaggle từ [judge_results.json của 03](results/cross_lingual_ner/judge_results.json). Gắn vào sổ tay và thay `JUDGE_INPUT_DIR` bằng thư mục chứa tệp. Đường dẫn mặc định là `/kaggle/input/datasets/quocthai912/judge-f1-score`. Thư mục này chỉ nên có một tệp tên `judge_results.json`. Kiểm tra đủ 1.800 bản ghi, 339 bản ghi được đánh dấu cần rà soát. Chỉ dùng bảng cuối khi ô 24 xác nhận dự đoán trùng khớp.

**Sổ tay 04, ô 18.** Ô 16 xuất 900 bản ghi cho cả hai tác vụ. Ô 23 chỉ công bố 450 bản ghi tác vụ 2. Vì vậy, đổi tên tệp kết quả đơn thuần sẽ không qua kiểm tra mã băm của ô 18.

1. Lấy [judge_inputs.json](results/qwen_lora/judge_inputs.json) và [judge_results.json](results/qwen_lora/judge_results.json) từ **cùng thư mục Qwen**. Nên tải trực tiếp bản gốc từ GitHub để tránh Git trên Windows tự đổi kiểu xuống dòng. Đổi tên bản sao thứ hai thành `judge_results_qwen.json`. Đưa hai tệp vào cùng một thư mục đầu vào Kaggle, chỉ gắn một bản.
2. Trong ô 18, giữ nguyên các dòng đọc `JUDGE_EXPORT_PATH`, `source_payload` và `source_sha256`. Thay **duy nhất** dòng `assert judge_payload["metadata"]["input_sha256"] == source_sha256` bằng đoạn sau.

```python
archived = JUDGE_RESULTS_PATH.with_name("judge_inputs.json").read_bytes()
assert hashlib.sha256(archived).hexdigest() == judge_payload["metadata"]["input_sha256"]

def task2_index(payload):
    rows = [r for r in payload["records"] if r["task"] == "task2"]
    indexed = {r["record_id"]: r for r in rows}
    assert len(rows) == len(indexed) == 450
    return indexed

assert task2_index(json.loads(archived)) == task2_index(source_payload)
```

3. Chạy tiếp phần còn lại của ô 18. Đoạn trên kiểm tra mã băm đúng với tệp 450 bản ghi đã công bố, rồi so từng bản ghi tác vụ 2 với lần chạy hiện tại. Vẫn giữ tệp 900 bản ghi cho ô 23. Nếu có tệp chấm gốc khớp trực tiếp với `Judge.json` 900 bản ghi, dùng nguyên ô 18.

Mốc kiểm tra cho Qwen là **TP = 659, FP = 1.185, FN = 1.421**, tương ứng **Judge-F1 Score = 33,5882**. Cả 180 câu cần rà soát vẫn được tính điểm. Tên giám khảo hiển thị trong sổ tay là nhãn do nhóm cung cấp, chưa xác minh độc lập phiên bản mô hình thực thi.

### 9.2. Dự đoán mới hoặc thay đổi mô hình

Nếu kiểm tra nội dung thất bại, so lại dữ liệu, phiên bản trọng số, tách từ, cấu hình sinh và cách giải mã. Nếu dự đoán đã thay đổi, cần chấm lại các bản ghi bị ảnh hưởng và tính lại bảng tổng hợp. Không sửa mã băm để ép dùng kết quả cũ.

1. Lấy `judge_inputs.json` từ ô 18 của 03, hoặc `Judge.json` từ ô 16 của 04 và chỉ chấm các dòng `task2`. Giữ nguyên mã câu, đáp án, dự đoán và mã thực thể. Tham khảo trường `judging_protocol` trong tệp đầu vào.
2. Giao cho người chấm hoặc mô hình ngôn ngữ từng cặp đáp án và dự đoán. Mỗi thực thể chỉ ghép một lần. Chỉ tính đúng nếu cùng loại và tương đương đầy đủ về nghĩa. Không bổ sung thực thể ngoài danh sách. Mỗi cặp sai loại hoặc sai nghĩa được tính là 1 FP và 1 FN.
3. Ghi kết quả theo cấu trúc tệp mẫu của đúng sổ tay, gồm `metadata`, `records`, `summary` và các trường giao thức. Mỗi dòng giữ thông tin gốc, các cặp `matches`, mã chưa ghép, số `tp/fp/fn` và cờ `needs_review`. Với 04, ghi thêm `review_complete` sau khi chấm xong. Cộng TP, FP và FN theo từng cấu hình rồi tính Judge-F1 Score theo công thức Micro-F1 Score. Không lấy trung bình F1 Score của từng câu. Lưu các điểm chưa làm tròn trong JSON. Ô 20 của 03 còn kiểm tra hai trường `exact_text_tp` và `exact_text_micro_f1` trong từng dòng tổng hợp. Ô 18 của 04 yêu cầu `metadata.judging_status` là `Completed`.
4. Ghi mã SHA-256 của tệp đầu vào thực tế vào `metadata.source_file.sha256` cho 03 hoặc `metadata.input_sha256` cho 04. Nếu chấm trực tiếp từ `Judge.json` mới, dùng ô 18 gốc của 04. Ghi đúng giám khảo đã dùng, cập nhật điều kiện kiểm tra tên ở ô 18 của 04 và dòng hiển thị cố định ở ô 20 của 03 nếu thay giám khảo.
5. Nạp lại theo đúng tên tệp và chạy các ô tổng hợp, xuất kết quả. Nếu chưa chấm mới, báo cáo riêng các chỉ số tự động và ghi rõ chưa có Judge-F1 Score cho lần chạy đó.

<a id="demo"></a>

## 10. Chạy ứng dụng EnViMedNER Explorer

Phần này độc lập với việc chạy bốn sổ tay. Cấu hình trong [pyproject.toml](pyproject.toml) dành cho **Windows x64, Python 3.12** và PyTorch dùng CUDA 13.0. Chuẩn bị Git, [uv](https://docs.astral.sh/uv/), GPU NVIDIA và trình điều khiển tương thích. Mở PowerShell ở thư mục gốc sau khi tải mã.

```powershell
nvidia-smi
uv --version
uv python install 3.12
.\setup.bat
```

Đợi cài đặt và tải tài nguyên thành công, sau đó chạy:

```powershell
.\run.bat
```

Giữ cửa sổ dòng lệnh mở. Nếu trình duyệt chưa tự mở, dùng địa chỉ cục bộ hiện trong cửa sổ đó. Thử một câu mẫu có đáp án trước, sau đó nhập câu riêng. Dùng câu mẫu khi muốn đối chiếu dự đoán với chú giải. Câu tự nhập không có đáp án chuẩn để tính F1 Score.

Lần sau có thể chạy trực tiếp `run.bat` nếu tài nguyên còn đủ. Nếu thiếu trọng số, kết nối mạng và chạy lại `setup.bat` vì ứng dụng nạp tài nguyên cục bộ. Kết quả Qwen được kiểm tra trong sổ tay 04 và thư mục kết quả tương ứng.

## 11. Xử lý lỗi và lưu kết quả

| Hiện tượng | Cách xử lý |
|---|---|
| Không tìm thấy dữ liệu hoặc tìm thấy nhiều bản | Kiểm tra thư mục chứa `dataset_metadata.json`. Chỉ gắn một bản có đủ bốn tập. Sửa `DATA_DIR` trong 02 và 03 nếu tên tài khoản khác. |
| Lỗi đọc `HF_TOKEN` hoặc tải bị giới hạn | Kiểm tra quyền đọc, quyền truy cập khóa của sổ tay và kết nối mạng. Dùng lại bản dữ liệu đã tạo ở 01. |
| VnCoreNLP không khởi tạo | Kiểm tra `!java -version` và tài nguyên đã tải. Nếu máy ảo Java đã khởi tạo lỗi, mở phiên mới của riêng 02. |
| Sổ tay 04 chỉ thấy một GPU | Chọn lại T4 × 2 trước ô 1. Hai tiến trình ở ô 12 cần hai thiết bị riêng. |
| Thiếu biến khi chạy thẳng ô cuối | Chạy các ô tạo dữ liệu, hàm và dự đoán trong cùng phiên. Để xem điểm cũ, dùng mục 3. |
| Điểm chạy lại hơi khác | Kiểm tra đúng tập, số câu thực chấm, phiên bản dữ liệu và trọng số, thư viện, giới hạn sinh và số bước thực tế. Cùng hạt giống 42 không bảo đảm huấn luyện cho kết quả giống từng byte. |

Khi lưu lần chạy mới, giải nén vào thư mục riêng để giữ bản đối chiếu. Kết quả công bố gồm **5 tệp** ở 01, **14 tệp** ở 02, **17 tệp** ở 03 và **14 tệp** ở 04. Các thư mục `predictions/` chứa dự đoán chi tiết, `figures/` chứa hình và `paper_comparison.csv` chứa chênh lệch tính bằng điểm nhóm trừ điểm bài báo. Không đưa khóa truy cập, trọng số, trạng thái bộ tối ưu hay dữ liệu tạm vào kho mã.

## 12. Tài liệu và giấy phép

- Nhu Vo, Phuong Nguyen, Nu Uyen Phuong Le, Iñigo Jauregi Unanue, Dung D. Le, Massimo Piccardi và Wray Buntine (2026). [En-ViMedNER: An English-Vietnamese Parallel Biomedical Corpus with UMLS Semantic Type Annotations](https://aclanthology.org/2026.findings-emnlp.2392/). Xem Bảng 1–3, Bảng 10, mục 4.3 và phụ lục E, G, H.
- [Dữ liệu En-ViMedNER](https://huggingface.co/datasets/nhuvo/En-ViMedNER) · [ViPubMedDeBERTa-xsmall](https://huggingface.co/phuong-tk-nguyen/vipubmed-deberta-xsmall-en-vimedner-ner-vi) · [ViPubMedDeBERTa-base](https://huggingface.co/phuong-tk-nguyen/vipubmed-deberta-base-en-vimedner-ner-vi) · [Các mô hình của nhuvo](https://huggingface.co/nhuvo) · [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
- Mã nguồn dự án sử dụng [giấy phép MIT](LICENSE). Khi sử dụng lại dữ liệu hoặc trọng số, xem điều khoản của từng tài nguyên gốc. Ứng dụng phục vụ minh họa học thuật, không dùng để chẩn đoán.
