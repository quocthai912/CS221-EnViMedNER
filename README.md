<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin" style="border: none;">
    <img src="https://i.imgur.com/WmMnSRt.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology">
  </a>
</p>

<h1 align="center">CS221 - XỬ LÝ NGÔN NGỮ TỰ NHIÊN</h1>

## En-ViMedNER | Vietnamese Biomedical NER & Cross-lingual NER

![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Library-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=white)
![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)
![Gradio](https://img.shields.io/badge/Demo-Gradio-F97316?style=flat-square&logo=gradio&logoColor=white)
![QLoRA](https://img.shields.io/badge/Fine--Tuning-QLoRA-8E75FF?style=flat-square)

Nhóm tái lập một phần thực nghiệm trên bộ dữ liệu En-ViMedNER, gồm các cặp câu tiếng Anh và tiếng Việt được gán nhãn theo 21 loại thực thể y sinh. Hai Task dưới đây được trình bày trong bài báo [En-ViMedNER: An English-Vietnamese Parallel Biomedical Corpus with UMLS Semantic Type Annotations](https://arxiv.org/abs/2608.29890) của Vo và cộng sự (2026).

| Task                                   | Input          | Output                                                      |
| -------------------------------------- | -------------- | ----------------------------------------------------------- |
| **Task 1 - Vietnamese Biomedical NER** | Câu tiếng Việt | Vị trí và nhãn của từng thực thể y sinh trong câu gốc       |
| **Task 2 - Cross-lingual NER**         | Câu tiếng Anh  | Bản dịch tiếng Việt có đánh dấu và gán nhãn thực thể y sinh |

Nhóm sử dụng các checkpoint ViPubMedDeBERTa, NLLB và umT5 do tác giả công bố, sau đó xây dựng quy trình tiền xử lý, giải mã và đánh giá cho từng Task. Nhóm cũng fine-tune Qwen2.5-3B-Instruct bằng QLoRA để so sánh với kết quả few-shot trong Paper và xây dựng ứng dụng EnViMedNER Explorer để minh họa hai Task.

## 1. Tải mã nguồn

Mở terminal tại thư mục bạn muốn lưu dự án và chạy lần lượt hai lệnh dưới đây.

```bash
git clone https://github.com/quocthai912/CS221-EnViMedNER.git
cd CS221-EnViMedNER
```

| Đường dẫn             | Nội dung                                                                                   |
| --------------------- | ------------------------------------------------------------------------------------------ |
| `notebooks/`          | Mã nguồn và kết quả của từng bước trong 4 Notebook                                         |
| `results/`            | Bảng điểm, biểu đồ, dự đoán từng câu và kết quả chấm ngữ nghĩa dùng để tính Judge-F1 Score |
| `requirements/`       | Danh sách thư viện cần cài đặt cho từng Notebook                                           |
| `docs/experiments.md` | Phân tích chi tiết các thực nghiệm trong Notebook 01, 02 và 03                             |
| `app/` và `tests/`    | Mã nguồn và kiểm thử ứng dụng                                                              |

## 2. Kết quả thực nghiệm và so sánh với Paper

Các bảng dưới đây đặt kết quả tác giả công bố (**Paper**) cạnh kết quả nhóm chạy trên Kaggle (**Nhóm**). Các chỉ số đều được tính trên thang điểm 100 và làm tròn đến hai chữ số thập phân. Bạn có thể xem số liệu chi tiết trong tệp `paper_comparison.csv` ở từng thư mục kết quả.

### 2.1. Task 1 - Vietnamese Biomedical NER

Nhóm tính một dự đoán là đúng khi vị trí bắt đầu, vị trí kết thúc và nhãn đều khớp với thực thể tham chiếu. Chẳng hạn, nếu nhãn tham chiếu là `T038` cho cụm “ung thư phổi”, dự đoán “ung thư” vẫn bị tính sai dù có cùng nhãn.

Micro-F1 Score được tính bằng cách cộng số thực thể dự đoán đúng, dự đoán sai và bỏ sót trên toàn tập rồi tính F1 Score. Macro-F1 Score là trung bình cộng F1 Score của 21 loại thực thể.

#### `mini-test` · 450 câu · Bảng 2 của Paper

| Model                  | Nguồn | Precision | Recall | Micro-F1 Score | Macro-F1 Score |
| ---------------------- | ----- | --------: | -----: | -------------: | -------------: |
| ViPubMedDeBERTa-xsmall | Paper |     54,00 |  53,56 |          53,78 |              — |
| ViPubMedDeBERTa-xsmall | Nhóm  |     53,58 |  52,93 |          53,25 |          47,78 |
| ViPubMedDeBERTa-base   | Paper |     54,03 |  53,22 |          53,62 |              — |
| ViPubMedDeBERTa-base   | Nhóm  |     53,22 |  52,40 |          52,81 |          47,67 |
| Qwen2.5-3B (3-shot)    | Paper |      9,76 |   2,14 |           3,50 |              — |
| Qwen2.5-3B + QLoRA     | Nhóm  |     46,73 |  38,08 |          41,96 |          30,14 |

Trên `mini-test`, ViPubMedDeBERTa-xsmall đạt Micro-F1 Score cao nhất trong các mô hình nhóm chạy (**53,25**), cao hơn bản base 0,44 điểm và thấp hơn kết quả tương ứng trong Paper 0,53 điểm. Dấu “—” cho biết Bảng 2 của Paper không công bố Macro-F1 Score trên `mini-test`.

#### `test` · 8.947 câu · Bảng 2 và 10 của Paper

| Model                  | Nguồn | Precision | Recall | Micro-F1 Score | Macro-F1 Score |
| ---------------------- | ----- | --------: | -----: | -------------: | -------------: |
| ViPubMedDeBERTa-xsmall | Paper |     52,35 |  52,74 |          52,54 |          48,67 |
| ViPubMedDeBERTa-xsmall | Nhóm  |     51,56 |  51,90 |          51,73 |          48,23 |
| ViPubMedDeBERTa-base   | Paper |     52,86 |  52,54 |          52,70 |          49,01 |
| ViPubMedDeBERTa-base   | Nhóm  |     52,02 |  51,69 |          51,85 |          48,52 |

Nhóm chạy cả hai mô hình trên **8.947 câu** và tính điểm trên **8.887 câu**. Trong 60 câu còn lại, có những từ thuộc nhiều thực thể khác nhãn. Vì mỗi từ chỉ nhận được một nhãn trong chuỗi BIO, nhóm loại 60 câu này khỏi bước đánh giá. Phạm vi chấm điểm vì thế có thể khác Paper.

Trên `test`, bản base dẫn trước xsmall 0,12 điểm Micro-F1 Score. Cả hai bản đều thấp hơn Paper dưới 1 điểm. Nhóm chỉ đánh giá Qwen trên `mini-test`.

**Dữ liệu đối chiếu:** `results/vietnamese_ner/evaluation_summary.csv` và `results/qwen_lora/task1_results.csv`.

### 2.2. Task 2 - Cross-lingual NER

#### `mini-test` · 450 câu cho mỗi cấu hình · Bảng 3 của Paper

Nhóm đánh giá NLLB và umT5 trên cùng 450 câu tiếng Anh theo hai cách.

- **M1** dùng một mô hình để dịch và gắn nhãn thực thể ngay trong câu tiếng Việt.
- **M2** dùng một mô hình để dịch sang tiếng Việt, sau đó đưa bản dịch vào mô hình NER cùng họ để gắn nhãn thực thể.

BLEU Score đo mức độ trùng khớp giữa bản dịch đã bỏ thẻ và bản dịch tham chiếu. Judge-F1 Score đánh giá các thực thể trong bản dịch. Giám khảo có thể chấp nhận hai cách diễn đạt khác nhau nếu chúng cùng nghĩa và cùng nhãn.

Với Qwen, cột **Paper** dùng kết quả 3-shot và cột **Nhóm** dùng kết quả sau khi fine-tune bằng QLoRA.

| Model                       | BLEU Score (Paper) | BLEU Score (nhóm) | Judge-F1 Score (Paper) | Judge-F1 Score (nhóm) |
| --------------------------- | -----------------: | ----------------: | ---------------------: | --------------------: |
| NLLB-600M M1                |              48,63 |             49,49 |                  45,44 |                 49,27 |
| NLLB-600M M2                |              51,83 |             52,12 |                  40,87 |                 46,00 |
| umT5-base M1                |              29,85 |             28,49 |                  26,88 |                 24,36 |
| umT5-base M2                |              35,98 |             33,05 |                  24,62 |                 28,62 |
| Qwen2.5-3B (3-shot / QLoRA) |              38,73 |             42,03 |                   6,18 |                 33,59 |

Trong các cấu hình nhóm chạy, **NLLB-M2 đạt BLEU Score cao nhất (52,12)**, còn **NLLB-M1 đạt Judge-F1 Score cao nhất (49,27)**. So với M1, M2 tăng 2,63 điểm BLEU Score nhưng giảm 3,27 điểm Judge-F1 Score. Bản dịch gần với câu tham chiếu hơn vẫn có thể bỏ sót thực thể hoặc gán sai nhãn.

Paper cũng ghi nhận xu hướng này với NLLB. Riêng umT5, nhóm ghi nhận M2 cao hơn M1 về Judge-F1 Score, trong khi Paper ghi nhận M1 cao hơn.

Nhóm tính điểm trên cả 450 câu của mỗi cấu hình, kể cả những câu không có thực thể dự đoán. Nếu một câu có thẻ bị lỗi, nhóm vẫn giữ các thực thể có đủ cặp thẻ hợp lệ. Do cách xử lý thẻ và giám khảo của hai bên khác nhau, chênh lệch Judge-F1 Score với Paper chỉ dùng để tham khảo.

**Dữ liệu đối chiếu:** `results/cross_lingual_ner/evaluation_summary.csv` và `results/qwen_lora/task2_results.csv`.

### 2.3. Mở rộng - Qwen2.5-3B-Instruct trên `mini-test` · 450 câu cho mỗi Task

Trong Paper, tác giả lần lượt đưa 0, 1 hoặc 3 ví dụ vào prompt để hướng dẫn Qwen trả lời. Nhóm huấn luyện một LoRA adapter riêng cho mỗi Task trong 250 bước. Khi đánh giá, nhóm chỉ đưa hướng dẫn và câu đầu vào cho mô hình, không kèm ví dụ.

| Task   | Metric         | Paper 0-shot | Paper 1-shot | Paper 3-shot | Nhóm QLoRA |
| ------ | -------------- | -----------: | -----------: | -----------: | ---------: |
| Task 1 | Micro-F1 Score |         1,37 |         3,32 |         3,50 |      41,96 |
| Task 2 | BLEU Score     |        35,81 |        36,39 |        38,73 |      42,03 |
| Task 2 | Judge-F1 Score |         3,43 |         4,23 |         6,18 |      33,59 |

So với mốc 3-shot, nhóm ghi nhận **+38,46 điểm Micro-F1 Score ở Task 1** và **+3,30 điểm BLEU Score ở Task 2**. Hai bên khác nhau về dữ liệu huấn luyện, prompt và định dạng đầu ra. Để đo riêng tác động của QLoRA, cần chạy thêm Qwen gốc với cùng prompt và bộ đánh giá của nhóm.

## 3. Tái lập thực nghiệm trên Kaggle

### 3.1. Chuẩn bị môi trường

1. Tạo một Kaggle Notebook riêng cho mỗi tệp `.ipynb` trong thư mục `notebooks/`. Import tệp tương ứng, bật Internet và chọn phần cứng theo bảng bên dưới.
2. Với Notebook 02 và Notebook 03, vào **Add-ons → Secrets**, thêm Hugging Face token có quyền đọc, đặt tên là `HF_TOKEN` và cấp quyền truy cập cho từng Notebook.
3. Chạy Notebook 01 một lần để chuẩn bị dữ liệu. Sau đó, bạn có thể chạy độc lập Notebook 02, 03 hoặc 04 tùy theo thực nghiệm muốn tái lập.

Trong hướng dẫn này, số thứ tự Cell được tính từ trên xuống và chỉ tính các Cell chứa mã nguồn. Bạn có thể bỏ qua các Cell Markdown khi đếm.

| Notebook                     | Phần cứng  | Tệp thư viện trong `requirements/` |
| ---------------------------- | ---------- | ---------------------------------- |
| `01-data-preparation.ipynb`  | CPU        | `common.txt`                       |
| `02-vietnamese-ner.ipynb`    | 1 Tesla T4 | `vietnamese-ner.txt`               |
| `03-cross-lingual-ner.ipynb` | 1 Tesla T4 | `cross-lingual-ner.txt`            |
| `04-qwen-lora.ipynb`         | 2 Tesla T4 | `qwen-lora.txt`                    |

Nhóm chạy Notebook 02, 03 và 04 với Python 3.13.16 và PyTorch 2.11.0+cu130. Riêng Notebook 02 cần thêm Java để chạy VnCoreNLP. Nếu các Cell kiểm tra môi trường đều chạy thành công, bạn có thể chuyển sang bước chuẩn bị dữ liệu.

Nếu thiếu thư viện, hãy tải toàn bộ thư mục `requirements/` lên Kaggle dưới dạng một Dataset và thêm vào Notebook qua **Add Input**. Giữ các tệp trong cùng thư mục vì nhiều tệp cùng tham chiếu đến `common.txt`.

Ví dụ, với Notebook 03, hãy tạo một Cell tạm trước Cell 1 và chạy đoạn mã dưới đây. Đoạn mã sẽ tìm tệp `cross-lingual-ner.txt` trong `/kaggle/input/` và cài đặt các thư viện được liệt kê trong tệp. Với các Notebook khác, thay tên tệp theo bảng trên.

```python
from pathlib import Path
import subprocess, sys

req, = Path("/kaggle/input").rglob("cross-lingual-ner.txt")
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req)], check=True)
```

### 3.2. Notebook 01 - Chuẩn bị và kiểm tra dữ liệu En-ViMedNER

Notebook 01 tải dữ liệu từ Hugging Face và đóng gói thành một tệp ZIP. Bạn chỉ cần tạo Kaggle Dataset từ tệp này một lần để dùng chung cho cả bốn Notebook.

1. Chạy Cell 1. Trong Cell 2, tìm dòng `DATASET_REVISION = dataset_info.sha` và thay bằng dòng dưới đây để tải đúng phiên bản dữ liệu nhóm đã sử dụng.

   ```python
   DATASET_REVISION = "b5201d36bed87b246d2be8f87be4fe6bc1e097da"
   ```

2. Chạy lần lượt Cell 2 đến Cell 4. Khi Cell 4 hoàn tất, tải tệp `/kaggle/working/En-ViMedNER.zip` về máy và giải nén.
3. Tạo một Kaggle Dataset mới từ dữ liệu vừa giải nén. Kiểm tra xem tệp `dataset_metadata.json` có nằm cùng cấp với bốn thư mục `train/`, `dev/`, `test/` và `mini-test/` hay chưa.
4. Quay lại Notebook 01, chọn **Add Input** để thêm Dataset vừa tạo. Chạy Cell 5 đến Cell 13 để kiểm tra nội dung từng tệp, đối chiếu các chú giải có lỗi với dữ liệu gốc và thống kê số lượng thực thể.

Nếu sử dụng đúng phiên bản, bạn sẽ nhận được số lượng cặp câu như sau.

| Tập dữ liệu | Số cặp câu | Nhóm sử dụng để làm gì?                                                                                     |
| ----------- | ---------: | ----------------------------------------------------------------------------------------------------------- |
| `train`     |     27.013 | Huấn luyện hai LoRA adapter trong Notebook 04                                                               |
| `dev`       |      8.932 | Chuẩn bị dữ liệu validation cho Notebook 04. Lần huấn luyện 250 bước không dùng tập này để chọn checkpoint. |
| `test`      |      8.947 | Đánh giá hai phiên bản ViPubMedDeBERTa trong Notebook 02                                                    |
| `mini-test` |        450 | So sánh các mô hình trên cùng một tập câu trong Notebook 02, 03 và 04                                       |

Toàn bộ 450 câu trong `mini-test` đều thuộc `test`. Bạn không cần cộng thêm 450 câu khi tính tổng số cặp câu của bộ dữ liệu.

Notebook 01 ghi nhận ba chú giải tiếng Việt có lỗi ngay trong dữ liệu gốc. Một chú giải trong `dev` thiếu ký tự cuối của từ “Mỹ” và hai chú giải trong `test` không có vị trí bắt đầu, kết thúc. Bạn có thể xem chi tiết trong `/kaggle/working/results/data_preparation/audit_errors.json`.

Trên `mini-test`, Notebook 01 đếm được 2.086 chú giải tiếng Việt. Sau khi xử lý các chú giải trùng và chồng lấn, các Notebook tiếp theo dùng **2.080 thực thể tham chiếu** để tính điểm. Số câu vẫn là 450.

**Trước khi chạy Notebook 02, 03 hoặc 04**, hãy thêm Dataset vừa tạo vào Notebook tương ứng qua **Add Input**. Với Notebook 02 và 03, sửa biến `DATA_DIR` trong Cell 1 để trỏ đến thư mục chứa `dataset_metadata.json`. Với Notebook 04, Cell 5 tự tìm thư mục này trong `/kaggle/input/`.

### 3.3. Chọn đúng phiên bản mô hình cho Notebook 02 và 03

Theo mặc định, hai Notebook lấy phiên bản hiện có trên Hugging Face tại thời điểm chạy. Để dùng đúng checkpoint nhóm đã chạy, bạn cần lấy mã phiên bản của từng mô hình từ kết quả đã lưu trên GitHub.

| Notebook muốn chạy | Tệp cần sao chép từ thư mục dự án                    | Cell cần sửa |
| ------------------ | ---------------------------------------------------- | ------------ |
| Notebook 02        | `results/vietnamese_ner/experiment_metadata.json`    | Cell 3       |
| Notebook 03        | `results/cross_lingual_ner/experiment_metadata.json` | Cell 2       |

1. Sao chép tệp tương ứng với Notebook bạn muốn chạy và đổi tên **bản sao** thành `versions.json`. Hai tệp trong bảng chứa danh sách mô hình khác nhau, vì vậy hãy tạo một Dataset riêng cho mỗi bản sao.
2. Dùng **Add Input** để thêm Dataset tương ứng vào Notebook. Mỗi Notebook chỉ cần một tệp `versions.json`.
3. Thêm đoạn mã dưới đây vào đầu Cell được chỉ định trong bảng. Đoạn mã đọc danh sách phiên bản đã lưu vào biến `versions`.

   ```python
   import json
   from pathlib import Path

   path, = Path("/kaggle/input").rglob("versions.json")
   versions = json.loads(path.read_text(encoding="utf-8-sig"))["model_revisions"]
   ```

4. Trong cùng Cell, tìm dòng `info = api.model_info(model_id)`. Thay dòng này bằng **một trong hai dòng** dưới đây tùy theo Notebook và giữ nguyên độ thụt lề của dòng cũ.

   **Notebook 02 - Cell 3**

   ```python
   info = api.model_info(model_id, revision=versions[model_name])
   ```

   **Notebook 03 - Cell 2**

   ```python
   info = api.model_info(model_id, revision=versions[family][component])
   ```

Sau khi sửa, chạy Notebook từ Cell 1 theo hướng dẫn bên dưới. Khi đến Cell vừa sửa, bạn có thể đối chiếu giá trị `Revision` của từng mô hình với mã phiên bản trong `versions.json`.

### 3.4. Notebook 02 - Nhận diện thực thể tiếng Việt với ViPubMedDeBERTa

Notebook 02 đánh giá hai phiên bản xsmall và base trên cả `mini-test` và `test` của Task 1.

1. **Cell 1 đến Cell 6.** Notebook dùng VnCoreNLP để tách từ rồi lưu lại vị trí của từng từ trong câu gốc. Ví dụ, sau khi tách từ, “ung thư” trở thành `ung_thư`. Khi mô hình dự đoán một thực thể chứa từ này, Notebook dùng thông tin đã lưu để tìm đúng vị trí của “ung thư” trong câu ban đầu. Sau khi chạy Cell 6, kiểm tra kết quả tiền xử lý trên cả hai tập mini-test và test. Nếu tất cả các câu đều được xử lý thành công, mỗi tập sẽ hiển thị `Failed: 0`.
2. **Cell 7 đến Cell 10.** Notebook chạy bản xsmall trên 450 câu của `mini-test`. Nếu một từ được tách thành nhiều token, nhóm lấy nhãn của token đầu tiên làm nhãn cho cả từ. Sau đó, Notebook ghép các nhãn theo quy tắc IOB2 để xác định từng thực thể và so sánh với nhãn tham chiếu.
3. **Cell 11 và Cell 12.** Notebook dùng lại kết quả xsmall trên `mini-test`, chạy xsmall trên `test` và chạy base trên cả hai tập. Khi xem kết quả của `test`, bạn sẽ thấy 8.947 câu ở bước dự đoán và 8.887 câu ở bước tính điểm. Mục 2.1 giải thích vì sao hai con số này khác nhau.
4. **Cell 13 đến Cell 15.** Kiểm tra bảng kết quả có đủ bốn dòng, mỗi phiên bản mô hình có một dòng cho từng tập dữ liệu. Sau đó tải tệp `/kaggle/working/vietnamese_ner_results.zip` về máy.

### 3.5. Notebook 03 - Dịch và nhận diện thực thể với NLLB và umT5

Notebook 03 chạy bốn cấu hình NLLB-M1, NLLB-M2, umT5-M1 và umT5-M2 trên cùng 450 câu tiếng Anh của Task 2.

1. **Cell 1 đến Cell 6.** Notebook đọc từng cặp câu trong `mini-test`, thêm hướng dẫn cho từng mô hình và mã hóa câu tiếng Anh. Bản dịch tiếng Việt đi kèm được giữ lại để đánh giá.
2. **Cell 7 đến Cell 10.** Notebook chạy thử NLLB-M1 với giới hạn 256 token cho mỗi câu trả lời. Cell 10 giúp bạn xem những câu bị ngắt giữa chừng hoặc có thẻ thực thể bị lỗi.
3. **Cell 11 đến Cell 14.** Notebook tăng giới hạn lên 512 token và chạy lại NLLB-M1. Khi giải mã, nếu một thực thể thiếu thẻ đóng, Notebook vẫn giữ các thực thể khác có đủ cặp thẻ trong cùng câu. Cell 14 tính BLEU Score từ bản dịch sau khi bỏ thẻ.
4. **Cell 15 đến Cell 17.** Notebook dùng lại kết quả NLLB-M1 ở bước trước và chạy ba cấu hình còn lại. Với M2, đầu vào của mô hình NER là bản dịch do mô hình thứ nhất tạo ra.
5. **Cell 18.** Notebook xuất tệp `judge_inputs.json` gồm 1.800 bản ghi. Mỗi câu có bốn bản ghi, tương ứng với bốn cấu hình cần chấm.
6. **Cell 19 đến Cell 24.** Làm theo mục 4.1 để nạp kết quả chấm ngữ nghĩa. Sau khi Cell 24 kiểm tra thành công, tải tệp `/kaggle/working/cross_lingual_ner_results.zip` về máy.

### 3.6. Notebook 04 - Fine-tune Qwen2.5-3B-Instruct bằng QLoRA

Notebook 04 huấn luyện hai LoRA adapter độc lập trên cùng mô hình Qwen2.5-3B-Instruct. Adapter của Task 1 nhận câu tiếng Việt và gắn nhãn thực thể. Adapter của Task 2 nhận câu tiếng Anh và sinh bản dịch tiếng Việt có gắn nhãn.

1. **Cell 1 và Cell 2.** Bắt đầu một phiên Kaggle mới với hai GPU Tesla T4. Kiểm tra Notebook nhận đủ hai GPU và cả hai phép thử `NF4 forward pass` và `NF4 backward pass` đều trả về `PASSED`.
2. **Cell 3 đến Cell 7.** Trước khi chạy Cell 3, thay dòng `model_info = HfApi().model_info(MODEL_ID)` bằng đoạn mã dưới đây và giữ nguyên độ thụt lề của dòng cũ. Sau đó chạy đến hết Cell 7. Sau bước tiền xử lý, nhóm còn 26.815 mẫu trong `train`, 8.864 mẫu trong `dev` và đủ 450 câu trong `mini-test`.

   ```python
   model_info = HfApi().model_info(
       MODEL_ID, revision="aa8e72537993ba99e69dfaafa59ed015b17504d1"
   )
   ```

3. **Cell 8 đến Cell 10.** Notebook huấn luyện Task 1 trong 50 bước đầu để đo thời gian và lưu tiến độ tại `checkpoint-50`. Đây là 50 bước đầu tiên trong tổng số 250 bước của Task 1. Hãy giữ nguyên phiên Kaggle để Cell 11 có thể dùng lại checkpoint này.
4. **Cell 11 và Cell 12.** Notebook huấn luyện song song hai adapter. GPU 0 tiếp tục Task 1 từ bước 50 và chạy thêm 200 bước. GPU 1 bắt đầu Task 2 từ bước 0 và chạy đủ 250 bước. Mỗi tiến trình có giới hạn 2,5 giờ. Trước khi chuyển sang bước tiếp theo, kiểm tra cả hai Task đều hiển thị `Target reached: True` và `Final optimizer step: 250`.
5. **Cell 13 đến Cell 15.** Notebook nạp hai adapter vừa huấn luyện, chạy thử trên một câu rồi chạy toàn bộ `mini-test`. Mỗi Task tạo 450 dự đoán.
6. **Cell 16 và Cell 17.** Cell 16 lưu dự đoán của cả hai Task vào `Judge.json`. Cell 17 tính các chỉ số tự động, gồm Precision, Recall, Micro-F1 Score và Macro-F1 Score cho Task 1 cùng BLEU Score cho Task 2.
7. **Cell 18 đến Cell 23.** Làm theo mục 4.2 để tính Judge-F1 Score cho Task 2. Sau đó chạy các Cell còn lại để so sánh với Paper, vẽ biểu đồ và xuất kết quả.

**Vì sao Cell 9 hiển thị 3 epoch?** Đây là kế hoạch huấn luyện ban đầu. Từ Cell 11, nhóm giới hạn mỗi Task ở 250 bước cập nhật tham số. Với effective batch size bằng 16, mỗi adapter đã học từ khoảng 4.000 lượt mẫu, chưa hết một epoch. Nhóm dùng adapter ở bước 250 và không dùng tập `dev` để chọn checkpoint.

Nhóm sử dụng NF4 4-bit, FP16, LoRA rank 16, alpha 32, dropout 0,05 và learning rate 0,0001. Bạn có thể đối chiếu cấu hình thực tế trong `results/qwen_lora/experiment_summary.json`.

Trước khi kết thúc phiên Kaggle, hãy tải hai tệp trong `/kaggle/working/` về máy.

- `qwen_lora_results.zip` chứa các bảng kết quả, biểu đồ và dự đoán của hai Task.
- `qwen_lora_adapters.zip` chứa hai adapter đã huấn luyện. Hãy lưu tệp này nếu bạn muốn chạy lại mô hình mà không phải huấn luyện từ đầu.

## 4. Tính Judge-F1 Score cho Task 2

Ở Task 1, mô hình gắn nhãn trên chính câu tiếng Việt ban đầu nên Notebook có thể so sánh trực tiếp vị trí và nhãn của từng thực thể. Ở Task 2, mô hình tự dịch câu tiếng Anh trước khi trả về các thực thể. Chẳng hạn, bản dịch tham chiếu có thể viết “người cao tuổi” trong khi mô hình viết “người lớn tuổi”. Giám khảo sẽ xem xét hai cụm từ trong ngữ cảnh của câu để quyết định chúng có chỉ cùng một thực thể và mang cùng nhãn hay không.

Notebook 03 và 04 đọc kết quả chấm đã lưu để tính Judge-F1 Score. **Các Notebook không tự gửi dự đoán cho giám khảo.** Nếu chỉ cần các chỉ số tự động, bạn có thể dừng sau Cell 17 của mỗi Notebook. Nếu muốn xuất đầy đủ kết quả, hãy làm theo hướng dẫn tương ứng dưới đây.

### 4.1. Notebook 03 - Dùng lại kết quả chấm của NLLB và umT5

1. Trong thư mục dự án, mở `results/cross_lingual_ner/` và lấy tệp `judge_results.json`. Tệp này chứa kết quả giám khảo đã chấm cho 450 câu của từng cấu hình NLLB-M1, NLLB-M2, umT5-M1 và umT5-M2.
2. Tải tệp lên Kaggle dưới dạng một Dataset rồi chọn **Add Input** để thêm vào Notebook 03. Trong Cell 19, sửa `JUDGE_INPUT_DIR` để trỏ đến **thư mục chứa tệp** `judge_results.json`.
3. Sau khi Cell 18 đã xuất dự đoán của lần chạy hiện tại, chạy Cell 19. Kiểm tra Notebook đọc đủ 1.800 bản ghi và hiển thị kết quả của cả bốn cấu hình.
4. Chạy Cell 20 đến Cell 24. Trước khi xuất tệp ZIP, Cell 24 đối chiếu bản dịch, thực thể dự đoán và dữ liệu tham chiếu của từng câu với nội dung giám khảo đã chấm. Nếu có khác biệt, hãy làm theo mục 4.3 trước khi sử dụng điểm.

### 4.2. Notebook 04 - Dùng lại kết quả chấm của Qwen

**Bạn cần giữ nguyên tệp `Judge.json` do Cell 16 tạo ra và tải thêm hai tệp từ GitHub vào Notebook 04.** Ba tệp này có vai trò khác nhau.

| Tệp                  | Lấy ở đâu?                                  | Nội dung                                                                    |
| -------------------- | ------------------------------------------- | --------------------------------------------------------------------------- |
| `Judge.json`         | Cell 16 vừa tạo trong phiên Kaggle hiện tại | 450 dự đoán của Task 1 và 450 dự đoán của Task 2 trong lần bạn vừa chạy     |
| `judge_inputs.json`  | `results/qwen_lora/` trên GitHub            | 450 dự đoán của Task 2 mà nhóm đã gửi cho giám khảo, kèm dữ liệu tham chiếu |
| `judge_results.json` | `results/qwen_lora/` trên GitHub            | Kết quả giám khảo đã chấm cho 450 dự đoán trong `judge_inputs.json`         |

Ví dụ, với cùng một câu tiếng Anh, nếu lần chạy của nhóm dự đoán “ung thư phổi” nhưng lần bạn chạy lại chỉ dự đoán “ung thư”, điểm cũ có thể không còn đúng. Vì vậy, trước khi dùng lại điểm, cần kiểm tra xem **450 dự đoán Task 2 của bạn có trùng với 450 dự đoán mà giám khảo đã chấm hay không**.

#### Bước 1. Thêm hai tệp của nhóm vào Notebook 04

1. Trên máy của bạn, sao chép `judge_inputs.json` và `judge_results.json` từ `results/qwen_lora/` vào một thư mục mới.
2. Giữ nguyên tên `judge_inputs.json`. Đổi tên bản sao của `judge_results.json` thành `judge_results_qwen.json` để Cell 18 tìm đúng kết quả của Qwen.
3. Tạo một Kaggle Dataset từ thư mục này, sau đó chọn **Add Input** để thêm vào Notebook 04. Kiểm tra hai tệp nằm trong cùng một thư mục trên Kaggle.

Bạn không cần tải lại, đổi tên hay xóa bớt bản ghi trong `Judge.json`. Cell 18 sẽ đọc trực tiếp tệp mà Cell 16 đã tạo.

#### Bước 2. Sửa phần kiểm tra dữ liệu trong Cell 18

Mặc định, Cell 18 so sánh mã SHA-256 của toàn bộ tệp `Judge.json` với mã của tệp mà giám khảo đã nhận. Hai tệp chứa lần lượt 900 và 450 bản ghi nên mã của chúng sẽ khác nhau, ngay cả khi tất cả dự đoán của Task 2 đều giống nhau.

Trong Cell 18, tìm đúng dòng sau.

```python
assert judge_payload["metadata"]["input_sha256"] == source_sha256
```

**Chỉ thay dòng trên** bằng đoạn mã dưới đây. Giữ nguyên các dòng còn lại trong Cell 18.

```python
archived_path = JUDGE_RESULTS_PATH.with_name("judge_inputs.json")
archived_bytes = archived_path.read_bytes()
assert hashlib.sha256(archived_bytes).hexdigest() == judge_payload["metadata"]["input_sha256"], (
    "The archived judge inputs do not match the judge results."
)

def task2_index(payload):
    rows = [r for r in payload["records"] if r["task"] == "task2"]
    indexed = {r["record_id"]: r for r in rows}
    assert len(rows) == len(indexed) == 450, "Expected 450 unique Task 2 records."
    return indexed

archived_task2 = task2_index(json.loads(archived_bytes))
current_task2 = task2_index(source_payload)
changed_ids = sorted(
    key for key in archived_task2.keys() | current_task2.keys()
    if archived_task2.get(key) != current_task2.get(key)
)
assert not changed_ids, f"Task 2 records differ: {len(changed_ids)}. Examples: {changed_ids[:5]}"
print("Task 2 verification passed: 450/450 records matched.")
```

Đoạn mã kiểm tra hai điều. Trước hết, tệp `judge_inputs.json` phải đúng là tệp đi kèm với kết quả chấm của nhóm. Sau đó, đoạn mã lấy riêng 450 bản ghi của Task 2 từ `Judge.json` và đối chiếu từng bản ghi theo `record_id`. Bạn không cần tự so sánh từng câu.

#### Bước 3. Chạy Cell 18 và kiểm tra kết quả

- Nếu Cell 18 hiển thị `450/450 records matched` và kết thúc với `Status: SUCCESS`, bạn có thể dùng lại kết quả chấm. Với dữ liệu của nhóm, Judge-F1 Score của Qwen là **33,59**. Tiếp tục chạy Cell 19 đến Cell 23.
- Nếu bước kiểm tra đầu tiên báo lỗi, hãy kiểm tra xem cả hai tệp có được lấy từ cùng thư mục `results/qwen_lora/` hay không. Nếu nội dung tệp bị thay đổi khi tải về, hãy tải lại hai tệp gốc từ GitHub và chỉ đổi tên bản sao như bước 1.
- Nếu xuất hiện `Task 2 records differ`, thông báo sẽ cho biết số bản ghi khác nhau và một số mã để bạn kiểm tra. Hãy làm theo mục 4.3 nếu dự đoán thực sự đã thay đổi.

### 4.3. Khi nào cần chấm lại?

Nếu bản dịch, thực thể dự đoán hoặc dữ liệu tham chiếu thay đổi, bạn cần chấm lại các dự đoán liên quan trước khi báo cáo Judge-F1 Score cho lần chạy mới.

1. Gửi tệp dữ liệu đầu vào cho mô hình ngôn ngữ đóng vai trò giám khảo. Mỗi tệp đã chứa sẵn dữ liệu tham chiếu, kết quả dự đoán và quy tắc chấm ngữ nghĩa tại trường `judging_protocol`.
   - **Notebook 03:** Sử dụng tệp `judge_inputs.json` được xuất từ Cell 18. Chấm toàn bộ 1.800 bản ghi.
   - **Notebook 04:** Sử dụng tệp `Judge.json` được xuất từ Cell 16. Chỉ chấm 450 bản ghi có trường `task` bằng `task2`.

2. Gửi kèm tệp kết quả mẫu có sẵn trong thư mục dự án và yêu cầu giám khảo trả về kết quả mới theo đúng cấu trúc của tệp mẫu.
   - **Notebook 03:** `results/cross_lingual_ner/judge_results.json`
   - **Notebook 04:** `results/qwen_lora/judge_results.json`

   Giám khảo cần tuân thủ quy tắc trong `judging_protocol`. Mỗi thực thể dự đoán chỉ được ghép với tối đa một thực thể tham chiếu cùng nghĩa và cùng nhãn. Mỗi thực thể tham chiếu cũng chỉ được sử dụng một lần.

3. Lưu kết quả theo đúng cấu trúc của tệp mẫu. Ghi tên giám khảo thực tế và mã SHA-256 của tệp đầu vào đã dùng. Nếu giám khảo nhận trực tiếp `Judge.json` gồm 900 bản ghi, hãy giữ dòng kiểm tra SHA-256 gốc của Cell 18 trong Notebook 04 và cập nhật dòng kiểm tra tên giám khảo cho phù hợp.
4. Nạp kết quả mới vào Cell 19 của Notebook 03 hoặc Cell 18 của Notebook 04. Với mỗi cấu hình, Notebook cộng số thực thể khớp (TP), số dự đoán sai (FP) và số thực thể bỏ sót (FN) trên cả 450 câu rồi mới tính Judge-F1 Score.

Nếu chưa có kết quả chấm mới, bạn vẫn có thể báo cáo BLEU Score của Task 2 và các chỉ số tự động của Task 1.

## 5. Chạy ứng dụng EnViMedNER Explorer trên Windows

Bạn có thể chạy ứng dụng trực tiếp từ mã nguồn đã tải ở mục 1. Ứng dụng có môi trường riêng, vì vậy bạn không cần chạy lại bốn Notebook trên Kaggle trước khi mở ứng dụng.

Nhóm sử dụng Windows x64, Python 3.12 và GPU NVIDIA có driver tương thích với CUDA 13.0. Trước khi bắt đầu, hãy cài đặt `uv` và kết nối Internet để tải các thư viện và trọng số mô hình.

1. Mở PowerShell tại thư mục `CS221-EnViMedNER`, nơi chứa hai tệp `setup.bat` và `run.bat`.
2. Trong lần chạy đầu tiên, cài đặt Python 3.12 và thiết lập môi trường cho ứng dụng bằng hai lệnh dưới đây.

   ```powershell
   uv python install 3.12
   .\setup.bat
   ```

3. Sau khi cài đặt thành công, khởi động ứng dụng bằng lệnh sau.

   ```powershell
   .\run.bat
   ```

4. Mở địa chỉ hiển thị trong PowerShell bằng trình duyệt. Chọn một câu mẫu, chạy mô hình và đối chiếu các thực thể dự đoán với nhãn tham chiếu. Bạn cũng có thể nhập một câu bất kỳ bằng tiếng Việt để thử Task 1 hoặc một câu bất kỳ bằng tiếng Anh để thử Task 2.

Trong những lần sử dụng tiếp theo, bạn chỉ cần mở PowerShell tại thư mục dự án và chạy `.\run.bat`.
