# EnViMedNER Explorer

Ứng dụng Gradio chạy cục bộ để trình diễn nhận diện thực thể y sinh tiếng Việt, dịch Anh → Việt kèm gắn thẻ và xem [kết quả thực nghiệm](docs/experiments.md). Dùng cho học tập, không dùng để ra quyết định lâm sàng.

## Khởi động trên máy đã chuẩn bị

Nhấp đúp **run.bat** hoặc mở PowerShell tại thư mục kho mã và chạy

~~~powershell
.\run.bat
~~~

Giữ cửa sổ lệnh mở. Trình duyệt tự mở tại địa chỉ Gradio in ra, thường là http://127.0.0.1:7860. Nhấn Ctrl+C trong cửa sổ lệnh để dừng. Mỗi lần chạy chỉ cần một cửa sổ. Ứng dụng đọc tài nguyên từ đĩa và có thể trình diễn khi mất mạng.

## Cài lần đầu hoặc khôi phục tài nguyên

Dùng Windows x64, trình điều khiển NVIDIA tương thích CUDA 13.0 và [uv](https://docs.astral.sh/uv/). Nếu thiếu uv, cài bằng lệnh `winget install --id astral-sh.uv -e` rồi mở lại PowerShell. Cần kết nối mạng cho lần chuẩn bị đầu. Nên dành khoảng 20 GiB trống cho môi trường, bộ nhớ đệm và mô hình.

~~~powershell
.\setup.bat
.\run.bat
~~~

- `setup.bat` dùng `pyproject.toml` và `uv.lock` để tạo `.venv` với Python 3.12 riêng, Java qua jdk4py và PyTorch CUDA. Không cần sửa Python hệ thống, cài Java toàn máy hoặc bật WSL.
- Mô hình nằm trong `.resources/<mã phiên bản>/`. Trình chuẩn bị lấy định danh và phiên bản từ hai tệp `experiment_metadata.json` trong `results/`. Mỗi thư mục có bộ mã hóa, cấu hình và trọng số safetensors riêng. Mã băm SHA-256 của trọng số được kiểm tra khi chuẩn bị. Không cần khóa truy cập.
- `.resources/vncorenlp/` chứa VnCoreNLP 1.2 và hai tệp phân đoạn từ. Sổ tay không ghi mã commit của VnCoreNLP. Ứng dụng cố định bản `62bbc58fe5d113c898eae112656be97dcf50b3a0` và kiểm tra mã băm từng tệp.
- Giữ nguyên `results/` và đường dẫn kho mã. Nếu chuyển thư mục, tạo lại môi trường ảo từ đầu tại vị trí mới. Có thể giữ `.resources/` để tái sử dụng.

## Kịch bản trình diễn

Mỗi tab có hai câu **Khớp đáp án** và hai câu **Phân tích lỗi** lấy nguyên văn từ `results/cross_lingual_ner/judge_inputs.json`. Khung **Đáp án tham chiếu** hiển thị chú giải tiếng Việt đã chuẩn hóa. Ghi chú bên trái giải thích dự đoán từ lần thực nghiệm đã lưu. Kết quả trực tiếp chỉ xuất hiện sau khi bấm chạy. Khi sửa câu mẫu, ứng dụng ẩn đáp án và ghi chú để tránh so sánh với sai câu.

1. Ở **Tiếng Việt**, chọn **Nhịp tim chậm** rồi nhấn **Nhận diện thực thể**. Mở **Phân đoạn từ** để giải thích VnCoreNLP. ViPubMedDeBERTa-xsmall chọn nhãn ở mảnh đầu của từng từ và bỏ cụm không bắt đầu bằng nhãn B tương ứng. Vị trí tính trên câu gốc, từ 0 theo khoảng `[start, end)`.
2. Ở **Anh → Việt**, chọn **Voriconazole** và chạy **M1**. Mở **Đầu ra có thẻ** để đối chiếu với bản dịch. Bộ giải mã chỉ lấy cặp thẻ hoàn chỉnh và giữ thực thể ngoài cùng. Câu có lỗi vẫn có thể có thực thể hợp lệ.
3. Chạy **M2** hoặc **So sánh M1 và M2** với cùng câu. Cả hai nhận đúng tên thuốc và cụm “phân tích dữ liệu dọc” trong lần kiểm tra. Tiếp theo chọn **Điều trị bằng atropine** để phân tích lỗi M1 gộp tên thuốc vào cụm điều trị. M2 dùng trọng số dịch trước rồi dùng trọng số nhận diện tiếng Việt của NLLB. Đối chiếu bản dịch trung gian với câu sau giải mã. Vị trí tính trên câu tiếng Việt sau giải mã của từng mô hình.
4. Chọn một hoặc nhiều mã để lọc. Xóa lựa chọn để xem lại tất cả. **Tải JSON** giữ đầy đủ kết quả, **Tải CSV** xuất từng thực thể cùng ngữ cảnh. Câu không có thực thể vẫn có một dòng với các ô thực thể rỗng. CSV thêm dấu nháy đơn trước nội dung có thể bị bảng tính đọc như công thức. Dùng JSON khi cần giữ nguyên từng ký tự.
5. Mở **Kết quả thực nghiệm** để so sánh xsmall và base, NLLB và umT5. Xem các ví dụ đã chấm và biểu đồ. F1 thuộc các tập có đáp án đã lưu. Điểm nguyên văn và ngữ nghĩa Anh → Việt có khác biệt về giao thức so với bài báo. Không suy ra nhóm đã vượt tác giả.

Lần đầu có chi phí nạp. Thời gian trên giao diện đo từ lúc bắt đầu xử lý từng cấu hình đến khi giải mã xong, gồm cả nạp mô hình nếu có, không gồm chờ hàng đợi hay tải tệp. So sánh chạy tuần tự. Ứng dụng giữ xsmall và tối đa một thành phần NLLB trên GPU. Khi đổi thành phần, ứng dụng giải phóng trọng số NLLB cũ. M2 vì vậy có thể cần nạp lại hai thành phần. Nên mở ứng dụng và chạy thử trước buổi báo cáo.

## Kiểm tra và xử lý lỗi

~~~powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
~~~

- Python 3.13 trên máy có PyTorch bản CPU. Hãy dùng `run.bat` để chọn đúng môi trường. Kết quả kiểm tra mong đợi là `2.11.0+cu130 True`. Nếu CUDA không khả dụng, ứng dụng chạy CPU và có thể chậm.
- Khi mạng ngắt giữa lúc tải, chạy lại `setup.bat`. Giữ các tệp `.part` để tải tiếp. Tránh chạy hai lượt cài đồng thời vì uv khóa môi trường. Nếu chỉ thiếu mô hình, dùng `.\.venv\Scripts\python.exe -m envimedner.resources`.
- Nếu văn bản quá dài, tách thành câu ngắn. Giới hạn xsmall là 512 đơn vị mã hóa. NLLB nhận tối đa 256 đơn vị gồm tiền tố và ký hiệu đặc biệt ở mỗi bước, sinh tối đa 512 đơn vị mới. Ứng dụng báo khi chạm giới hạn sinh.
- Để kiểm tra trực tiếp cả ba luồng, dừng ứng dụng trước rồi chạy các lệnh sau. Kiểm thử chỉ dùng vài câu, không chạy lại sổ tay hoặc chấm ngữ nghĩa.

~~~powershell
$env:EXPLORER_LIVE = "1"
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
Remove-Item Env:EXPLORER_LIVE
~~~

## Lần kiểm tra trên máy trình diễn

Ngày 17/12/2026, máy chạy Windows với Python 3.12.15, uv 0.13.5, PyTorch 2.11.0+cu130, Transformers 5.20.2, Gradio 6.33.1 và RTX 4050 Laptop 6 GiB. Cả 10 kiểm thử đều qua khi bật `EXPLORER_LIVE`. Với mẫu `abs0600_sent12`, văn bản có thẻ, câu giải mã và thực thể của M1 và M2 khớp dự đoán đã lưu. Bản dịch trung gian M2 cũng khớp.

Trong Chrome, lượt so sánh câu trên mất 56,77 giây khi M1 đã nạp sẵn. M2 chiếm 43,82 giây, gồm 22,36 giây nạp trọng số. Đây là số đo một lần trên máy trình diễn. Hãy dành thời gian cho bước nạp trước khi chuyển mô hình. Với bộ ví dụ mới, dùng **Voriconazole** để giải thích từng bước của M2.

## Tổ chức mã

| Đường dẫn | Vai trò |
| --- | --- |
| `app/src/envimedner/app.py` và `app/src/envimedner/style.css` | Ba tab Gradio, sự kiện và giao diện |
| `app/src/envimedner/resources.py` | Phiên bản, tải và kiểm tra tài nguyên |
| `app/src/envimedner/inference.py` | Nạp mô hình, quản lý GPU, mã hóa và suy luận |
| `app/src/envimedner/decoding.py` | Ánh xạ vị trí, BIO và phục hồi cặp thẻ từ sổ tay 02–03 |
| `app/src/envimedner/output.py` | Tên loại tiếng Việt, tô màu, lọc và xuất tệp |
| `app/src/envimedner/experiments.py` | Đọc bảng, câu mẫu và đáp án nghiệm thu |
| `tests/` | Kiểm thử đơn vị và kiểm thử trực tiếp có thể bật riêng |
