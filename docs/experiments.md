# Thực nghiệm En-ViMedNER

Tài liệu tổng hợp ba sổ tay bản cuối: nguồn tài nguyên kế thừa, phần nhóm tự triển khai, quy trình xử lý, kết quả, khác biệt với bài báo và hướng dẫn chạy lại. Số liệu lấy từ mã nguồn và đầu ra đã lưu; phần đối chiếu sử dụng Bảng 1, 2, 3, 8, 10, Mục 4.3 và các Phụ lục E, G, H của bài báo.

## 1. Mục tiêu, phạm vi và sản phẩm

Nhóm triển khai hai bài toán:

1. **Nhận diện thực thể y sinh tiếng Việt:** nhận câu tiếng Việt, trả về thực thể, nhãn ngữ nghĩa và vị trí trong chính câu đầu vào.
2. **Nhận diện thực thể y sinh Anh → Việt:** nhận câu tiếng Anh, sinh bản dịch tiếng Việt có nhãn thực thể, rồi trích xuất câu và thực thể từ đầu ra đó.

Nhóm **dùng trọng số đã được công bố, không huấn luyện lại và không đề xuất kiến trúc mô hình mới**. Phần thực hiện của nhóm là tổ chức quy trình chạy, kiểm tra dữ liệu, ánh xạ vị trí, giải mã, đánh giá, phân tích và đóng gói kết quả.

| Sổ tay | Công việc hoàn thành | Phạm vi dữ liệu |
|---|---|---|
| [01-data-preparation.ipynb](../notebooks/01-data-preparation.ipynb) | Thu thập, đóng gói, kiểm tra kỹ thuật và thống kê dữ liệu | Toàn bộ bốn thư mục dữ liệu |
| [02-vietnamese-ner.ipynb](../notebooks/02-vietnamese-ner.ipynb) | Suy luận và đánh giá ViPubMedDeBERTa-xsmall, ViPubMedDeBERTa-base | `mini-test`: 450 câu; suy luận đủ `test`: 8.947 câu |
| [03-cross-lingual-ner.ipynb](../notebooks/03-cross-lingual-ner.ipynb) | Suy luận và đánh giá NLLB-M1, NLLB-M2, umT5-M1, umT5-M2 | 450 câu `mini-test` cho mỗi cấu hình |

Có **tám lượt thực nghiệm được báo cáo**: bốn tổ hợp mô hình/tập dữ liệu ở sổ tay 02 và bốn cấu hình ở sổ tay 03. Đây không phải tám kiến trúc mới. Các mô hình khác trong bài báo, hướng Việt → Anh và các thiết lập dùng mô hình ngôn ngữ lớn với ví dụ hướng dẫn nằm ngoài phạm vi hoàn thành.

M3 là hướng nhận diện thực thể tiếng Anh trước, sau đó dịch câu đã gắn nhãn. Trong phạm vi khảo sát và hiện thực của ba sổ tay, nhóm chưa xác định được trọng số dịch giữ nhãn phù hợp để hoàn thành hướng này. Không suy rộng thành khẳng định tác giả chưa từng công bố trọng số M3 ở bất kỳ nơi nào.

## 2. Nhóm kế thừa gì và tự xây dựng gì?

### 2.1. Tài nguyên kế thừa

Trọng số là các tham số mô hình đã học trong quá trình huấn luyện; tệp cấu hình chỉ mô tả cách tổ chức mô hình. Nhóm nạp cấu hình, bộ mã hóa văn bản và trọng số công bố để suy luận. Viết mã nạp và sử dụng chúng không có nghĩa nhóm đã huấn luyện ra các trọng số đó.

- **Dữ liệu:** `nhuvo/En-ViMedNER`, gồm câu song ngữ, vị trí ký tự, liên kết chú giải và hệ thống 21 loại ngữ nghĩa UMLS. Nhóm không xây dựng lại bộ ngữ liệu hoặc thực hiện lại quy trình gán nhãn y sinh của tác giả.
- **Trọng số tiếng Việt:** hai mô hình dưới tài khoản `phuong-tk-nguyen`, đã tinh chỉnh trên En-ViMedNER.
- **Trọng số sinh Anh → Việt:** sáu bộ trọng số dưới tài khoản `nhuvo`, gồm ba thành phần cho mỗi họ NLLB và umT5. M1 và M2 cùng họ nhưng sử dụng các trọng số đã tinh chỉnh cho nhiệm vụ khác nhau.
- **Tài liệu mô hình:** cấu hình, bộ mã hóa, tiền tố nhiệm vụ và thông tin ngôn ngữ được công bố cùng mô hình.
- **Thư viện:** Transformers và PyTorch để nạp mô hình, mã hóa và suy luận; VnCoreNLP qua `py_vncorenlp` để phân đoạn từ; `seqeval` để trích xuất/chấm BIO; SacreBLEU để chấm bản dịch; pandas và Matplotlib để tổng hợp, trực quan hóa.

| Bài toán/thành phần | Định danh trọng số đã dùng |
|---|---|
| Tiếng Việt, bản nhỏ | `phuong-tk-nguyen/vipubmed-deberta-xsmall-en-vimedner-ner-vi` |
| Tiếng Việt, bản cơ sở | `phuong-tk-nguyen/vipubmed-deberta-base-en-vimedner-ner-vi` |
| NLLB-M1 | `nhuvo/nllb-600m-en-vimedner-direct-trans-ner-en2vi` |
| NLLB-M2, dịch | `nhuvo/nllb-600m-en-vimedner-mt-en2vi` |
| NLLB-M2, nhận diện tiếng Việt | `nhuvo/nllb-600m-en-vimedner-ner-vi` |
| umT5-M1 | `nhuvo/umt5-base-en-vimedner-direct-trans-ner-en2vi` |
| umT5-M2, dịch | `nhuvo/umt5-base-en-vimedner-mt-en2vi` |
| umT5-M2, nhận diện tiếng Việt | `nhuvo/umt5-base-en-vimedner-ner-vi` |

Phiên bản từng trọng số được lưu trong `experiment_metadata.json` của mỗi nhóm kết quả. Các mô hình nhận diện tiếng Anh có được khảo sát trong sổ tay 03 nhưng không thuộc thành phần đã chạy để tạo bốn kết quả cuối.

### 2.2. Phần nhóm tự triển khai

| Hạng mục | Phần nhóm thực hiện | Phần dùng lại |
|---|---|---|
| Chuẩn bị dữ liệu | Đóng gói dùng chung trên Kaggle, ghi phiên bản và số mẫu | Bộ ngữ liệu gốc và Git |
| Kiểm tra dữ liệu | Kiểm tra cấu trúc, vị trí, chuỗi thực thể, nhãn, liên kết song ngữ; đối chiếu ba mẫu lỗi với nguồn | Dữ liệu/chú giải do tác giả phát hành |
| Ánh xạ ký tự | `build_offset_map` xử lý khoảng trắng, dấu gạch dưới và một số cách đặt dấu tiếng Việt | Kết quả phân đoạn của VnCoreNLP |
| Giải mã tiếng Việt | Chọn nhãn ở mảnh từ đầu tiên, khôi phục vị trí câu gốc và kiểm tra điểm bắt đầu BIO | Bộ mã hóa của mô hình và `get_entities` của `seqeval` |
| Chấm tiếng Việt | Chuẩn hóa chú giải, chuyển vị trí thành BIO, ghi câu/chú giải bị loại, kiểm tra số đếm | Các hàm tính điểm của `seqeval` |
| Kết nối M1/M2 | Chuẩn bị tiền tố, ngôn ngữ và lô dữ liệu; chuyển bản dịch vào bước nhận diện; lưu đầu ra trung gian | Mô hình và phương thức sinh của Transformers |
| Giải mã thẻ | Phục hồi cặp thẻ hoàn chỉnh, ánh xạ tên loại về mã `Txxx`, giữ thực thể ngoài cùng | `HTMLParser` của Python; không viết thư viện phân tích cú pháp từ đầu |
| Chấm xuyên ngôn ngữ | Ghép nguyên văn theo từng câu có giữ số lần xuất hiện; chuẩn bị dữ liệu chấm ngữ nghĩa và tổng hợp số đếm | SacreBLEU; trợ lý ChatGPT chấm ngữ nghĩa ngoài sổ tay |
| Báo cáo và tái lập | Kiểm tra dự đoán khớp dữ liệu đã chấm; xuất bảng, biểu đồ, cấu hình, dự đoán và mã băm | pandas, Matplotlib và các thư viện đọc/ghi tệp |

Đóng góp triển khai là **lớp xử lý và đánh giá bao quanh mô hình công bố**. Nhóm không nhận phần phân đoạn từ, mô hình học sâu, bộ mã hóa hoặc công thức F1 của thư viện là thuật toán mới của mình.

## 3. Dữ liệu và kết quả kiểm tra

### 3.1. Cấu trúc, phiên bản và số lượng

Mỗi mẫu có một cặp câu Anh–Việt và các chú giải thực thể. Chú giải gồm văn bản, vị trí bắt đầu/kết thúc và mã loại ngữ nghĩa. Khoảng `[start, end)` không tính ký tự tại `end`. UMLS là hệ thống thuật ngữ y sinh; mã ngữ nghĩa giúp hai ngôn ngữ dùng chung bộ nhãn, chẳng hạn T103 cho chất hóa học và T017 cho cấu trúc giải phẫu.

Phiên bản dữ liệu của các kết quả trong tài liệu:

```text
nhuvo/En-ViMedNER
b5201d36bed87b246d2be8f87be4fe6bc1e097da
```

| Tập | Số cặp câu | Số cặp thực thể theo chú giải tiếng Anh |
|---|---:|---:|
| `train` | 27.013 | 122.017 |
| `dev` | 8.932 | 40.844 |
| `test` | 8.947 | 40.088 |
| Tổng ba tập chính | **44.892** | **202.949** |
| `mini-test` | 450 | 2.086 |

`mini-test` lấy từ `test`, không phải 450 câu mới ngoài bộ ngữ liệu. Tổng **45.342 tệp mẫu** được kiểm tra là tổng tệp trong bốn thư mục, bao gồm phần lưu lặp của `mini-test`; không được trình bày thành 45.342 cặp câu độc lập.

Sổ tay 01 đối chiếu theo tên tệp và chú giải phía tiếng Anh: tìm đủ 450 mẫu tương ứng trong `test`, không thiếu mẫu và không khác chú giải tiếng Anh. Kiểm tra này không đồng nghĩa đã so từng byte của toàn bộ nội dung song ngữ.

Số lượng ba tập chính và phân bố 21 nhãn khớp Bảng 1, Bảng 8. Riêng `mini-test`, phiên bản nhóm dùng có **2.086 cặp thực thể**, còn bài báo ghi **2.085**. Đây là chênh lệch đã ghi nhận; ba sổ tay chưa đủ bằng chứng xác định nguyên nhân là cập nhật dữ liệu hay lỗi thống kê.

### 3.2. Ba bất thường kỹ thuật

Trong 45.342 tệp được kiểm tra, có 45.339 tệp qua kiểm tra và ba tệp có bất thường, tương ứng **99,9934%** qua bộ kiểm tra kỹ thuật của nhóm.

| Tập và mẫu | Bất thường | Cách nhóm xử lý |
|---|---|---|
| `dev/abs0641/abs0641_sent03.json` | Chú giải ghi “Mỹ”, nhưng `[37, 38)` chỉ lấy được “M” | Ghi nhận, không sửa dữ liệu gốc; không dùng tập này để chấm kết quả cuối |
| `test/abs0024/abs0024_sent11.json` | Một thực thể có vị trí và chuỗi rỗng | Sổ tay 02 bỏ riêng chú giải không có vị trí, giữ những chú giải khác trong câu |
| `test/abs0058/abs0058_sent14.json` | Một thực thể có vị trí và chuỗi rỗng | Xử lý tương tự mẫu phía trên |

Cả ba tệp có mã băm trùng với nội dung tải trực tiếp từ nguồn chính thức tại đúng phiên bản. Các bất thường đã có trong bản phát hành sử dụng, không phát sinh khi đóng gói lên Kaggle.

Tỷ lệ qua kiểm tra chỉ xác nhận sự hợp lệ về **cấu trúc, vị trí và liên kết chú giải theo các quy tắc đã viết**, không chứng minh 99,9934% chú giải đúng về ý nghĩa y sinh hoặc chất lượng dịch.

### 3.3. Phân bố nhãn và ý nghĩa đối với đánh giá

Ba nhãn nhiều nhất là T038: 41.355, T103: 37.335 và T058: 24.266; cộng lại chiếm khoảng **50,73%** tổng 202.949 cặp. Ngược lại, T022 chỉ có 495 và T091 có 915 cặp.

Điểm gộp toàn bộ thực thể vì thế chịu ảnh hưởng lớn từ các nhãn xuất hiện nhiều. Nhóm báo cáo thêm F1 trung bình theo nhãn ở bài toán tiếng Việt để mỗi nhãn được tính ngang nhau. Tuy nhiên, không thể chỉ từ tần suất kết luận một nhãn chắc chắn dễ hoặc khó; ba sổ tay chưa xuất bảng F1 riêng cho từng nhãn của nhóm.

## 4. Sổ tay 02: Nhận diện thực thể tiếng Việt

### 4.1. Luồng từ đầu vào đến đầu ra

**Câu gốc → phân đoạn từ → mã hóa thành các mảnh từ → suy luận nhãn → chọn nhãn ở mảnh đầu mỗi từ → ghép thực thể → ánh xạ về câu gốc → đánh giá.**

1. VnCoreNLP có thể biến `hóa học` thành `hoá_học`, vừa nối từ vừa đổi cách đặt dấu. Nhóm giữ câu gốc và tự lập bảng ánh xạ ký tự, thay vì dùng vị trí trong câu đã phân đoạn để cắt câu gốc.
2. Một từ không nhất thiết ứng với một đơn vị mã hóa. Trong mẫu của sổ tay, `EZH2` thành `▁EZ`, `H`, `2`. Nhóm lấy nhãn của mảnh đầu làm nhãn từ; khi trích xuất vẫn lấy cả từ `EZH2`.
3. Có 43 nhãn: `O` và hai nhãn bắt đầu/tiếp tục cho mỗi loại ngữ nghĩa, tức `1 + 2 × 21`.
4. Nhóm tái sử dụng `get_entities`, sau đó chỉ giữ thực thể bắt đầu đúng bằng `B-...`. Chuỗi `O, I-T038` không tự được sửa thành một thực thể bắt đầu bằng `B-T038`.
5. Kết quả cuối chứa vị trí bắt đầu, kết thúc, văn bản và nhãn trong câu tiếng Việt gốc.

Trong BIO, `B-T017` bắt đầu một thực thể T017, `I-T017` tiếp tục thực thể đó và `O` là phần ngoài thực thể. Ví dụ `B-T038, I-T038` tạo một thực thể T038 kéo dài qua hai vị trí được gán nhãn; `B-T038, B-T038` mở hai thực thể riêng.

Ánh xạ hoàn thành cho **8.947/8.947** câu `test` và **450/450** câu `mini-test`, không có lỗi ánh xạ. Đây là tỷ lệ thành công của tiền xử lý, không phải độ chính xác nhận diện.

### 4.2. Chuẩn hóa và chấm

Nhóm loại chú giải trùng, giữ thực thể ngoài cùng nếu lồng nhau, gộp thực thể chồng lấn cùng nhãn. Nếu vẫn chồng lấn khác nhãn, nhóm ghi mã câu và loại câu khỏi lượt chấm: một vị trí không thể mang hai nhãn trong biểu diễn BIO đang dùng.

- `mini-test`: chấm đủ **450 câu**, với **2.080 thực thể tham chiếu** sau chuẩn hóa từ 2.086 chú giải ban đầu.
- `test`: suy luận đủ **8.947 câu**, chấm **8.887 câu**, loại **60 câu** do chồng lấn khác nhãn. Sau chuẩn hóa và lọc còn **38.678 thực thể tham chiếu**.
- Hai chú giải có vị trí rỗng được bỏ riêng; 60 câu bị loại không phải do hai chú giải này.

**Tác giả cũng loại câu chồng lấn khác nhãn:** Phụ lục G ghi 128 trường hợp trên cả ba tập huấn luyện, phát triển và kiểm thử. Không đối chiếu trực tiếp số đó với 60 câu ở riêng tập kiểm thử của nhóm. Chưa xác nhận hai bên giữ lại đúng cùng danh sách câu.

Cả tham chiếu và dự đoán được chuyển sang BIO theo **ký tự của câu gốc**, rồi chấm bằng `seqeval` ở chế độ IOB2 nghiêm ngặt. Thực thể chỉ đúng khi **cùng vị trí bắt đầu, vị trí kết thúc và nhãn**. Sổ tay còn đối chiếu F1 với số đếm giao nhau của các bộ `(start, end, label)`.

Ví dụ đáp án là “ung thư phổi”, dự đoán chỉ lấy “ung thư” thì không đúng: một thực thể dự đoán sai và một thực thể đáp án bị bỏ sót.

### 4.3. Cách đọc độ đo

- **Precision (Độ chính xác):** trong số thực thể đã dự đoán, bao nhiêu thực thể đúng.
- **Recall (Độ bao phủ):** trong số thực thể tham chiếu, bao nhiêu được nhận diện đúng.
- **Micro-F1 (F1 tổng thể):** gộp số đúng, sai và bỏ sót của tất cả câu/nhãn rồi tính F1.
- **Macro-F1 (F1 trung bình theo nhãn):** tính F1 từng nhãn rồi lấy trung bình; mỗi nhãn có trọng số ngang nhau.

Gọi TP là số thực thể đúng, FP là số dự đoán sai và FN là số bị bỏ sót. Trên thang 0–100:

```text
Độ chính xác = 100 × TP / (TP + FP)
Độ bao phủ   = 100 × TP / (TP + FN)
F1 tổng thể  = 200 × TP / (2 × TP + FP + FN)
```

F1 tổng thể không phải trung bình F1 từng câu. Mã nguồn quy định trả về 0 khi mẫu số bằng 0.

### 4.4. Kết quả và so sánh hai mô hình

| Mô hình | Tập | Số câu được chấm | Độ chính xác | Độ bao phủ | F1 tổng thể | F1 trung bình theo nhãn |
|---|---|---:|---:|---:|---:|---:|
| ViPubMedDeBERTa-base | `mini-test` | 450 | 53,2227 | 52,4038 | 52,8101 | 47,6663 |
| ViPubMedDeBERTa-xsmall | `mini-test` | 450 | 53,5766 | 52,9327 | 53,2527 | 47,7810 |
| ViPubMedDeBERTa-base | `test` | 8.887 | 52,0162 | 51,6935 | 51,8543 | 48,5173 |
| ViPubMedDeBERTa-xsmall | `test` | 8.887 | 51,5643 | 51,9003 | 51,7318 | 48,2270 |

- Trên tập nhỏ, bản xsmall cao hơn base **0,4426 điểm F1 tổng thể**. Trên 8.887 câu `test` được giữ lại, base cao hơn **0,1225 điểm**. Mô hình lớn hơn không thắng trên mọi tập.
- Trên phần `test` được chấm, base có độ chính xác cao hơn **0,4519 điểm**, còn xsmall có độ bao phủ cao hơn **0,2068 điểm**. Base có lợi nhẹ về tỷ lệ dự đoán đúng; bản nhỏ có lợi nhẹ về khả năng tìm đủ thực thể.
- F1 trung bình theo nhãn thấp hơn F1 tổng thể ở cả hai mô hình, gợi ý hiệu quả chưa đồng đều giữa các nhãn. Chưa đủ dữ liệu để quy toàn bộ khoảng cách cho nhãn hiếm.
- Đây là các chênh lệch quan sát ở lần chạy đã lưu. Nhóm chưa kiểm định ý nghĩa thống kê của những khoảng cách nhỏ này.

### 4.5. Đối chiếu bài báo

Nguồn tham chiếu là Bảng 2 và Bảng 10. Chênh lệch bằng điểm nhóm trừ điểm bài báo, tính bằng **điểm số**, không phải phần trăm cải thiện tương đối.

| Mô hình | Tập | F1 tổng thể bài báo | F1 tổng thể nhóm | Chênh lệch | F1 theo nhãn bài báo | F1 theo nhãn nhóm |
|---|---|---:|---:|---:|---:|---:|
| ViPubMedDeBERTa-base | `mini-test` | 53,62 | 52,8101 | −0,8099 | Không báo cáo ở bảng đối chiếu | 47,6663 |
| ViPubMedDeBERTa-xsmall | `mini-test` | 53,78 | 53,2527 | −0,5273 | Không báo cáo ở bảng đối chiếu | 47,7810 |
| ViPubMedDeBERTa-base | `test` | 52,70 | 51,8543 | −0,8457 | 49,01 | 48,5173 |
| ViPubMedDeBERTa-xsmall | `test` | 52,54 | 51,7318 | −0,8082 | 48,67 | 48,2270 |

Cả 14 giá trị độ chính xác, độ bao phủ, F1 tổng thể và F1 theo nhãn được đối chiếu trong sổ tay đều chênh dưới một điểm. Nhóm tái hiện được mức hiệu quả gần công bố và giữ được thứ tự hai mô hình theo F1 tổng thể ở từng tập.

Tuy nhiên, **gần điểm số không chứng minh giao thức giống hệt**: biểu diễn BIO theo ký tự, căn chỉnh nhãn và danh sách câu giữ lại chưa được xác nhận trùng hoàn toàn với triển khai tác giả. Bảng chi tiết nằm trong [paper_comparison.csv](../results/vietnamese_ner/paper_comparison.csv).

### 4.6. Thời gian và lựa chọn mô hình

| Mô hình | Tập | Số câu suy luận | Thời gian (giây) | Câu/giây |
|---|---|---:|---:|---:|
| ViPubMedDeBERTa-base | `mini-test` | 450 | 3,5669 | 126,16 |
| ViPubMedDeBERTa-xsmall | `mini-test` | 450 | 1,4381 | 312,92 |
| ViPubMedDeBERTa-base | `test` | 8.947 | 70,2701 | 127,32 |
| ViPubMedDeBERTa-xsmall | `test` | 8.947 | 25,4175 | 352,00 |

Cả hai dùng lô 32 câu. Trên toàn bộ 8.947 câu suy luận, bản nhỏ nhanh hơn khoảng **2,76 lần**, trong khi F1 tổng thể trên phần được chấm thấp hơn khoảng **0,12 điểm**. Bản nhỏ là ứng viên hợp lý cho chức năng nhận diện tiếng Việt của ứng dụng minh họa; base có thể giữ để so sánh khi ưu tiên mức F1 cao nhất trong lần chạy này.

Thời gian gồm mã hóa theo lô, suy luận và giải mã trong hàm chạy, không gồm toàn bộ thời gian tải mô hình hoặc phân đoạn dữ liệu trước đó. Đây là tốc độ theo lô của một lần chạy, không phải độ trễ một yêu cầu tương tác.

## 5. Sổ tay 03: Nhận diện thực thể Anh → Việt

### 5.1. M1 và M2 hoạt động thế nào?

**M1: câu tiếng Anh → mô hình sinh trực tiếp câu tiếng Việt có thẻ → giải mã thành câu và thực thể.** Một mô hình đã tinh chỉnh sinh cả bản dịch và thẻ trong cùng chuỗi đầu ra; không có hai mô hình độc lập chạy đồng thời.

**M2: câu tiếng Anh → mô hình dịch → câu tiếng Việt thường → mô hình nhận diện tiếng Việt → câu tiếng Việt có thẻ → giải mã.** Mỗi họ dùng hai bộ trọng số riêng ở M2. Cùng là NLLB hoặc umT5 không có nghĩa hai bước dùng chung một bộ trọng số.

Ví dụ minh họa cấu trúc, không phải kết quả bổ sung ngoài các mẫu đã báo cáo:

```text
Đầu vào: Aspirin reduces pain.

M1:
Mô hình dịch kèm nhãn → <CHEMICAL>aspirin</CHEMICAL> giúp giảm đau.

M2:
Mô hình dịch          → Aspirin giúp giảm đau.
Mô hình nhận diện     → <CHEMICAL>Aspirin</CHEMICAL> giúp giảm đau.
```

Sau giải mã, đầu ra có câu tiếng Việt không chứa các cặp thẻ đã xử lý và danh sách thực thể như `text="Aspirin", label="T103"`, kèm vị trí trong **câu mô hình vừa sinh**.

Không đem vị trí đó so trực tiếp với vị trí ở bản dịch tham chiếu: hai bản dịch có thể khác độ dài và thứ tự từ. Bài toán này không dùng trực tiếp bộ ánh xạ từ câu phân đoạn sang câu gốc của sổ tay 02.

### 5.2. Chuẩn bị đầu vào và cấu hình cuối

- Giữ câu tiếng Anh gốc làm đầu vào cả bốn cấu hình; không đưa câu tiếng Việt tham chiếu vào mô hình. Không phân đoạn bằng VnCoreNLP như sổ tay 02; ở đây dùng trực tiếp bộ mã hóa riêng của từng trọng số sinh.
- M1 dùng tiền tố `translate English to Vietnamese with inline named entity tags: ` từ tài liệu mô hình. Bước dịch M2 không dùng tiền tố đó; bước nhận diện tiếng Việt dùng `recognize Vietnamese named entities: `.
- NLLB dùng mã ngôn ngữ tương ứng từng thành phần và buộc ngôn ngữ đích khi sinh. Mỗi trọng số sử dụng bộ mã hóa được công bố kèm nó.
- Đầu vào tối đa 256 đơn vị mã hóa; tắt cắt ngắn và kiểm tra độ dài. Không mẫu đầu vào nào vượt giới hạn trong các cấu hình đã chạy, kể cả bản dịch trung gian của M2.
- Cấu hình cuối: `max_new_tokens=512`, lô 8 câu, `do_sample=False`, `num_beams=1`, số thực 32 bit và chế độ suy luận. Sinh tham lam nghĩa là mỗi bước chọn đơn vị đầu ra có điểm cao nhất, không phải lấy mẫu nhiều bản dịch rồi chọn bản tốt nhất.
- Hàm chạy thành phần kiểm tra định danh trọng số, phiên bản, dấu nhận dạng đầu vào, giới hạn sinh và chính sách giải mã trước khi tái sử dụng kết quả trong phiên làm việc.

### 5.3. Bộ giải mã và các lần hoàn thiện

Đầu ra có thể thiếu thẻ, đóng thẻ sai hoặc lồng nhau. Câu kết thúc sinh bình thường vẫn có thể lỗi thẻ; tăng giới hạn sinh cũng không bảo đảm mọi cặp thẻ đều đúng.

Bộ giải mã cuối:

1. Nhận tên loại ngữ nghĩa và mã `Txxx`; bổ sung hai tên viết ngắn quan sát được: `BIOMEDICAL_DISCIPLINE` → T091, `PROFESSIONAL_GROUP` → T097.
2. Trích xuất cặp thẻ mở–đóng hoàn chỉnh; giữ thực thể ngoài cùng nếu lồng nhau.
3. Không tự bịa thẻ đóng hoặc thực thể còn thiếu để làm đầu ra trông hợp lệ.
4. Khi một phần câu lỗi, vẫn giữ thực thể hoàn chỉnh ở phần khác và ghi lỗi cấu trúc riêng.
5. Giữ lại đoạn thẻ dở dang không thể xử lý trong văn bản, thay vì đoán rồi xóa nội dung. Điều này cũng ảnh hưởng điểm chấm bản dịch.

Ví dụ:

```text
<CHEMICAL>aspirin</CHEMICAL> và <CHEMICAL>
```

Bộ ban đầu không lấy thực thể nào khi cả câu bị xem là lỗi. Bộ cuối giữ “aspirin”, nhãn T103, và vẫn ghi phần thẻ cuối bị thiếu. **Giữ lại được thực thể không có nghĩa thực thể đó chắc chắn đúng khi chấm với đáp án.**

| Giai đoạn NLLB-M1 | Giới hạn sinh | Số câu có thực thể | Số thực thể trích xuất | Số câu chạm giới hạn sinh |
|---|---:|---:|---:|---:|
| Bộ giải mã ban đầu | 256 | 384 | 1.692 | 38 |
| Tăng giới hạn, bổ sung tên nhãn và giữ thực thể ngoài cùng | 512 | 416 | 1.893 | 0 |
| Phục hồi cặp thẻ hoàn chỉnh trong câu lỗi | 512 | 441 | 2.125 | 0 |

Bước cuối xử lý lại văn bản đã sinh, không suy luận lại mô hình; phục hồi thực thể ở 25 câu trước đó không có thực thể qua bộ giải mã nghiêm ngặt. Số thực thể tăng **232**, nhưng nhóm chưa làm thí nghiệm đối chứng để tách mức tăng F1 do từng thay đổi. Giai đoạn giữa đồng thời đổi giới hạn sinh và một số quy tắc giải mã, nên không quy toàn bộ mức tăng cho riêng giới hạn 512.

### 5.4. Ba cách đánh giá và ví dụ

**BLEU (Điểm chất lượng bản dịch)** do SacreBLEU tính trên toàn bộ câu sinh so với bản dịch tham chiếu. Cấu hình: một tham chiếu, phân biệt hoa thường, bộ tách `13a`, làm trơn `exp`, phiên bản 2.6.0. Độ đo này phản ánh mức trùng khớp các chuỗi từ, không phải chứng nhận bản dịch chính xác về y khoa.

**Exact-text F1 (F1 khớp nguyên văn)** của nhóm ghép cặp `(văn bản thực thể, nhãn)` trong từng câu và giữ số lần xuất hiện. Không đổi hoa thường, chuẩn hóa văn bản hoặc so vị trí giữa hai bản dịch. Hai thực thể đáp án giống nhau nhưng chỉ dự đoán một lần thì chỉ được tính đúng một lần.

**Judge-F1 (F1 chấm ngữ nghĩa)** sử dụng kết quả trợ lý ChatGPT chấm ngoài sổ tay. Mỗi thực thể ghép tối đa một lần. Cặp chỉ đúng khi giữ đầy đủ ý nghĩa và đúng nhãn; sai nhãn vẫn tạo một FP và một FN. Thực thể thừa tạo FP, thực thể thiếu tạo FN. Gộp TP, FP, FN trên 450 câu rồi tính F1, không trung bình F1 từng câu.

Ví dụ: đáp án “bệnh tiểu đường” và dự đoán “đái tháo đường”, cùng nhãn, khác nguyên văn nhưng có thể được chấp nhận tương đương ngữ nghĩa trong ngữ cảnh. Ngược lại, dự đoán “ung thư” thay “ung thư phổi” mất thông tin quan trọng, không tự được tính đúng chỉ vì có phần từ trùng nhau.

Cả hai cách chấm thực thể dùng cùng tham chiếu đã chuẩn hóa còn **2.080 thực thể** mỗi cấu hình, từ 2.086 chú giải thô. Giữ đủ 450 câu, kể cả câu không trích xuất được thực thể. Đáp án chính là chú giải tiếng Việt cung cấp; câu tiếng Anh hỗ trợ ngữ cảnh, không tự thay đáp án khi bản dịch tham chiếu có vấn đề.

Có **1.800 đầu ra được chấm**, nhưng chỉ 450 câu nguồn độc lập do mỗi câu chạy qua bốn cấu hình. **339 đầu ra có ít nhất một trường hợp cần rà soát**: NLLB-M1 55, NLLB-M2 103, umT5-M1 82, umT5-M2 99. Chúng vẫn được tính điểm, không phải đã bị loại; số 339 không phải số lỗi chắc chắn.

### 5.5. Kết quả tổng hợp

Tất cả điểm dùng thang 0–100.

| Cấu hình | Điểm dịch | F1 khớp nguyên văn | Độ chính xác ngữ nghĩa | Độ bao phủ ngữ nghĩa | F1 chấm ngữ nghĩa |
|---|---:|---:|---:|---:|---:|
| NLLB-M1 | 49,4856 | 33,5315 | 48,7529 | 49,8077 | **49,2747** |
| NLLB-M2 | **52,1199** | 33,4045 | **51,6787** | 41,4423 | 45,9979 |
| umT5-M1 | 28,4946 | 14,3093 | 21,3716 | 28,3173 | 24,3590 |
| umT5-M2 | 33,0464 | 16,0375 | 36,5744 | 23,5096 | 28,6216 |

Số đếm ngữ nghĩa giúp giải thích sự thay đổi điểm:

| Cấu hình | Thực thể dự đoán | Đúng | Sai | Bỏ sót |
|---|---:|---:|---:|---:|
| NLLB-M1 | 2.125 | 1.036 | 1.089 | 1.044 |
| NLLB-M2 | 1.668 | 862 | 806 | 1.218 |
| umT5-M1 | 2.756 | 589 | 2.167 | 1.491 |
| umT5-M2 | 1.337 | 489 | 848 | 1.591 |

“Đúng” là đúng cả ý nghĩa và nhãn, không chỉ dịch đúng từ. “Sai” gồm thực thể thừa và những dự đoán không đạt yêu cầu đối sánh theo quy tắc chấm.

### 5.6. NLLB-M1 so với NLLB-M2

Khi chuyển từ M1 sang M2:

- Điểm dịch tăng **2,6343 điểm**.
- F1 khớp nguyên văn giảm nhẹ **0,1270 điểm**.
- F1 chấm ngữ nghĩa giảm **3,2768 điểm**.
- Số thực thể dự đoán giảm 457; số đúng giảm 174 và số bỏ sót tăng 174.
- Độ chính xác ngữ nghĩa tăng khoảng 2,93 điểm, nhưng độ bao phủ giảm khoảng 8,37 điểm.

M2 tạo bản dịch trùng khớp tham chiếu tốt hơn, nhưng bộ nhận diện phía sau tìm ít thực thể đúng hơn. Hệ thống thận trọng hơn: bớt dự đoán sai, đồng thời bỏ sót nhiều hơn. Mất độ bao phủ lớn hơn lợi ích về độ chính xác, nên F1 giảm.

**Dịch tốt hơn ở cấp toàn câu không bảo đảm nhận diện thực thể tốt hơn.** Bước nhận diện còn phải tìm đúng cụm, ranh giới và nhãn trên câu vừa dịch; lỗi có thể xuất hiện hoặc truyền qua bước thứ hai.

### 5.7. umT5-M1 so với umT5-M2

Khi chuyển từ M1 sang M2:

- Điểm dịch tăng **4,5518 điểm**.
- F1 khớp nguyên văn tăng **1,7282 điểm**.
- F1 chấm ngữ nghĩa tăng **4,2626 điểm**.
- Dự đoán sai giảm từ 2.167 xuống 848, tức giảm 1.319.
- Tuy vậy, thực thể đúng cũng giảm từ 589 xuống 489 và bỏ sót tăng từ 1.491 lên 1.591.

Mức tăng F1 của M2 chủ yếu đi cùng **giảm mạnh dự đoán sai**, không phải tìm nhiều đáp án hơn. Độ chính xác ngữ nghĩa tăng khoảng 15,20 điểm, còn độ bao phủ giảm khoảng 4,81 điểm. M1 dự đoán nhiều thực thể hơn số tham chiếu nhưng phần lớn không đạt cả ý nghĩa và nhãn; nhiều dự đoán hơn không đồng nghĩa tốt hơn.

### 5.8. NLLB so với umT5

NLLB cao hơn umT5 ở ba độ đo chính trong cùng thiết lập:

- M1: hơn khoảng **20,99 điểm dịch**, **19,22 điểm F1 khớp nguyên văn** và **24,92 điểm F1 chấm ngữ nghĩa**.
- M2: hơn khoảng **19,07 điểm dịch**, **17,37 điểm F1 khớp nguyên văn** và **17,38 điểm F1 chấm ngữ nghĩa**.

Bài báo chọn hai họ để đối chiếu mô hình chuyên dịch với mô hình đa ngôn ngữ tổng quát. Kết quả nhóm phù hợp nhận xét NLLB có lợi thế trong nhiệm vụ này. Tuy nhiên, không kết luận nguyên nhân duy nhất là mức độ chuyên dịch: chất lượng tinh chỉnh, khả năng giữ nhãn, lựa chọn từ, giới hạn sinh và giao thức chấm đều có thể góp phần.

umT5-M1 vẫn có **6/450** đầu ra chạm giới hạn sinh, không có dấu kết thúc; bước nhận diện umT5-M2 có **2/450**. Đầu ra có thể bị cắt, dẫn tới bỏ sót/thẻ lỗi. Nhóm giữ các mẫu đó trong đánh giá và chưa đo riêng ảnh hưởng của việc tăng giới hạn thêm nữa.

### 5.9. Đối chiếu Bảng 3 của bài báo

| Cấu hình | Điểm dịch bài báo | Điểm dịch nhóm | F1 nguyên văn bài báo | F1 nguyên văn nhóm | F1 ngữ nghĩa bài báo | F1 ngữ nghĩa nhóm |
|---|---:|---:|---:|---:|---:|---:|
| NLLB-M1 | 48,63 | 49,4856 | 15,77 | 33,5315 | 45,44 | 49,2747 |
| NLLB-M2 | 51,83 | 52,1199 | 13,64 | 33,4045 | 40,87 | 45,9979 |
| umT5-M1 | 29,85 | 28,4946 | 6,01 | 14,3093 | 26,88 | 24,3590 |
| umT5-M2 | 35,98 | 33,0464 | 5,17 | 16,0375 | 24,62 | 28,6216 |

**Xu hướng tái hiện được:** NLLB cao hơn umT5; M2 có điểm dịch cao hơn M1 ở cả hai họ; với NLLB, M1 có F1 ngữ nghĩa cao hơn M2 dù điểm dịch thấp hơn.

**Xu hướng khác bài báo:** bài báo ghi umT5-M1 có F1 ngữ nghĩa cao hơn M2, 26,88 so với 24,62. Nhóm nhận thứ tự ngược lại, 24,3590 so với 28,6216. Không nên nói nhóm tái hiện mọi xu hướng bài báo.

**Diễn giải chênh lệch:** điểm dịch NLLB chênh dưới một điểm, umT5 thấp hơn khoảng 1,36–2,93 điểm. F1 nguyên văn nhóm cao hơn nhiều nhưng cách triển khai đối sánh không giống nhau. F1 ngữ nghĩa cũng khác giám khảo và xử lý đầu ra lỗi. Không dùng số dương trong bảng chênh lệch để khẳng định đã cải thiện mô hình hoặc vượt bài báo trong cùng điều kiện.

Độ chính xác và độ bao phủ ngữ nghĩa của bài báo cũng được đối chiếu đủ trong [paper_comparison.csv](../results/cross_lingual_ner/paper_comparison.csv).

### 5.10. Thời gian và khả năng sử dụng

| Cấu hình | Số câu | Lô | Thời gian ghi nhận (giây) | Câu/giây |
|---|---:|---:|---:|---:|
| NLLB-M1 | 450 | 8 | 291,3908 | 1,5443 |
| NLLB-M2 | 450 | 8 | 338,9260 | 1,3277 |
| umT5-M1 | 450 | 8 | 418,3512 | 1,0757 |
| umT5-M2 | 450 | 8 | 417,7340 | 1,0772 |

NLLB-M2 gồm **85,7125 giây dịch + 253,2135 giây nhận diện**. umT5-M2 gồm **132,7039 + 285,0301 giây**. Trong lần chạy lưu lại, NLLB-M1 vừa có F1 ngữ nghĩa cao nhất vừa có tốc độ theo lô cao nhất trong bốn cấu hình. Hai cấu hình umT5 có thời gian gần tương đương; chênh lệch rất nhỏ không đủ kết luận M2 nhanh hơn M1 ổn định.

Thời gian sổ tay 03 gồm chuẩn bị lô, sinh và giải mã bên trong lượt chạy; không tính tải mô hình, mã hóa đầu vào trước lượt chạy và đánh giá. NLLB-M1 có thêm **0,0486 giây giải mã lại** bằng bộ cải tiến, lưu riêng và không cộng vào bảng; thời gian bảng vẫn thuộc lượt sinh với bộ giải mã trước đó.

Không so trực tiếp câu/giây ở đây với sổ tay 02 để kết luận mức chậm hơn công bằng giữa kiến trúc: nhiệm vụ, kích thước lô và phạm vi tính giờ khác nhau. Tốc độ theo lô cũng không thay thế độ trễ một câu trong ứng dụng.

## 6. Những điểm giống và khác bài báo

| Nội dung | Bài báo | Triển khai của nhóm và hệ quả |
|---|---|---|
| Huấn luyện | Tinh chỉnh nhiều mô hình trên dữ liệu huấn luyện | Dùng trọng số công bố; không tái hiện huấn luyện hoặc lựa chọn tham số |
| Phạm vi | Nhiều mô hình, ba hướng M1/M2/M3 và nhiều thiết lập khác | Hai mô hình tiếng Việt và bốn cấu hình Anh → Việt; không đại diện toàn bộ thí nghiệm bài báo |
| Chồng lấn khác nhãn | Phụ lục G loại câu xung đột; báo 128 trường hợp trên ba tập chính | Cùng nguyên tắc loại; nhóm ghi 60 câu ở riêng `test`; chưa xác nhận danh sách giữ lại giống hệt |
| Chấm tiếng Việt | `seqeval`, nhận diện mức thực thể | Nhóm giải mã từ mảnh đầu, phục hồi vị trí, chuyển sang BIO theo ký tự và chấm IOB2 nghiêm ngặt; chưa xác minh tương đương hoàn toàn với mã tác giả |
| Độ dài và cách sinh | Phụ lục E mô tả độ dài nguồn/đích 256 và giải mã tham lam | Đầu vào không quá 256, tối đa 512 đơn vị mới sinh, không lấy mẫu. Độ dài nguồn/đích khi huấn luyện và giới hạn đơn vị mới khi suy luận không phải cùng một tham số |
| Đầu ra sinh lỗi | Mục 4.3 mô tả tập dự đoán rỗng cho đầu ra không hợp lệ, vẫn tính đáp án bị bỏ sót | Giữ cặp thẻ hoàn chỉnh trong phần hợp lệ của câu lỗi; số thực thể được đem chấm có thể khác |
| F1 khớp nguyên văn xuyên ngôn ngữ | Chuyển thẻ nội tuyến sang BIO rồi chấm `seqeval` | Ghép nguyên văn và nhãn từng câu, giữ số lần xuất hiện. Đây là độ đo thay thế của nhóm, không phải bản sao đã xác minh của bộ chấm tác giả |
| F1 ngữ nghĩa | `gpt-5.4-mini`; kiểm tra đồng thuận với người trên 100 đầu ra, báo κ = 0,87 | Trợ lý ChatGPT chấm ngoài sổ tay; 339 đầu ra giữ cờ rà soát; không thực hiện cùng phép kiểm tra đồng thuận với chuyên gia |
| Dữ liệu thô | Bộ dữ liệu tác giả xây dựng và công bố | Không sửa trực tiếp; ghi ba bất thường và chuẩn hóa chú giải ở bước chấm |
| Phần cứng | Phụ lục E ghi hai NVIDIA L40 48GB cho huấn luyện | Suy luận Kaggle có hai Tesla T4; mã chạy trên `cuda:0`, không phân phối công việc lên cả hai GPU |

Ví dụ bản dịch tham chiếu ghi “người Ý”, mô hình sinh “người Italia”: có thể chấp nhận tương đương khi chấm ngữ nghĩa nhưng vẫn khác ở phép khớp nguyên văn. Nếu thẻ sai cấu trúc, hai bên còn có thể đưa vào chấm số thực thể khác nhau ngay từ đầu. **Thay đổi cách chấm và thay đổi chất lượng mô hình là hai việc cần phân biệt.**

Việc hoàn thiện bộ giải mã và giới hạn sinh có sử dụng đầu ra `mini-test` để phân tích lỗi. Đây là quá trình xây dựng, kiểm tra một triển khai thực nghiệm; không trình bày như đánh giá phương pháp mới trên tập kiểm thử hoàn toàn chưa từng quan sát.

### 6.1. Những gì có thể kết luận

- Nhóm đã chạy được trọng số công bố trên đúng loại nhiệm vụ, lưu dự đoán, tính điểm và đối chiếu bài báo.
- Phần nhận diện tiếng Việt đạt mức điểm gần công bố; bản nhỏ có đánh đổi tốc độ/chất lượng tốt trong lần chạy.
- Phần Anh → Việt ghi nhận lợi thế của NLLB, đồng thời cho thấy dịch tốt hơn không nhất thiết nhận diện thực thể tốt hơn.
- Bộ giải mã phục hồi giữ được nhiều thực thể để đánh giá hơn trong đầu ra lỗi; việc giữ được nhiều thực thể không tự chứng minh F1 tăng tương ứng.

### 6.2. Những gì chưa được chứng minh

- Chưa tái hiện huấn luyện, lựa chọn trọng số tốt nhất hoặc toàn bộ thiết lập của bài báo.
- Chưa xác nhận danh sách câu, căn chỉnh và bộ chấm hai bên tương đương hoàn toàn.
- Chưa tách riêng tác động từng thay đổi bằng thí nghiệm đối chứng; chưa kiểm định các chênh lệch nhỏ giữa mô hình.
- Chưa có kiểm tra độ tin cậy giám khảo bằng chuyên gia theo cùng thiết kế của bài báo. 339 cờ được giữ để minh bạch những trường hợp còn chưa chắc.
- Chưa đánh giá tính đúng đắn y khoa của ứng dụng hoặc khả năng dùng kết quả để đưa ra quyết định lâm sàng.

Những giới hạn này xác định phạm vi bằng chứng của đồ án, không phủ nhận phần triển khai đã hoàn thành. Cách phát biểu phù hợp là **tái hiện suy luận và đánh giá theo giao thức được mô tả rõ của nhóm**, thay vì khẳng định tái lập nguyên vẹn mọi kết quả hoặc vượt tác giả.

## 7. Cách chạy lại

### 7.1. Chuẩn bị môi trường và đầu vào

1. Tạo sổ tay Kaggle, bật kết nối Internet và chọn GPU Tesla T4. Mã dùng `cuda:0`; không coi hai GPU là một vùng nhớ chung.
2. Thêm khóa đọc Hugging Face vào mục bí mật với tên `HF_TOKEN`, cấp quyền cho sổ tay sử dụng. Không ghi giá trị khóa trực tiếp vào mã nguồn.
3. Gắn bộ dữ liệu dùng chung để tồn tại đường dẫn:

   ```text
   /kaggle/input/datasets/quocthai912/en-vimedner-dataset
   ```

   Thư mục phải có `train`, `dev`, `test`, `mini-test` và `dataset_metadata.json`. Khi dùng bản sao ở tài khoản khác, sửa `DATA_DIR` theo đường dẫn thực tế nhưng giữ đúng phiên bản dữ liệu.
4. Môi trường đã ghi nhận ở hai sổ tay mô hình: Python 3.13.16, PyTorch 2.11.0+cu130, GPU Tesla T4. Sổ tay 03 còn lưu Transformers 5.20.2, Hugging Face Hub 1.33.0, SacreBLEU 2.6.0, pandas 2.3.3, NumPy 2.1.3 và Matplotlib 3.10.0 trong tệp thông tin thực nghiệm. Sổ tay 02 cần Java cho VnCoreNLP; thư viện phân đoạn và chấm cần thiết được cài nếu chưa có.
5. Dùng phiên làm việc mới khi muốn suy luận lại từ đầu. Các biến nhớ tạm không tự được chuyển từ sổ tay này sang sổ tay khác hoặc tồn tại sau khi phiên kết thúc.

### 7.2. Cố định đúng phiên bản

Sổ tay 01 tra phiên bản hiện tại của nguồn ở bước khảo sát. Sổ tay 02–03 cũng tra phiên bản trọng số rồi truyền phiên bản đó khi nạp trong cùng lần chạy. Cách này ghi được phiên bản đã dùng nhưng **không tự bảo đảm lần chạy ở thời điểm khác vẫn lấy cùng phiên bản**.

Để lặp lại đúng lần thực nghiệm báo cáo:

- Gán phiên bản dữ liệu là `b5201d36bed87b246d2be8f87be4fe6bc1e097da` trước bước tải/đóng gói sổ tay 01.
- Lấy phiên bản trọng số trong `experiment_metadata.json` đã xuất; thay cách lấy phiên bản mới nhất ở ô cấu hình bằng các giá trị đó. Dùng nhất quán cho cấu hình, bộ mã hóa và trọng số.
- Với sổ tay 02, bản base đã dùng `87d254a6bfd1bdce654c5a21844b30592b35bcdb`; bản xsmall dùng `80ad688e95f04575d5e96e25201d323c7035496a`.
- Sáu phiên bản trọng số sinh của sổ tay 03 nằm trong tệp thông tin thực nghiệm. Cần chọn đúng ba thành phần mỗi họ, không thay trọng số M1 bằng trọng số dịch M2 hoặc ngược lại.
- Đối chiếu thư viện, quy tắc giải mã và cấu hình sinh trước khi so điểm. Hạt giống 42 được ghi nhận, nhưng giữ cùng hạt giống không thay thế giữ cùng dữ liệu, trọng số và bộ chấm.

### 7.3. Sổ tay 01: Chuẩn bị một lần, dùng chung nhiều lần

1. Khảo sát nguồn, tải đúng phiên bản và chạy đến bước tạo `En-ViMedNER.zip`.
2. Tải tệp nén, tạo bộ dữ liệu Kaggle từ nó, rồi gắn lại vào sổ tay. Đây là bước đưa dữ liệu từ vùng làm việc tạm `/kaggle/working` sang đầu vào dùng chung `/kaggle/input`.
3. Chạy tiếp phần khảo sát, kiểm tra toàn vẹn, đối chiếu mẫu lỗi, thống kê và xuất kết quả.
4. Nếu đã có bộ dữ liệu đúng phiên bản trên Kaggle thì sử dụng lại; không cần tạo bản sao mới cho mỗi sổ tay mô hình. Có thể đọc lại năm tệp kết quả kiểm tra mà không tải lại cả bộ ngữ liệu.

### 7.4. Sổ tay 02: Nhận diện tiếng Việt

1. Gắn bộ dữ liệu, cấu hình khóa đọc, nạp cấu hình và trọng số đúng phiên bản.
2. Chạy phân đoạn từ và ánh xạ vị trí; yêu cầu không còn lỗi ánh xạ trước khi suy luận.
3. Chạy tuần tự quy trình mẫu, thực nghiệm hai mô hình và hai tập dữ liệu. Dự đoán 450 câu của xsmall đã có ở phần chạy thử được tái sử dụng trong cùng phiên; tập chưa có dự đoán được chạy đầy đủ.
4. Kiểm tra bảng có bốn dòng, `mini-test` chấm 450 câu và `test` chấm 8.887 câu theo chính sách hiện tại. Số câu suy luận của `test` vẫn phải là 8.947.
5. Chạy phần biểu đồ và xuất `vietnamese_ner_results.zip`.

Không sửa dữ liệu gốc để làm mất dấu các mẫu lỗi. Danh sách câu bị loại và chú giải có vị trí rỗng đã có trong kết quả chi tiết để giải thích khi đối chiếu.

### 7.5. Sổ tay 03: Nhận diện Anh → Việt và chấm ngữ nghĩa

1. Chạy tuần tự từ cấu hình đến hoàn thiện giải mã, đánh giá tự động và bốn cấu hình thực nghiệm. Khi chạy nguyên bản sổ tay từ đầu, các bước giải mã ban đầu, chẩn đoán và hoàn thiện vẫn diễn ra trước khi tạo kết quả cuối.
2. Xuất `judge_inputs.json` có 1.800 bản ghi rồi chấm ngữ nghĩa ngoài sổ tay theo quy tắc mục 5.4. Sổ tay không tự gọi một dịch vụ giám khảo để hoàn thành bước này.
3. Với dự đoán cũ đã được chấm, gắn bộ kết quả vào:

   ```text
   /kaggle/input/datasets/quocthai912/judge-f1-score
   ```

   Ô nạp cần `judge_results.json`; có thể sửa đường dẫn nếu dùng bản sao khác.
4. Chỉ tái sử dụng điểm chấm khi câu, thực thể và nhãn hiện tại vẫn tương ứng đầu ra đã chấm. Nếu suy luận lại làm thay đổi đầu ra, phải chấm lại phần thay đổi, không gắn điểm cũ cho dự đoán mới.
5. Nạp, kiểm tra kết quả chấm; tổng hợp bốn cấu hình; đối chiếu Bảng 3; lập bảng thời gian và vẽ ba hình.
6. Chạy phần xuất `cross_lingual_ner_results.zip`. Ô xuất kiểm tra dự đoán và thực thể tham chiếu còn khớp 1.800 bản ghi đã chấm trước khi đóng gói.

Có thể **đọc và phân tích lại tệp kết quả đã xuất mà không chạy mô hình**. Ngược lại, mở một sổ tay mới rồi chạy thẳng các ô cuối sẽ thiếu các biến tạo ở phần trước; tệp trên đĩa không tự trở thành biến nhớ tạm.

### 7.6. Khi nào có thể dùng lại kết quả?

- Để làm báo cáo hoặc dựng biểu đồ từ cùng lần chạy: sử dụng các bảng và dự đoán đã xuất.
- Để giải mã lại cùng chuỗi sinh: có thể dùng văn bản đã lưu, không nhất thiết sinh lại bằng mô hình. Nếu thực thể trích xuất thay đổi, cần đánh giá lại tương ứng.
- Để thay trọng số, tiền tố, giới hạn sinh hoặc dữ liệu: coi là một cấu hình khác và chạy lại các phần bị ảnh hưởng.
- Để đo thời gian một quy trình mới: không lấy thời gian quy trình cũ làm thời gian mới chỉ vì nội dung dự đoán giống nhau. Thời gian giải mã lại NLLB-M1 đã được tách riêng chính vì lý do này.

## 8. Sản phẩm, vị trí lưu và cách đối chiếu

| Vị trí trong kho mã nguồn | Nội dung |
|---|---|
| `notebooks/01-data-preparation.ipynb` | Nguồn dữ liệu, kiểm tra kỹ thuật và thống kê |
| `notebooks/02-vietnamese-ner.ipynb` | Quy trình nhận diện tiếng Việt |
| `notebooks/03-cross-lingual-ner.ipynb` | Quy trình nhận diện Anh → Việt |
| `results/data_preparation/` | Năm tệp kiểm tra, bất thường, thống kê và hình phân bố nhãn |
| `results/vietnamese_ner/` | 14 tệp: ba bảng, bốn tệp `.json`, bốn tệp dự đoán theo dòng và ba hình |
| `results/cross_lingual_ner/` | 17 tệp: bốn bảng, sáu tệp `.json`, bốn tệp dự đoán theo dòng và ba hình |
| `docs/experiments.md` | Tài liệu này |

### 8.1. Các tệp kết quả chính

Trong hai thư mục thực nghiệm mô hình:

- `evaluation_summary.csv`: bảng kết quả chính, phục vụ so sánh giữa mô hình/cấu hình.
- `paper_comparison.csv`: số bài báo, số nhóm và chênh lệch; lưu cả ghi chú giao thức ở phần xuyên ngôn ngữ.
- `inference_performance.csv`: thời gian, số câu và tốc độ lần chạy; cần đọc kèm phạm vi tính giờ.
- `evaluation_results.json`: số đếm và giao thức đánh giá tự động. Ở sổ tay 03, chấm ngữ nghĩa được lưu riêng, nên phần tự động không phải toàn bộ kết quả giám khảo.
- `inference_stats.json`: thống kê suy luận; M2 có cả thống kê từng thành phần.
- `experiment_metadata.json`: dữ liệu, trọng số, phiên bản, môi trường và thiết lập cần đối chiếu khi chạy lại.
- `predictions/`: dự đoán chi tiết; mỗi bản ghi M2 của sổ tay 03 còn giữ bản dịch trung gian.
- `figures/`: biểu đồ đã xuất để đọc hoặc đưa vào bài trình bày.

Sổ tay 03 bổ sung `judge_inputs.json`, `judge_results.json`, `judge_summary.csv`. Chúng cho phép kiểm tra 1.800 bản ghi, ghép một–một, số đúng/sai/bỏ sót và 339 cờ rà soát. Mã băm đầu vào chấm và kết quả chấm được lưu để nhận diện đúng phiên bản tệp.

### 8.2. Cách giải thích một con số trong báo cáo

Ví dụ muốn giải thích F1 ngữ nghĩa NLLB-M1 = 49,2747:

1. Xem dòng NLLB-M1 trong bảng tổng hợp để biết tập dữ liệu và độ đo.
2. Xem bảng chấm: 1.036 đúng, 1.089 sai, 1.044 bỏ sót.
3. Kiểm tra công thức `200 × 1036 / (2 × 1036 + 1089 + 1044)` cho cùng điểm trên thang 0–100.
4. Mở bản ghi chi tiết nếu cần xem cặp thực thể được ghép hoặc lý do đánh dấu chưa chắc chắn.
5. Khi đối chiếu 45,44 của bài báo, nhắc rõ giám khảo và xử lý đầu ra lỗi khác nhau, thay vì kết luận mô hình đã tốt hơn 3,8347 điểm trong cùng điều kiện.

Các tệp `.zip` phục vụ tải và lưu bản đóng gói. Trong kho mã nguồn, lưu thư mục kết quả đã giải nén để mở trực tiếp bảng, hình và dự đoán. Sổ tay `.ipynb` tải và lưu riêng.

## 9. Kết luận và hướng sử dụng kết quả

### 9.1. Những gì nhóm đã hoàn thành

- Chuẩn bị và kiểm tra kỹ thuật toàn bộ bản dữ liệu sử dụng; ghi nhận ba bất thường và chênh lệch một cặp thực thể ở `mini-test`, không sửa trực tiếp dữ liệu gốc.
- Hiện thực hóa quy trình nhận diện tiếng Việt, xử lý phân đoạn và ánh xạ vị trí, chạy hai mô hình trên hai tập, lưu cả danh sách trường hợp bị loại khỏi chấm.
- Hoàn thành bốn cấu hình Anh → Việt, phục hồi cặp thẻ hợp lệ trong đầu ra lỗi và đánh giá đủ 450 câu mỗi cấu hình.
- Tổ chức chấm ngữ nghĩa ngoài sổ tay, kiểm tra và tổng hợp 1.800 đầu ra; giữ lại dấu hiệu chưa chắc chắn thay vì coi mọi quyết định chấm là đã được chuyên gia xác nhận.
- Xuất dự đoán, số đếm, bảng so sánh, thông tin tái lập và biểu đồ cho cả hai bài toán.

### 9.2. Những kết quả nên dùng để chọn hướng ứng dụng

- **Nhận diện tiếng Việt:** ưu tiên thử ViPubMedDeBERTa-xsmall vì nhanh hơn rõ rệt và gần điểm bản base trên phần kiểm thử được chấm. Giữ base làm lựa chọn đối chiếu khi cần so mức chính xác.
- **Dịch kèm nhận diện:** ưu tiên thử NLLB-M1 vì có F1 ngữ nghĩa cao nhất và tốc độ theo lô cao nhất trong bốn cấu hình đã chạy.
- **Minh họa quy trình hai bước:** NLLB-M2 phù hợp để hiển thị riêng bản dịch và kết quả nhận diện, đồng thời giải thích vì sao điểm dịch cao chưa bảo đảm F1 nhận diện cao.

Đây là lựa chọn dựa trên bằng chứng của lần thực nghiệm, chưa phải kết quả đo độ trễ hoặc kiểm thử một ứng dụng triển khai thực tế.

### 9.3. Phạm vi phát biểu cuối cùng

Nhóm đã tái hiện được suy luận bằng trọng số công bố và xây dựng một quy trình đánh giá có số liệu, tệp dự đoán và cấu hình để đối chiếu. Kết quả tiếng Việt gần mức công bố; kết quả xuyên ngôn ngữ tái hiện một số xu hướng và khác một số xu hướng, với những khác biệt cách chấm đã giải thích.

Không tuyên bố mô hình mới, huấn luyện lại, đánh bại tác giả hoặc tái lập chính xác mọi điểm số. Không lấy F1 của bài toán tiếng Việt so trực tiếp với F1 ngữ nghĩa của bài toán Anh → Việt để xếp hạng chung: đầu vào, nhiệm vụ và cách chấm khác nhau.

Ba sổ tay cung cấp nền tảng suy luận và số liệu. Ứng dụng minh họa hoàn chỉnh là bước triển khai tiếp theo, chưa phải sản phẩm đã hoàn thành trong phạm vi tài liệu này.

## 10. Nguồn đối chiếu

- Ba sổ tay bản cuối được liên kết tại mục 1. Mã nguồn và đầu ra lưu trong sổ tay là căn cứ cho những gì nhóm đã chạy.
- Bài báo En-ViMedNER: [bản trên arXiv](https://arxiv.org/abs/2608.29890). Bảng 1 và 8 cho dữ liệu; Bảng 2 và 10 cho nhận diện tiếng Việt; Bảng 3 cho nhận diện xuyên ngôn ngữ; Mục 4.3 cho đánh giá; Phụ lục E, G, H cho thiết lập, xung đột chú giải và hậu xử lý.
- [Bộ dữ liệu công bố ở phiên bản đã dùng](https://huggingface.co/datasets/nhuvo/En-ViMedNER/tree/b5201d36bed87b246d2be8f87be4fe6bc1e097da), cùng định danh trọng số và phiên bản ghi trong các tệp thông tin thực nghiệm.
