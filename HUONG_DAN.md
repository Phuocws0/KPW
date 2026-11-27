# Hướng dẫn chạy bài ABSA

Bài làm dùng TF-IDF kết hợp Logistic Regression và PhoBERT để dự đoán 21 nhãn cho đánh giá khách sạn tiếng Việt. Chỉ số so sánh chính là ABSA-F1 của 14 nhãn khen/chê.

## 1. Chuẩn bị

Các file cần dùng:

- `submission.ipynb`: notebook chạy các bước của bài làm.
- `absa_pipeline.py`, `absa_advanced.py`: xử lý dữ liệu, huấn luyện và dự đoán.
- `requirements-colab.txt`: thư viện cần cài thêm trên Colab.
- `Data_ABSA_forStudent/Data/`: dữ liệu và mã chấm của giảng viên.

## 2. Chạy trên Colab

1. Mở notebook trong VS Code, chọn kernel Colab GPU T4.
2. Upload hai file `.py` và `requirements-colab.txt` vào `/content` bằng **Upload to Colab**.
3. Chạy mục 1–2 để cài thư viện và kiểm tra GPU.
4. Nhấn **Ctrl+Shift+P**, chọn **Colab: Mount Google Drive to Server...**, chạy cell được thêm vào rồi hoàn tất kết nối Drive.
5. Upload thư mục dữ liệu lên cùng server Colab. Chỉ dùng Colab cho dữ liệu bài tập khi đã được giảng viên cho phép.
6. Chạy từ mục 3 trở đi. Code tự tìm thư mục chứa `train.csv` và `score_absa.py`.

Kết quả mặc định lưu tại `MyDrive/KPW_ABSA/run_cv_002`. Trong `ENABLED`, chọn cấu hình cần chạy; mặc định là `base256_pyvi`.

## 3. Huấn luyện và đánh giá

Dữ liệu có nhãn được chia thành 80% dev và 20% holdout với seed 42. Baseline và PhoBERT dùng cùng cách chia.

PhoBERT chạy 3 fold trên dev. Dự đoán ngoài fold (OOF) được dùng để chọn ngưỡng cho từng nhãn khen/chê. Holdout dùng để so sánh ngưỡng cố định 0.5, ngưỡng đã chọn và các mô hình kết hợp. Mô hình có ABSA-F1 holdout cao nhất được giữ làm mốc cho các lần chạy tiếp theo. Điểm này là điểm chọn mô hình, không thay cho kết quả trên tập kiểm tra riêng.

Mặc định mỗi fold chạy 4 epoch, batch 4, tích lũy 4 bước và FP16. Nếu bật early stopping, 15% phần train của mỗi fold được giữ lại để theo dõi; không dùng OOF hoặc holdout để chọn checkpoint.

Các cấu hình có sẵn:

| Cấu hình | Model | Số token | Tách từ |
| --- | --- | --- | --- |
| `base256_pyvi` | PhoBERT-base | 256 | PyVi |
| `base128_pyvi` | PhoBERT-base | 128 | PyVi |
| `base256_vncore` | PhoBERT-base | 256 | VnCoreNLP |
| `v2_256_pyvi` | PhoBERT-base-v2 | 256 | PyVi |

Mỗi cấu hình chạy 3 mô hình. VnCoreNLP cần Java và bước tải model ở mục 4. Muốn kết hợp các cấu hình đã chạy, điền tên vào `BLEND_SOURCES` ở mục 8.

Khi đổi cấu hình đã chạy, dùng tên mới. Nếu code hoặc môi trường khác với thông tin
đã lưu trong OUT, mục 5 tự chọn thư mục riêng có mã cấu hình ở cuối tên và in đường
dẫn đang dùng. Chạy lại cùng cấu hình sẽ dùng lại thư mục đó.

## 4. Tiếp tục khi Colab ngắt

Kết nối lại GPU, mount Drive, upload lại các file cần thiết rồi chạy notebook với cùng OUT và cấu hình. Fold đã hoàn tất được dùng lại; fold đang dở tiếp tục từ checkpoint gần nhất. Checkpoint lưu sau mỗi epoch.

Nếu hết VRAM, giảm batch xuống 2, tăng tích lũy lên 8, giảm batch đánh giá xuống 4 và dùng OUT mới.

Nếu vừa upload bản code mới, cell huấn luyện sẽ tự nạp lại module. Với lỗi `warmup_ratio` của bản trước, code đã chuyển sang `warmup_steps`. Khóa mã nguồn của lần chạy chưa tạo checkpoint được cập nhật kèm bản sao lưu; lần chạy đã huấn luyện vẫn cần OUT mới.

## 5. So sánh và cải thiện mô hình

Mục 9 tổng hợp điểm của các cấu hình trên cùng holdout. Mục 10 cho phép chọn mô hình cần phân tích, mặc định là PhoBERT, và hiển thị F1 từng nhãn cùng đường dẫn file lỗi.

Mục 11 kiểm tra ngưỡng, tỷ lệ dự đoán dương và xác suất trung bình ở mẫu dương/âm. Dùng kết quả này để xác định mô hình đang bỏ sót nhãn, dự đoán quá nhiều hay chưa phân biệt được các lớp.

Giữ cùng split, seed và chỉ đổi một yếu tố mỗi lần để so sánh tác động. Khi thay số epoch hoặc learning rate, dùng tên cấu hình mới. Các lựa chọn tiếp theo gồm bộ tách từ, độ dài đầu vào và model pretrained.

## 6. Lưu các lần chạy

Model, tokenizer, xác suất OOF/holdout, ngưỡng, báo cáo và log được lưu trong OUT. Giữ các file này để so sánh và tiếp tục phân tích mà không cần huấn luyện lại.

Notebook hiện chỉ xử lý phần phát triển mô hình; chưa có bước dự đoán test, tạo CSV nộp hoặc đóng gói bài. Lưu notebook bằng Ctrl+S để giữ output. Các file nộp đã tạo trước đây được giữ nguyên trên Drive.

Thời gian train, suy luận, VRAM và thông tin môi trường được lưu cùng kết quả. Nếu huấn luyện qua nhiều phiên, cộng thời gian từ log các phiên để báo cáo đầy đủ.

## 7. Bản PhoBERT theo từng khía cạnh

Mở `submission_phobert_pair.ipynb`. Chạy mục 1–6 để nạp dữ liệu và baseline, rồi mục 7.1 để chuẩn bị VnCoreNLP và cấu hình mới. Mã trong `absa_pair.py` đã được nhúng vào cell 7.1, cell sẽ ghi file này trên Colab khi chạy.

Mục 7.2 kiểm tra bản review và bản review–khía cạnh trên cùng 128 review của dev, mỗi bản 300 bước cập nhật. F1 tại đây đo trên chính dữ liệu đã học. Xem kết quả này trước khi chạy mục 7.3 để train 3 fold. Mục 9 so sánh điểm holdout với các mô hình trước.

Mặc định chạy `pair_base256_vncore`, 4 epoch, 256 token, batch 4 và tích lũy 4 bước. Có sẵn `pair_v2_256_vncore` và `pair_base256_vncore_weighted` để bật từng bản trong `PAIR_ENABLED`. Bản weighted tăng trọng số dương từ thống kê phần train của từng fold. Mỗi review tạo 7 đầu vào nên số bước train tăng so với bản dự đoán 21 nhãn trong một lượt.

Kết quả lưu trong `OUT/<tên cấu hình>`. Khi đổi thiết lập đã chạy, dùng tên cấu hình mới. Notebook này có cell huấn luyện để chạy thủ công trên Colab.
