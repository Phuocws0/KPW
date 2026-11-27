# KPW · ABSA đánh giá khách sạn

Các notebook PhoBERT và ViT5 dự đoán 21 nhãn từ review tiếng Việt. ABSA-F1 được tính trên 14 nhãn khen và chê.

- [Hướng dẫn chạy](HUONG_DAN.md) và [thư viện](requirements-colab.txt).
- Các notebook `submission_*.ipynb` lưu từng cấu hình. Các thư mục `ket_qua_*` chứa báo cáo tổng hợp.
- Train và chấm bằng dữ liệu do giảng viên cung cấp trên máy hoặc môi trường giảng viên đã chấp thuận. Đặt dữ liệu và mã chấm trong `Data_ABSA_forStudent/Data/`, và nếu cần, đặt Data500 đã có ở `du_lieu_bo_sung_v2/data500_clean_v2.csv`.

Các notebook trong repo được xuất lại với output trống. Khi tái lập bản có bản vá train, cần file local `.local/train_patches.json` cạnh mã nguồn. Các ghi chú phân tích theo từng review cũng được đọc từ file local.

## Checkpoint đã train

[Tải trọng số trong GitHub Releases](https://github.com/Phuocws0/KPW/releases/tag/checkpoints-v1), rồi đặt từng file vào thư mục tokenizer tương ứng với tên `model.safetensors`.

| File tải | Thư mục đích |
| --- | --- |
| `phobert-base-v2-clean-v2.safetensors` | `ket_qua_evidence_data500_clean_v2_v1/ket_qua_evidence_data500_clean_v2_v1/pair_phobert_v2_rdrop_evidence_data500_clean_v2_v1/fold_0/model/` |
| `phobert-base-v2-focus-fold1.safetensors` | `ket_qua_phobert_base_v2_focus_fold1_v1/fold_1/model/` |
| `phobert-large-data500-fold1.safetensors` | `ket_qua_phobert_large_data500_fold1_v1/fold_1/model/` |
| `vit5-large-evidence-fold1.safetensors` | `ket_qua_vit5_large_evidence_fold1_v1/model/` |

Khi chạy checkpoint ViT5 Large, dùng `transformers==4.57.6` như notebook của lượt train. Tokenizer của checkpoint này đã được kiểm tra với phiên bản đó.

Trọng số và tokenizer gốc là [PhoBERT Base v2](https://huggingface.co/vinai/phobert-base-v2), [PhoBERT Large](https://huggingface.co/vinai/phobert-large) của VinAI và [ViT5 Large](https://huggingface.co/VietAI/vit5-large) của VietAI. Giấy phép bên thứ ba nằm trong `licenses/`.
