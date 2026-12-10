# Unified4BranchFakeNewsNet

Hệ thống phát hiện tin giả đa phương thức hợp nhất 4 nhánh chuyên gia (**Content-Based**, **Multimodal**, **Evidence-Based RAG**, **Propagation-Based**) huấn luyện trên 8 bộ dữ liệu quốc tế và tiếng Việt (~846,800 mẫu).

* **Kaggle Notebook gốc:** [FakeNewsDetection-4Branch-8Datasets](https://www.kaggle.com/code/vnhtlun/fakenewsdetection-4branch-8datasets/)
* **GitHub Repository:** [Unified4BranchFakeNewsNet](https://github.com/vonhatluan/Unified4BranchFakeNewsNet)

---

## Kiến trúc 4 Chuyên gia Hợp nhất

1. **Nhánh 1 — Content-Based (`ContentExpertXLMR`):**
   * Backbone: `FacebookAI/xlm-roberta-base` (đóng băng embeddings và 8 lớp đầu).
   * Trích xuất biểu diễn `[CLS]` và mean-pooling ngữ nghĩa đa ngôn ngữ (Anh + Việt).
2. **Nhánh 2 — Multimodal (`MultimodalExpertCLIP`):**
   * Backbone: `openai/clip-vit-base-patch32` (fine-tune 2 lớp encoder cuối) kết hợp mạng đối chiếu chéo **CMCN** (`[e_txt, e_img, |e_txt - e_img|, e_txt * e_img]`).
3. **Nhánh 3 — Evidence-Based RAG (`EvidenceRAGExpertDeBERTa`):**
   * Backbone: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` đánh giá NLI 3 chiều (*Entailment / Neutral / Contradiction*) giữa tuyên bố và bằng chứng.
   * Khi chạy Web Demo (`app.py`), hỗ trợ tự động tìm kiếm bằng chứng thời gian thực qua DuckDuckGo (`ddgs`).
4. **Nhánh 4 — Propagation-Based (`PropagationExpertBiGAT`):**
   * Hai luồng **Graph Attention** hai chiều (`NativeGATConv` Top-Down & Bottom-Up) + skip connection từ node gốc (UPFD-style fusion).
5. **Modality-Masked Attention Gate & Multi-Task Loss:**
   * Tự động che (`mask = 0` → `-1e4`) các nhánh thiếu dữ liệu đầu vào (ví dụ bài viết không có ảnh hoặc chưa có bình luận) và kết hợp hàm mất mát tổng hợp `L_main + 0.35 * L_aux`.

---

## 8 Bộ dữ liệu sử dụng (846,800 mẫu)

| Nhánh | Bộ dữ liệu | Phạm vi | Số mẫu gốc | Nguồn Kaggle |
| :--- | :--- | :--- | :---: | :--- |
| 1. Content-Based | **WELFake** | Quốc tế (EN) | 72,123 | `nitaisatapathy/welfake-dataset` |
| 1. Content-Based | **ReINTEL** | Việt Nam (VI) | 7,660 | `vnhtlun/reintel` |
| 2. Multimodal | **Fakeddit** | Reddit (EN) | 644,576 | `ahmed8585/fakeddit-datasets-new` |
| 2. Multimodal | **MediaEval2025** | Sự kiện/Video | 339 | `vkhoai/mediaeval2025` |
| 3. Evidence RAG | **X-Fact** | Đa ngôn ngữ | 105,014 | `iakhtar0/x-fact-dataset-preprocessed` |
| 3. Evidence RAG | **ViFactCheck** | Báo chí Việt Nam | 4,885 | `quangjames/vifactcheck` |
| 4. Propagation | **UPFD** | Đồ thị X/Twitter | 5,778 | `abdullaalljaberispan/upfd-data` |
| 4. Propagation | **PHEME** | Cây hội thoại tin đồn | 6,425 | `manuelcecerepalazzo/pheme-dataset` |

---

## Kết quả Đánh giá (Test Set — 8,000 mẫu)

Bảng kết quả chi tiết trích từ [`evaluation_results/test_metrics_by_dataset.csv`](evaluation_results/test_metrics_by_dataset.csv):

| Bộ dữ liệu | Số mẫu Test | Accuracy (%) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `1_Content_WELFake` | 646 | 98.14 | 0.9814 | 0.9996 |
| `3_Multimodal_Fakeddit` | 6,208 | 87.77 | 0.8724 | 0.9498 |
| `4_Multimodal_MediaEval2025` | 2 | 100.00 | 1.0000 | — |
| `5_RAG_XFact` | 986 | 75.86 | 0.7394 | 0.8267 |
| `6_RAG_ViFactCheck_VN` | 42 | 76.19 | 0.7529 | 0.8346 |
| `7_Graph_UPFD` | 52 | 76.92 | 0.7562 | 0.8471 |
| `8_Graph_PHEME` | 64 | 71.88 | 0.7000 | 0.8167 |

![Evaluation Dashboard](evaluation_results/evaluation_dashboard_4charts.png)

![Attention Weights Waveform](evaluation_results/attention_weights_waveform.png)

---

## Cấu trúc Thư mục

```text
Unified4BranchFakeNewsNet/
├── Unified4BranchFakeNewsNet.ipynb   # Notebook đầy đủ chạy trên Kaggle
├── kernel-metadata.json              # Metadata & danh sách dataset nguồn trên Kaggle
├── app.py                            # Ứng dụng Web Gradio kiểm chứng 4 tiêu chí + Live RAG
├── requirements.txt                  # Thư viện Python cần thiết
├── src/
│   ├── __init__.py
│   ├── config.py                     # Quản lý đường dẫn (Kaggle / Local) & tên model
│   ├── models.py                     # Kiến trúc 4 nhánh + NativeGATConv + Attention Gate
│   ├── dataset.py                    # Unified8DatasetLoader & UnifiedCollator
│   ├── preprocess.py                 # Chuẩn hóa 8 bộ dữ liệu & chia phân tầng 70/10/20
│   ├── train.py                      # Huấn luyện với WeightedRandomSampler & AMP
│   └── evaluate.py                   # Đánh giá Test Set & sinh biểu đồ / CSV
├── evaluation_results/               # Kết quả đánh giá & biểu đồ trực quan từ Kaggle v8
│   ├── test_metrics_by_dataset.csv
│   ├── evaluation_dashboard_4charts.png
│   └── attention_weights_waveform.png
└── hf_configs/                       # Cấu hình & tokenizer đã cache (CLIP, mDeBERTa, XLM-R)
```

---

## Cài đặt & Tải Trọng số từ Kaggle

> **Lưu ý về tệp dung lượng lớn:** Trọng số đã huấn luyện `checkpoints/best_unified_4expert.pt` (~2.41 GB) và các tệp dữ liệu đã tiền xử lý `processed_data/*.jsonl` (~745 MB) vượt giới hạn tệp của GitHub nên được lưu tại **Kaggle Kernel Version 8**.

### 1. Cài đặt môi trường
```bash
git clone https://github.com/vonhatluan/Unified4BranchFakeNewsNet.git
cd Unified4BranchFakeNewsNet
pip install -r requirements.txt
```

### 2. Tải trọng số & dữ liệu đã tiền xử lý từ Kaggle (tùy chọn)
Cài Kaggle CLI (`pip install kaggle`) và đặt `kaggle.json`, sau đó tải đầu ra từ phiên bản 8 của kernel:
```bash
kaggle kernels output vnhtlun/fakenewsdetection-4branch-8datasets/8 -p ./kaggle_outputs --file-pattern "^(checkpoints|processed_data)/"
```
Di chuyển `checkpoints/best_unified_4expert.pt` vào thư mục `./checkpoints/` (và nếu cần huấn luyện/đánh giá lại, di chuyển `processed_data/*.jsonl` vào `./processed_data/`).

---

## Hướng dẫn Chạy

### Chạy Web Demo Gradio (Kiểm chứng 4 tiêu chí)
```bash
python app.py --ckpt checkpoints/best_unified_4expert.pt
```

### Tiền xử lý, Huấn luyện & Đánh giá bằng CLI
```bash
# 1. Chuẩn hóa 8 bộ dữ liệu và chia 70/10/20
python -m src.preprocess --input-dir /path/to/datasets --out-dir processed_data

# 2. Huấn luyện mô hình
python -m src.train --data-dir processed_data --ckpt-dir checkpoints

# 3. Đánh giá trên tập Test
python -m src.evaluate --data-dir processed_data --ckpt-dir checkpoints --eval-dir evaluation_results
```
