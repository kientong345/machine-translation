# Hệ Dịch Máy Anh–Việt (Seq2Seq, Attention & Transformer)

Xây dựng hệ thống dịch máy Anh–Việt quy mô nhỏ trên bộ dữ liệu **IWSLT'15 English–Vietnamese** nhằm chứng minh bằng số liệu thực nghiệm:
1. **Vai trò của Attention** (Luong/Bahdanau) so với mô hình cơ sở Seq2Seq LSTM không Attention.
2. **Ảnh hưởng của chiến lược giải mã**: Greedy Search vs Beam Search ($k = 1, 3, 5, 10$), có và không có Length Normalization ($\alpha = 0.6$).
3. **Nút thắt cổ chai (Information Bottleneck)** của Seq2Seq khi câu nguồn dài dần, cùng trực quan hóa ma trận Attention và mở rộng đối chiếu với **Transformer**.

---

## Cấu trúc thư mục

```text
machine-translation/
├── app.py                     # Giao diện demo Gradio (chọn model, Greedy/Beam, heatmap)
├── config.yaml                # Cấu hình dữ liệu, mô hình, huấn luyện và giải mã
├── requirements.txt           # Danh sách thư viện Python
├── data/                      # Tokenizer SentencePiece (spm_en.model, spm_vi.model)
├── outputs/                   # Checkpoint (.pt), biểu đồ đánh giá & ma trận Attention
└── src/
    ├── data.py                # Tải IWSLT'15, huấn luyện BPE, thống kê độ dài/OOV/Fertility
    ├── model.py               # Encoder–Decoder LSTM (không Attention & Bahdanau/Luong)
    ├── train.py               # Huấn luyện mô hình Baseline và Attention
    ├── decode.py              # Greedy Search & Beam Search (± Length Normalization)
    ├── evaluate.py            # Đánh giá sacreBLEU, phân tích độ dài câu, vẽ Attention
    └── transformers/
        ├── transformer_model.py  # TransformerSeq2Seq (Pre-LN)
        ├── train.py              # Huấn luyện Transformer
        └── evaluate.py           # Đánh giá Transformer
```

---

## Cài đặt & Chạy thực nghiệm

```bash
pip install -q -r requirements.txt
```

1. **Kiểm tra dữ liệu & thống kê tokenizer:**
   ```bash
   PYTHONPATH=src python src/data.py
   ```
2. **Huấn luyện & đánh giá Seq2Seq (Baseline & Attention):**
   ```bash
   PYTHONPATH=src python src/train.py --mode both
   PYTHONPATH=src python src/evaluate.py
   ```
3. **Huấn luyện & đánh giá Transformer:**
   ```bash
   PYTHONPATH=src/transformers:src python src/transformers/train.py
   PYTHONPATH=src/transformers:src python src/transformers/evaluate.py
   ```
4. **Chạy ứng dụng dịch máy (Gradio):**
   ```bash
   python app.py
   ```

---

## Tóm tắt dữ liệu & Kết quả

### Dữ liệu (`IWSLT/mt_eng_vietnamese`, SentencePiece BPE `vocab_size = 8,000`)

| Tập | Số cặp câu | Độ dài TB (EN / VI) | Word OOV (EN / VI) | Subword `<unk>` (EN / VI) | Fertility (EN / VI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Train | `50,000` | `23.1 / 25.2` | `0.00% / 0.00%` | `0.191% / 0.198%` | `1.15 / 1.02` |
| Val | `1,500` | `23.6 / 24.8` | `2.01% / 1.11%` | `0.175% / 0.150%` | `1.18 / 1.04` |
| Test | `1,268` | `24.5 / 27.3` | `2.01% / 0.71%` | `0.255% / 0.205%` | `1.16 / 1.03` |

### Kết quả đánh giá trên tập Test (`n = 1,268`)

| Mô hình | Thời gian train | Chiến lược giải mã | `sacreBLEU` | Thời gian giải mã (`ms/câu`) |
| :--- | :---: | :--- | :---: | :---: |
| **Baseline (LSTM)** | `41.5 phút` (15 ep) | Greedy | `5.52` | `16.9` |
| **Baseline (LSTM)** | `41.5 phút` (15 ep) | Beam `k=5` (LN=True) | `5.50` | `112.1` |
| **Attention** | `87.8 phút` (15 ep) | Greedy | `15.94` | `33.1` |
| **Attention** | `87.8 phút` (15 ep) | Beam `k=3` (LN=True) | **`16.81`** | `104.0` |
| **Attention** | `87.8 phút` (15 ep) | Beam `k=5` (LN=True) | `16.79` | `181.2` |
| **Attention** | `87.8 phút` (15 ep) | Beam `k=10` (LN=True) | `16.30` | `398.3` |
| **Transformer (3L Pre-LN)** | **`12.9 phút`** (25 ep) | Greedy | **`20.92`** | `99.6` |
| **Transformer (3L Pre-LN)** | `12.9 phút` (25 ep) | Beam `k=5` (LN=True) | `20.43` | `490.8` |

---

## Biểu đồ trong `outputs/`

- [training_curves.png](outputs/training_curves.png) & [training_curves_2models.png](outputs/training_curves_2models.png): Đường cong Training & Validation Loss.
- [chart_q1_bleu.png](outputs/chart_q1_bleu.png): So sánh BLEU giữa Baseline và Attention.
- [chart_decode_tradeoff.png](outputs/chart_decode_tradeoff.png): Đánh đổi giữa BLEU và thời gian giải mã theo chiến lược Greedy / Beam.
- [bleu_by_length.png](outputs/bleu_by_length.png): Hiệu năng BLEU theo 5 nhóm độ dài câu nguồn.
- [chart_transformer_compare.png](outputs/chart_transformer_compare.png): So sánh BLEU và thời gian huấn luyện giữa 3 kiến trúc.
- [attn_grid_5.png](outputs/attn_grid_5.png) & [attn_grid_all.png](outputs/attn_grid_all.png): Lưới trực quan hóa ma trận Attention.
