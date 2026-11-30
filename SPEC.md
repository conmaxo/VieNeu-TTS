# Spec: Gradio UI cho chuẩn bị data + fine-tune LoRA (VieNeu-TTS v3 Turbo)

## Objective

Một web UI (Gradio) bọc toàn bộ quy trình trong [finetune/README.md](finetune/README.md) để người không quen CLI tự làm được một giọng LoRA:

1. **Chuẩn bị data** — upload **một hoặc nhiều file audio dài** của *cùng một người nói* → tự phiên âm (faster-whisper) → tự cắt thành clip 3–15 s → bảng review (nghe, sửa chữ, bỏ clip xấu) → xuất `metadata.csv` + `raw_audio/` → chạy `prepare_dataset.py` → `train.parquet`.
2. **Train LoRA** — chọn parquet + vài tham số → chạy `train_lora.py`, log trực tiếp, biểu đồ loss / `acc_cb0`, nút dừng.
3. **Merge + đóng gói giọng** — `merge_lora.py` (tuỳ chọn push Hugging Face, private) + `make_voice.py`.
4. **Nghe thử** — nhập text → tổng hợp bằng model đã merge.

Người dùng: chủ một giọng muốn fine-tune, có audio dài (podcast, sách nói, bài đọc) chứ không có sẵn clip đã cắt + transcript.

Môi trường: tab 1 chạy được trên Mac (CPU, không torch). Tab 2–4 cần CUDA (`train_lora.py` chỉ hỗ trợ CUDA); chạy UI trên máy NVIDIA hoặc Colab với `--share`. Trên máy không có CUDA, tab 2–4 hiện thông báo thay vì lỗi.

### User stories / acceptance

- Upload 2 file mp3 dài 20 phút → bấm "Phân tích" → nhận bảng ~150–250 clip, mỗi clip 3–15 s, có text, cờ "giữ".
- Bấm một dòng → nghe đúng clip đó; sửa text trong bảng được giữ khi xuất.
- Clip có độ tin cậy ASR thấp được bỏ tick sẵn để người dùng nghe lại.
- "Xuất dataset" chỉ ghi các clip được tick; `prepare_dataset.py` chạy xong ra `train.parquet`, log hiện trong UI.
- Train: log `audio` / `acc_cb0` / `eval_loss` cập nhật trong lúc chạy; bấm "Dừng" thì tiến trình con bị kill, checkpoint gần nhất còn nguyên.
- Merge + make_voice tạo `merged/` có `voices_v3_turbo.json`; nghe thử bằng giọng đó ra audio.

## Tech Stack

- Python ≥3.10, `gradio>=5.49.1` (đã là dep core).
- **Mới:** `faster-whisper` (model `large-v3`, `language="vi"`, `word_timestamps=True`, `vad_filter=True`) — thêm vào extra mới `finetune-data` trong `pyproject.toml` (đã được duyệt).
- Có sẵn: `soundfile`, `soxr`, `numpy`, `pyarrow` (extra finetune), SDK `vieneu`.
- Các bước nặng gọi **script có sẵn qua subprocess** (`prepare_dataset.py`, `train_lora.py`, `merge_lora.py`, `make_voice.py`) — không viết lại logic của chúng.

## Commands

```bash
# Mac / CPU: chỉ chuẩn bị data
uv sync --extra finetune-data
uv run python finetune/gradio_app.py

# Máy CUDA: đủ 4 tab
uv sync --extra finetune --extra finetune-data
uv run python finetune/gradio_app.py --share     # --share cho Colab

# Test
uv run --group dev python -m pytest -q finetune/tests/test_segment.py
uv run --group dev python -m pytest -q            # suite chính, không được hỏng
```

## Project Structure

```
finetune/
  gradio_app.py          MỚI  UI 4 tab; chỉ glue: gọi ASR, segment, subprocess, đọc log
  vieneu_lora/
    segment.py           MỚI  logic thuần (không I/O): word timestamps → danh sách đoạn 3–15 s
  tests/
    test_segment.py      MỚI  test cho segment.py (không cần torch)
  README.md              SỬA  thêm mục "Dùng giao diện web"
pyproject.toml           SỬA  thêm extra finetune-data = ["faster-whisper>=1.1"]
```

Dữ liệu ghi ra (không commit, như hiện tại):

```
finetune/dataset/            (hoặc thư mục người dùng nhập)
  raw_audio/<tênfile>_<0001>.wav
  metadata.csv               file_name|text
  train.parquet
finetune/output/<run>/       adapter/, checkpoint-*/, merged/, train_log.jsonl
```

### Luật cắt đoạn (segment.py)

Input: list từ `(start, end, word, prob)` của một file. Output: list `(start, end, text, avg_prob)`.

1. Gom từ tuần tự. Ưu tiên cắt sau dấu kết câu (`. ? ! …`) khi đoạn ≥ 3 s.
2. Đoạn ≥ 8 s mà chưa gặp kết câu → cắt ở dấu phẩy/`;`/`:` hoặc khoảng lặng ≥ 0.3 s gần nhất.
3. Không bao giờ vượt 15 s: nếu từ tiếp theo làm vượt, cắt ở khoảng lặng lớn nhất trong đoạn hiện tại.
4. Đoạn < 3 s: nối vào đoạn kề nếu tổng ≤ 15 s, không thì bỏ.
5. Biên cắt = giữa khoảng lặng giữa hai từ, mỗi bên đệm tối đa 0.15 s, không lấn sang từ khác.
6. `avg_prob < 0.6` (chỉnh được trong UI) → cờ `keep=False`.

Clip ghi ra: mono, giữ sample rate gốc, WAV PCM16.

## Code Style

Theo style hiện có của `finetune/`: docstring đầu file nói cách chạy, `from __future__ import annotations`, hàm nhỏ, comment ngắn, tiếng Anh trong code, tiếng Việt trong UI.

```python
def segment_words(words: list[Word], min_sec: float = 3.0, max_sec: float = 15.0,
                  min_prob: float = 0.6) -> list[Segment]:
    """Group word timestamps of ONE file into 3–15 s training clips (pure, no I/O)."""
```

- `segment.py` không import gradio/whisper/soundfile — chỉ dữ liệu vào/ra để test được.
- Subprocess: `sys.executable` + đường dẫn script, stream stdout từng dòng ra `gr.Textbox` qua generator.
- Đường dẫn người dùng nhập đi qua `vieneu_lora.utils.safe_path` như các script hiện có.

## Testing Strategy

- `finetune/tests/test_segment.py` (pytest, không torch): mọi đoạn trong [3, 15] s; ưu tiên cắt ở kết câu; câu > 15 s bị cắt ở khoảng lặng lớn nhất; đoạn ngắn được nối/bỏ; biên không lấn từ; prob thấp → `keep=False`.
- Glue UI: kiểm thủ công — chạy app trên Mac với một file audio thật ~5 phút: phân tích → sửa 1 dòng → bỏ tick 1 dòng → xuất → `metadata.csv` đúng, `train.parquet` sinh ra.
- Tab train/merge/nghe thử: kiểm trên máy CUDA (ngoài khả năng kiểm của máy dev này) — ghi rõ là chưa verify nếu không có máy CUDA.
- Suite chính `pytest -q` phải vẫn xanh.

## Boundaries

- **Always:** gọi lại script có sẵn thay vì viết lại; giữ `prepare_dataset.py`/`train_lora.py` nguyên hành vi CLI; chạy test trước khi báo xong; cảnh báo trong UI rằng mọi file phải cùng một người nói.
- **Ask first:** thêm dep ngoài `faster-whisper`; sửa `train_lora.py`/`prepare_dataset.py`; thêm diarization / khử nhiễu / tách nhạc nền; thêm hỗ trợ MPS.
- **Never:** commit audio/dataset/checkpoint; tự push Hugging Face khi người dùng chưa bấm; xoá dữ liệu trong `finetune/dataset` có sẵn mà không hỏi (xuất mới vào thư mục đã có dữ liệu → hỏi ghi đè).

## Success Criteria

- [ ] `uv run python finetune/gradio_app.py` mở được trên Mac (chỉ extra `finetune-data`), tab 2–4 hiện thông báo cần CUDA.
- [ ] Từ ≥1 audio dài → bảng clip 3–15 s → xuất ra `metadata.csv` + `raw_audio/` + `train.parquet` hợp lệ cho `train_lora.py`.
- [ ] Sửa text / bỏ tick trong bảng được phản ánh đúng trong `metadata.csv`.
- [ ] `test_segment.py` xanh; `pytest -q` chính không hỏng.
- [ ] README có mục hướng dẫn UI.
- [ ] (Máy CUDA) train hiện log + biểu đồ, dừng được; merge + make_voice + nghe thử chạy.

## Open Questions

1. Phân tích thêm file mới khi bảng đã có dữ liệu: **thay bảng** (mặc định đề xuất) hay **cộng dồn**?
2. Kích thước model whisper mặc định: `large-v3` (chính xác, ~3 GB, chậm trên CPU — ~0.5–1× thời gian thực trên M-series) hay cho chọn `medium`/`large-v3-turbo` trong dropdown? Đề xuất: dropdown, mặc định `large-v3`.
3. Có cần bỏ qua đoạn có nhạc nền / nhiều người nói tự động không? Đề xuất: không (ngoài phạm vi), dựa vào review tay.
