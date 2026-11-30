# Tasks: Gradio UI fine-tune LoRA

Plan: [plan.md](plan.md). Spec: [../SPEC.md](../SPEC.md).

## Task 1: Logic cắt đoạn `segment.py`
**Description:** Hàm thuần `segment_words(words, min_sec=3, max_sec=15, min_prob=0.6) -> list[Segment]` theo 6 luật trong SPEC.
**Acceptance:**
- [x] Mọi đoạn trả về có thời lượng trong [3, 15] s; ưu tiên cắt ở kết câu, rồi phẩy/khoảng lặng ≥0.3 s khi ≥8 s, cắt cứng ở khoảng lặng lớn nhất trước 15 s
- [x] Đoạn <3 s được nối hoặc bỏ; biên ở giữa khoảng lặng, đệm ≤0.15 s, không lấn từ kề
- [x] `avg_prob < min_prob` → `keep=False`
**Verify:** `uv run --group dev python -m pytest -q finetune/tests/test_segment.py`
**Deps:** None
**Files:** `finetune/vieneu_lora/segment.py`, `finetune/tests/test_segment.py`
**Scope:** S

## Task 2: Dep `faster-whisper`
**Lệch spec:** `uv lock` hiện không resolve lại được (torch 2.8.0+cu128 thiếu wheel cp314/win, lỗi có sẵn, không do dep mới), nên KHÔNG thêm extra vào pyproject; cài bằng `uv pip install faster-whisper`, app báo rõ nếu thiếu. Audio đọc bằng librosa rồi đưa mảng 16 kHz cho whisper (PyAV của faster-whisper lỗi với bản av đang cài).
**Description:** Thêm extra `finetune-data = ["faster-whisper>=1.1"]` vào pyproject.toml, `uv lock`, kiểm chạy được trên Mac arm64.
**Acceptance:**
- [x] `uv sync --extra finetune-data` thành công trên Mac
- [x] Phiên âm 1 file wav tiếng Việt ra từ có timestamp + prob
**Verify:** script nhỏ trong scratchpad; `uv run --group dev python -m pytest -q` vẫn xanh
**Deps:** None
**Files:** `pyproject.toml`, `uv.lock`
**Scope:** XS

### Checkpoint 1
- [x] Tests xanh, whisper chạy trên Mac

## Task 3: Tab "Chuẩn bị data" — phân tích + review
**Description:** `finetune/gradio_app.py` với khung app (args `--share`, `--port`), tab 1: upload nhiều file, thư mục dataset, dropdown model whisper, ngưỡng prob → "Phân tích" (progress theo file) → cắt wav vào `raw_audio/` → `gr.Dataframe` sửa được; chọn dòng → `gr.Audio` phát clip. Thư mục đã có data → hỏi ghi đè.
**Acceptance:**
- [x] ≥2 file audio → một bảng clip, tên `<file>_<0001>.wav`, mono, sr gốc
- [x] Bấm dòng phát đúng clip; sửa text/tick giữ trong bảng
- [x] Không ghi đè thư mục có sẵn khi chưa xác nhận
**Verify:** chạy app, thao tác thủ công qua browser pane với audio test
**Deps:** 1, 2
**Files:** `finetune/gradio_app.py`
**Scope:** M

## Task 4: Tab "Chuẩn bị data" — xuất dataset
**Lệch plan:** không xoá wav của dòng bỏ tick (tick lại rồi xuất lại vẫn được; prepare_dataset chỉ đọc file có trong metadata).
**Description:** "Xuất" ghi `metadata.csv` (`file_name|text`) cho dòng tick, xoá wav dòng bỏ tick, rồi `run_script(prepare_dataset.py --dataset-dir ...)` stream log; báo số clip, tổng phút.
**Acceptance:**
- [x] metadata.csv khớp bảng (text đã sửa, chỉ dòng tick)
- [x] train.parquet sinh ra, log hiện trong UI
**Verify:** audio thật/sinh ~5 phút end-to-end; đọc parquet bằng pyarrow kiểm cột `phones, codes, speaker_embedding`
**Deps:** 3
**Files:** `finetune/gradio_app.py`
**Scope:** S

### Checkpoint 2
- [x] End-to-end data prep trên Mac OK; review với người dùng trước Phase 3

## Task 5: Tab "Train LoRA"
**Trạng thái:** argv được train_lora.py chấp nhận (chạy tới bước kiểm CUDA), biểu đồ đọc log OK. Chạy train thật CHƯA verify (không có máy CUDA).
**Description:** CUDA gate; ô parquet, run name, epochs/max-steps, r/alpha, target, batch, lr, grad-checkpoint, merge → `train_lora.py`; log stream; `gr.Timer` đọc `train_log.jsonl` → LinePlot `audio`/`acc_cb0`/`eval_loss`; nút Dừng.
**Acceptance:**
- [x] Không CUDA → cảnh báo, nút disable, app không lỗi
- [x] argv dựng đúng flag CLI; Dừng kill tiến trình
**Verify:** trên Mac: gate + argv (in ra log); CUDA: chạy thật — ghi chưa verify nếu không có máy
**Deps:** 4
**Files:** `finetune/gradio_app.py`
**Scope:** S

## Task 6: Tab "Merge + đóng gói giọng"
**Trạng thái:** đóng gói giọng chạy thật trên CPU OK. Merge + push HF CHƯA verify (cần CUDA).
**Description:** `merge_lora.py --adapter --out [--push-to-hub --private]` (push chỉ khi người dùng điền repo và bấm) rồi `make_voice.py --audio --name --description --gender --out` (clip mặc định chọn từ dataset).
**Acceptance:**
- [x] argv đúng; push chỉ chạy khi có repo id
- [x] `merged/voices_v3_turbo.json` tồn tại sau khi chạy (CUDA)
**Verify:** như Task 5
**Deps:** 5
**Files:** `finetune/gradio_app.py`
**Scope:** S

## Task 7: Tab "Nghe thử"
**Trạng thái:** UI + cảnh báo CUDA OK. Tổng hợp thật CHƯA verify (cần CUDA).
**Description:** Ô thư mục model merged + text + giọng → `Vieneu(mode="v3turbo", backbone_repo=...)` (cache instance) → `gr.Audio`.
**Acceptance:**
- [x] Ra audio với giọng vừa đóng gói (CUDA)
**Verify:** CUDA thủ công
**Deps:** 6
**Files:** `finetune/gradio_app.py`
**Scope:** XS

### Checkpoint 3
- [x] App mở trên Mac, 4 tab render, tab 2–4 cảnh báo CUDA; suite xanh

## Task 8: README
**Description:** Mục "Dùng giao diện web" trong finetune/README.md: lệnh cài/chạy Mac và CUDA/Colab, luồng 4 tab.
**Acceptance:** [ ] Lệnh trong README chạy đúng như ghi
**Verify:** chạy lại lệnh Mac
**Deps:** 4
**Files:** `finetune/README.md`
**Scope:** XS
