# Implementation Plan: Gradio UI fine-tune LoRA (VieNeu-TTS v3 Turbo)

Spec: [SPEC.md](../SPEC.md). Tasks: [todo.md](todo.md).

## Overview

Một file UI `finetune/gradio_app.py` (4 tab) + một module thuần `finetune/vieneu_lora/segment.py`. Bước nặng đều gọi script có sẵn qua subprocess. Thứ tự: logic cắt đoạn (rủi ro cao nhất, test được) → tab chuẩn bị data end-to-end trên Mac → các tab CUDA → README.

## Architecture Decisions

- **Script có sẵn qua subprocess**, không import `main()`: giữ CLI là nguồn sự thật, log stream được, train dừng được bằng `proc.terminate()`, crash của script không làm sập UI.
- **segment.py thuần** (input: list `Word`, output: list `Segment`, dataclass): test không cần whisper/audio. Tất cả I/O (whisper, đọc/ghi wav) nằm trong gradio_app.py.
- **Một helper `run_script(args)`** (generator yield log tích luỹ) dùng chung cho 4 tab; một biến toàn cục giữ tiến trình đang chạy cho nút Dừng. `ponytail: một job mỗi lúc` — đủ cho UI một người dùng.
- **Whisper model cache trong biến toàn cục**, nạp lười theo dropdown (`large-v3` mặc định, `large-v3-turbo`, `medium`); device `cuda` nếu có, không thì `cpu` + `int8`.
- **Bảng review = `gr.Dataframe`** cột `giữ|file|bắt_đầu|kết_thúc|giây|độ_tin|text`; clip cắt ra wav ngay lúc phân tích vào `<dataset>/raw_audio/`, nên nghe thử = đọc file theo dòng chọn. Xuất chỉ ghi `metadata.csv` cho dòng tick và xoá wav của dòng bỏ tick.
- **Open questions trong SPEC chốt theo đề xuất:** phân tích lại = thay bảng (hỏi trước khi ghi đè thư mục đã có data); dropdown model whisper; không tự lọc nhạc nền/nhiều người nói.
- **CUDA gate:** `torch.cuda.is_available()` kiểm trong try/except (torch có thể không cài) → tab 2–4 hiện `gr.Markdown` cảnh báo và nút bị disable.
- Biểu đồ train: đọc `<output>/<run>/train_log.jsonl` mỗi 5 s bằng `gr.Timer` → `gr.LinePlot`.

## Task List

### Phase 1: Foundation
- [ ] Task 1: segment.py + test_segment.py
- [ ] Task 2: extra `finetune-data` + kiểm faster-whisper chạy trên Mac

### Checkpoint 1
- [ ] test_segment xanh, suite chính xanh, whisper phiên âm được 1 file mẫu

### Phase 2: Chuẩn bị data (vertical slice, verify trên Mac)
- [ ] Task 3: Tab 1 — upload → phân tích → bảng + nghe clip
- [ ] Task 4: Tab 1 — xuất metadata.csv → chạy prepare_dataset.py → train.parquet

### Checkpoint 2
- [ ] Audio thật ~5 phút → train.parquet hợp lệ; review với người dùng

### Phase 3: Tab CUDA
- [ ] Task 5: Tab Train (log, biểu đồ, dừng) + CUDA gate
- [ ] Task 6: Tab Merge + đóng gói giọng + push HF
- [ ] Task 7: Tab Nghe thử

### Checkpoint 3
- [ ] App mở trên Mac, tab 2–4 hiện cảnh báo; (máy CUDA) chạy được — không verify được ở máy dev

### Phase 4
- [ ] Task 8: README mục "Dùng giao diện web"

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Timestamp từ của whisper lệch → cắt mất đầu/cuối chữ | High | Biên ở giữa khoảng lặng + đệm 0.15 s; review tay nghe từng clip |
| Whisper large-v3 chậm trên CPU Mac | Med | Dropdown chọn `large-v3-turbo`/`medium`; progress bar theo file |
| Whisper "ảo giác" chữ ở đoạn lặng/nhạc | Med | `vad_filter=True`; prob thấp → bỏ tick sẵn |
| Transcript whisper có số/viết tắt khác cách đọc | Low | prepare_dataset tự normalize như lúc suy luận; sửa tay trong bảng |
| Tab CUDA không test được trên máy dev | Med | Logic mỏng (chỉ build argv + stream); ghi rõ "chưa verify" khi báo cáo |
| Không có audio thật để test | Med | Sinh audio test bằng chính VieNeu TTS (ONNX/CPU) từ vài đoạn văn → phiên âm lại |

## Open Questions
- Không còn (chốt theo đề xuất trong SPEC). Muốn khác thì nói trước Task 3.
