"""Web UI for the LoRA fine-tune pipeline in this folder (see README.md).

Tab 1 turns one or more LONG recordings of one speaker into a dataset: faster-whisper
transcribes them with word timestamps, ``vieneu_lora.segment`` cuts 3–15 s clips, you review
them in a table, and export runs ``prepare_dataset.py``. It runs on a Mac/CPU (no torch).
The other tabs drive ``train_lora.py`` / ``merge_lora.py`` / ``make_voice.py`` and need CUDA.

    pip install faster-whisper               # or: uv pip install faster-whisper
    uv run python finetune/gradio_app.py [--share]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "finetune"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(FT))

from vieneu_lora.segment import Word, segment_words   # noqa: E402
from vieneu_lora.utils import safe_path               # noqa: E402

HEADERS = ["giữ", "file", "bắt đầu", "kết thúc", "giây", "độ tin", "text"]
WHISPER_MODELS = ["large-v3", "large-v3-turbo", "medium"]
_proc: subprocess.Popen | None = None   # ponytail: one job at a time, enough for a one-user UI


# ---------------------------------------------------------------- helpers
def ft_path(p: str, what: str = "Đường dẫn") -> Path:
    # Inside finetune/ only: that folder is all the UI serves files from (matters with --share).
    try:
        return safe_path(safe_path(str(p).strip(), base=ROOT), base=FT)
    except ValueError:
        raise gr.Error(f"{what} phải nằm trong finetune/ (vd. finetune/dataset).")


def ds_paths(ds_dir: str) -> tuple[Path, Path]:
    ds = ft_path(ds_dir, "Thư mục dataset")
    return ds, ds / "raw_audio"


def has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def run_name(name: str) -> str:
    name = str(name).strip()
    if not re.fullmatch(r"[\w.-]+", name) or name.startswith("."):
        raise gr.Error("Tên run chỉ gồm chữ, số, '_', '-', '.'")
    return name


def _cuda_dlls() -> None:
    # ctranslate2 needs cuBLAS 12 / cuDNN 9 DLLs or the process dies on first use;
    # the CUDA torch wheel ships them in torch/lib.
    if os.name != "nt":
        return
    import importlib.util
    spec = importlib.util.find_spec("torch")
    lib = Path(spec.origin).parent / "lib" if spec and spec.origin else None
    if lib and lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = f"{lib}{os.pathsep}{os.environ['PATH']}"


def asr_worker(npy: str, name: str, device: str) -> None:
    """Child process: transcribe a 16 kHz .npy, print one JSON line per segment."""
    import faulthandler
    import json
    faulthandler.enable()            # a native crash still leaves a stack in stderr
    _cuda_dlls()
    from faster_whisper import WhisperModel
    print(f"faster-whisper {name} on {device}", file=sys.stderr, flush=True)
    model = WhisperModel(name, device=device, compute_type="float16" if device == "cuda" else "int8")
    segs, _ = model.transcribe(np.load(npy), language="vi", word_timestamps=True, vad_filter=True)
    for sg in segs:
        print(json.dumps({"end": sg.end, "words": [[w.start, w.end, w.word, w.probability]
                                                   for w in (sg.words or [])]}), flush=True)


def transcribe(audio16k, name: str, on_progress) -> list[Word]:
    """Run asr_worker in a child (ctranslate2 can kill the whole process on Windows).
    Falls back to CPU when the CUDA run dies."""
    import json
    import tempfile
    try:
        import ctranslate2
        import faster_whisper  # noqa: F401
    except ImportError:
        raise gr.Error("Chưa cài faster-whisper: chạy `uv pip install faster-whisper` rồi mở lại app.")
    # ponytail: model reloads per file (~10 s); keep a long-lived worker if that ever matters
    devices = ["cuda", "cpu"] if ctranslate2.get_cuda_device_count() > 0 else ["cpu"]
    with tempfile.TemporaryDirectory() as tmp:
        npy = str(Path(tmp) / "a.npy")
        np.save(npy, audio16k.astype(np.float32))
        for dev in devices:
            words: list[Word] = []
            err = Path(tmp) / f"{dev}.log"
            with open(err, "w", encoding="utf-8") as ef:
                p = subprocess.Popen([sys.executable, "-u", __file__, "--asr-worker", npy, name, dev],
                                     cwd=ROOT, stdout=subprocess.PIPE, stderr=ef, text=True,
                                     encoding="utf-8")
                for line in p.stdout:
                    d = json.loads(line)
                    words += [Word(*w) for w in d["words"]]
                    on_progress(d["end"])
                code = p.wait()
            log = err.read_text(encoding="utf-8", errors="replace").strip()
            print(log, file=sys.stderr)
            if code == 0:
                return words
            tail = "\n".join(log.splitlines()[-8:])
            print(f"[asr] whisper on {dev} exited with {code}", file=sys.stderr)
            if dev == devices[-1]:
                raise gr.Error(f"faster-whisper trên {dev} bị lỗi (mã {code}): {tail}")
            gr.Warning(f"faster-whisper trên GPU bị lỗi (mã {code}), chuyển sang CPU (chậm hơn). "
                       f"Log: {tail}", duration=None)
    return []


def run_script(script: str, *args: str):
    """Run a finetune/ script, yield its accumulated output (last 300 lines)."""
    global _proc
    if _proc and _proc.poll() is None:
        raise gr.Error("Đang có một tiến trình chạy, hãy đợi hoặc bấm Dừng.")
    cmd = [sys.executable, "-u", str(FT / script), *args]
    lines = ["$ " + " ".join(cmd[1:])]
    _proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
    for line in _proc.stdout:
        lines.append(line.rstrip())
        yield "\n".join(lines[-300:])
    code = _proc.wait()
    lines.append(f"\n[xong, mã thoát {code}]" if code == 0 else f"\n[LỖI, mã thoát {code}]")
    yield "\n".join(lines[-300:])


def stop():
    if _proc and _proc.poll() is None:
        _proc.terminate()
        return "Đã gửi lệnh dừng."
    return "Không có tiến trình nào đang chạy."


# ---------------------------------------------------------------- tab 1: data
def analyze(files, ds_dir, model_name, min_prob, overwrite, progress=gr.Progress()):
    import librosa
    import soundfile as sf
    import soxr

    if not files:
        raise gr.Error("Hãy chọn ít nhất một file audio.")
    ds, raw = ds_paths(ds_dir)
    existing = (raw.is_dir() and any(raw.iterdir())) or (ds / "metadata.csv").exists()
    if existing and not overwrite:
        raise gr.Error(f"{ds} đã có dữ liệu. Tick 'Ghi đè' để xoá raw_audio/, metadata.csv, "
                       f"train.parquet cũ, hoặc đổi thư mục.")
    if existing:
        shutil.rmtree(raw, ignore_errors=True)
        for f in ("metadata.csv", "train.parquet"):
            (ds / f).unlink(missing_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    rows, used = [], set()
    for fi, f in enumerate(files):
        path = Path(f if isinstance(f, str) else f.name)
        progress(fi / len(files), desc=f"Phiên âm {path.name} ({fi + 1}/{len(files)})")
        wav, sr = librosa.load(str(path), sr=None, mono=True)
        stem = re.sub(r"[^\w-]+", "_", path.stem).strip("_") or "audio"
        while stem in used:
            stem += "_"
        used.add(stem)
        dur, desc = len(wav) / sr, f"Phiên âm {path.name} ({fi + 1}/{len(files)})"
        words = transcribe(soxr.resample(wav, sr, 16000), model_name,
                              lambda t: progress((fi + min(t / dur, 1)) / len(files), desc=desc))
        for k, s in enumerate(segment_words(words, min_prob=min_prob, total=len(wav) / sr), 1):
            name = f"{stem}_{k:04d}.wav"
            sf.write(str(raw / name), wav[int(s.start * sr):int(s.end * sr)], sr, subtype="PCM_16")
            rows.append([s.keep, name, s.start, s.end, round(s.duration, 2), s.prob, s.text])
    return rows, summary(rows), None


def ticked(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0")


def summary(rows) -> str:
    if not rows:
        return "Chưa có clip."
    kept = [r for r in rows if ticked(r[0])]
    mins = sum(float(r[4]) for r in kept) / 60
    return (f"**{len(rows)} clip**, giữ {len(kept)} ({mins:.1f} phút), bỏ tick {len(rows) - len(kept)}. "
            f"Bấm một dòng để nghe; sửa chữ trực tiếp trong bảng; clip độ tin thấp đã bỏ tick sẵn.")


def table_rows(df) -> list[list]:
    rows = df.values.tolist() if hasattr(df, "values") else (df or [])
    return [r for r in rows if len(r) == len(HEADERS) and str(r[1]).strip()]


def preview(df, ds_dir, evt: gr.SelectData):
    rows = table_rows(df)
    if not rows or evt.index[0] >= len(rows):
        return None
    _, raw = ds_paths(ds_dir)
    p = safe_path(str(rows[evt.index[0]][1]), base=raw)
    return str(p) if p.is_file() else None


def export(df, ds_dir):
    rows = table_rows(df)
    if not rows:
        raise gr.Error("Bảng clip đang trống: bấm \"1. Phân tích\" và đợi chạy xong (bảng hiện clip) rồi mới xuất.")
    kept = [r for r in rows if ticked(r[0])]
    if not kept:
        raise gr.Error(f"Cả {len(rows)} clip đang bỏ tick (độ tin dưới ngưỡng). Tick lại các clip nghe ổn, "
                       "hoặc hạ thanh \"Bỏ tick clip có độ tin dưới\" rồi phân tích lại.")
    ds, _ = ds_paths(ds_dir)
    with open(ds / "metadata.csv", "w", encoding="utf-8") as f:
        f.write("file_name|text\n")
        for r in kept:
            text = re.sub(r"\s+", " ", str(r[6]).replace("|", " ")).strip()
            if text:
                f.write(f"{r[1]}|{text}\n")
    yield f"Đã ghi {ds / 'metadata.csv'} ({len(kept)} clip). Đang chạy prepare_dataset.py…"
    yield from run_script("prepare_dataset.py", "--dataset-dir", str(ds))


def data_tab():
    gr.Markdown("Upload một hoặc nhiều file audio dài của **cùng một người nói** (sạch, ít vang, "
                "không nhạc nền). App tự phiên âm, cắt clip 3–15 s để bạn duyệt, rồi xuất `train.parquet`.")
    with gr.Row():
        files = gr.File(label="Audio dài", file_count="multiple", file_types=["audio"], scale=2)
        with gr.Column(scale=1):
            ds_dir = gr.Textbox(label="Thư mục dataset", value="finetune/dataset")
            model = gr.Dropdown(WHISPER_MODELS, value="large-v3", label="Model faster-whisper")
            min_prob = gr.Slider(0, 1, value=0.6, step=0.05, label="Bỏ tick clip có độ tin dưới")
            overwrite = gr.Checkbox(label="Ghi đè dữ liệu đã có trong thư mục")
            go = gr.Button("1. Phân tích", variant="primary")
    info = gr.Markdown("Chưa có clip.")
    table = gr.Dataframe(headers=HEADERS, datatype=["bool", "str", "number", "number", "number", "number", "str"],
                         interactive=True, wrap=True, static_columns=[1, 2, 3, 4, 5],
                         column_widths=["5%", "15%", "9%", "9%", "7%", "8%", "47%"], max_height=480)
    clip = gr.Audio(label="Nghe clip đang chọn", type="filepath", interactive=False)
    export_btn = gr.Button("2. Xuất dataset → train.parquet", variant="primary")
    log = gr.Textbox(label="Log", lines=12, max_lines=20, autoscroll=True)

    go.click(analyze, [files, ds_dir, model, min_prob, overwrite], [table, info, clip])
    table.select(preview, [table, ds_dir], clip)
    table.change(lambda df: summary(table_rows(df)), table, info)
    export_btn.click(export, [table, ds_dir], log)


# ---------------------------------------------------------------- tab 2: train
def train(data, run, epochs, max_steps, r, alpha, target, batch, accum, lr, grad_ckpt, merge):
    data_p = ft_path(data, "File dữ liệu")
    if not data_p.is_file():
        raise gr.Error(f"Không thấy {data_p}. Xuất dataset ở tab 1 trước.")
    args = ["--data", str(data_p), "--run", run_name(run), "--epochs", str(epochs),
            "--max-steps", str(int(max_steps)), "--r", str(int(r)), "--alpha", str(int(alpha)),
            "--target", target, "--batch-size", str(int(batch)), "--grad-accum", str(int(accum)),
            "--lr", str(lr)]
    args += ["--grad-checkpoint"] * bool(grad_ckpt) + ["--merge"] * bool(merge)
    yield from run_script("train_lora.py", *args)


def train_curves(run):
    """train_log.jsonl → long table (step, value, metric) for the line plot."""
    import pandas as pd
    import json
    try:
        log = FT / "output" / run_name(run) / "train_log.jsonl"
    except gr.Error:
        log = None
    rows = []
    if log and log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            for k in ("audio_loss", "acc_cb0", "eval_loss", "eval_acc_cb0"):
                if k in rec:
                    rows.append({"step": rec["step"], "value": rec[k], "metric": k})
    return pd.DataFrame(rows, columns=["step", "value", "metric"])


def train_tab(cuda: bool):
    gr.Markdown("Theo dõi: `audio_loss` giảm dần; `acc_cb0` phải ở 0.2–0.4 ngay từ đầu và tăng. "
                "`acc_cb0` gần 0 nghĩa là dữ liệu có vấn đề. Dừng khi `eval_loss` ngừng giảm.")
    with gr.Row():
        data = gr.Textbox(label="Dữ liệu", value="finetune/dataset/train.parquet")
        run = gr.Textbox(label="Tên run (→ finetune/output/<run>)", value="my_voice")
    with gr.Row():
        epochs = gr.Number(label="Epochs", value=3, minimum=0.1)
        max_steps = gr.Number(label="Max steps (0 = theo epochs)", value=0, precision=0, minimum=0)
        r = gr.Number(label="LoRA r", value=16, precision=0, minimum=1)
        alpha = gr.Number(label="LoRA alpha", value=32, precision=0, minimum=1)
    with gr.Row():
        target = gr.Dropdown(["backbone", "all"], value="backbone", label="Target",
                             info="'all' thêm acoustic decoder: bám giọng hơn, cần nhiều data hơn")
        batch = gr.Number(label="Batch size", value=4, precision=0, minimum=1)
        accum = gr.Number(label="Grad accum", value=4, precision=0, minimum=1)
        lr = gr.Number(label="Learning rate", value=2e-4)
    with gr.Row():
        grad_ckpt = gr.Checkbox(label="Gradient checkpointing (tiết kiệm VRAM)")
        merge = gr.Checkbox(label="Merge model đầy đủ khi xong", value=True)
    with gr.Row():
        start = gr.Button("Bắt đầu train", variant="primary", interactive=cuda)
        stop_btn = gr.Button("Dừng", variant="stop")
    plot = gr.LinePlot(x="step", y="value", color="metric", label="Train log", height=320)
    log = gr.Textbox(label="Log", lines=14, max_lines=24, autoscroll=True)
    start.click(train, [data, run, epochs, max_steps, r, alpha, target, batch, accum, lr, grad_ckpt, merge], log)
    stop_btn.click(stop, None, log)
    gr.Timer(5).tick(train_curves, run, plot)
    run.change(train_curves, run, plot)


# ---------------------------------------------------------------- tab 3: merge + voice
def merge(adapter, out, hub_repo, private):
    args = ["--adapter", str(ft_path(adapter, "Adapter")), "--out", str(ft_path(out, "Thư mục merged"))]
    if str(hub_repo).strip():
        args += ["--push-to-hub", str(hub_repo).strip()] + ["--private"] * bool(private)
    yield from run_script("merge_lora.py", *args)


def make_voice(clip, out, name, desc, gender, default):
    if not clip:
        raise gr.Error("Chọn một clip 3–8 s của đúng người nói đó.")
    if not str(name).strip():
        raise gr.Error("Đặt tên cho giọng.")
    out_p = ft_path(out, "Thư mục merged")
    if not out_p.is_dir():
        raise gr.Error(f"Không thấy {out_p}. Merge trước.")
    ref = out_p / "ref_voice.wav"   # make_voice.py only reads paths under the working dir
    shutil.copyfile(clip, ref)
    args = ["--audio", str(ref), "--name", str(name).strip(), "--description", str(desc),
            "--gender", gender or "", "--out", str(out_p)] + ["--default"] * bool(default)
    yield from run_script("make_voice.py", *args)


def merge_tab(cuda: bool):
    gr.Markdown("Bỏ qua bước merge nếu đã tick 'Merge model đầy đủ khi xong' lúc train. "
                "Push Hugging Face cần đăng nhập trước (`huggingface-cli login` hoặc biến `HF_TOKEN`).")
    with gr.Row():
        adapter = gr.Textbox(label="Adapter", value="finetune/output/my_voice/adapter")
        out = gr.Textbox(label="Thư mục merged", value="finetune/output/my_voice/merged")
    with gr.Row():
        hub_repo = gr.Textbox(label="Push lên Hugging Face (repo id, để trống = không push)",
                              placeholder="your-name/VieNeu-TTS-v3-Turbo-my-voice")
        private = gr.Checkbox(label="Repo private", value=True)
    merge_btn = gr.Button("Merge", variant="primary", interactive=cuda)
    gr.Markdown("### Đóng gói giọng → `voices_v3_turbo.json`")
    with gr.Row():
        clip = gr.Audio(label="Clip 3–8 s của đúng người nói", type="filepath", sources=["upload"])
        with gr.Column():
            name = gr.Textbox(label="Tên giọng", value="Giọng của tôi")
            desc = gr.Textbox(label="Mô tả", placeholder="Nữ · Bắc · Phong cách tự nhiên")
            gender = gr.Dropdown(["", "female", "male"], value="", label="Giới tính")
            default = gr.Checkbox(label="Đặt làm giọng mặc định", value=True)
    voice_btn = gr.Button("Đóng gói giọng", variant="primary")
    stop_btn = gr.Button("Dừng", variant="stop")
    log = gr.Textbox(label="Log", lines=12, max_lines=20, autoscroll=True)
    merge_btn.click(merge, [adapter, out, hub_repo, private], log)
    voice_btn.click(make_voice, [clip, out, name, desc, gender, default], log)
    stop_btn.click(stop, None, log)


# ---------------------------------------------------------------- tab 4: listen
_tts: dict = {}


def load_model(model_dir):
    from vieneu import Vieneu
    p = ft_path(model_dir, "Thư mục model")
    if not (p / "voices_v3_turbo.json").is_file():
        raise gr.Error(f"Không thấy voices_v3_turbo.json trong {p}. Đóng gói giọng ở tab 3 trước.")
    _tts.clear()
    _tts[str(p)] = Vieneu(mode="v3turbo", backend="pytorch", backbone_repo=str(p))
    voices = _tts[str(p)].list_preset_voices()
    default = getattr(_tts[str(p)], "_default_voice", None)
    return gr.update(choices=voices, value=default if default in [v for _, v in voices] else voices[0][1])


def synth(model_dir, voice, text):
    p = str(ft_path(model_dir, "Thư mục model"))
    if p not in _tts:
        raise gr.Error("Bấm 'Nạp model' trước.")
    if not str(text).strip():
        raise gr.Error("Nhập văn bản.")
    import tempfile
    tts = _tts[p]
    out = Path(tempfile.mkdtemp()) / "out.wav"
    tts.save(tts.infer(str(text), voice=voice), str(out))
    return str(out)


def listen_tab(cuda: bool):
    with gr.Row():
        model_dir = gr.Textbox(label="Model đã merge", value="finetune/output/my_voice/merged")
        load = gr.Button("Nạp model", interactive=cuda)
    voice = gr.Dropdown(label="Giọng", choices=[])
    text = gr.Textbox(label="Văn bản", lines=3, value="Xin chào, đây là giọng đã được fine-tune bằng LoRA.")
    go = gr.Button("Đọc", variant="primary", interactive=cuda)
    audio = gr.Audio(label="Kết quả", type="filepath", interactive=False)
    load.click(load_model, model_dir, voice)
    go.click(synth, [model_dir, voice, text], audio)


def build() -> gr.Blocks:
    cuda = has_cuda()
    with gr.Blocks(title="VieNeu LoRA fine-tune") as demo:
        gr.Markdown("# 🦜 VieNeu-TTS v3 Turbo: fine-tune LoRA một giọng")
        with gr.Tab("1. Chuẩn bị data"):
            data_tab()
        for title, tab in (("2. Train LoRA", train_tab), ("3. Merge + đóng gói giọng", merge_tab),
                           ("4. Nghe thử", listen_tab)):
            with gr.Tab(title):
                if not cuda:
                    gr.Markdown("⚠️ **Máy này không có GPU CUDA.** Train, merge và nghe thử model "
                                "fine-tune chỉ chạy trên GPU NVIDIA. Hãy chạy app trên máy có GPU "
                                "hoặc Colab (`--share`). Tab 1 vẫn dùng được ở đây.")
                tab(cuda)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Gradio UI for VieNeu LoRA fine-tuning")
    ap.add_argument("--share", action="store_true", help="public link (Colab)")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--asr-worker", nargs=3, metavar=("NPY", "MODEL", "DEVICE"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.asr_worker:
        return asr_worker(*args.asr_worker)
    build().queue().launch(server_name=args.host, server_port=args.port, share=args.share,
                           allowed_paths=[str(FT)])


if __name__ == "__main__":
    main()
