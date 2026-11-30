"""faster-whisper in its own process for gradio_app.py (a native crash must not kill the UI).

    python finetune/asr_worker.py AUDIO_16K.npy MODEL cpu|cuda

Prints one JSON line per segment: {"end": s, "words": [[start, end, word, prob], ...]}.
Import order matters on Windows: onnxruntime (faster-whisper's VAD) fails with "DLL initialization
routine failed" when loaded after ctranslate2, and ctranslate2 can crash with an access violation
when gradio/numpy are loaded first. So: onnxruntime, then ctranslate2, then the rest.
"""
import faulthandler
import os
import sys

faulthandler.enable()            # a native crash still leaves a stack in stderr
npy, name, device = sys.argv[1:4]
if os.name == "nt" and device == "cuda":
    # ctranslate2 needs cuBLAS 12 / cuDNN 9; the CUDA torch wheel ships them in torch/lib.
    import importlib.util
    spec = importlib.util.find_spec("torch")
    lib = os.path.join(os.path.dirname(spec.origin), "lib") if spec and spec.origin else ""
    if os.path.isdir(lib):
        os.add_dll_directory(lib)
        os.environ["PATH"] = lib + os.pathsep + os.environ["PATH"]

try:
    import onnxruntime  # noqa: E402,F401
    vad = True
except Exception as e:  # noqa: BLE001
    print(f"onnxruntime unavailable ({e}); transcribing without the VAD filter", file=sys.stderr, flush=True)
    vad = False
import ctranslate2  # noqa: E402,F401
from faster_whisper import WhisperModel  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402

print(f"faster-whisper {name} on {device}, ctranslate2 {ctranslate2.__version__}", file=sys.stderr, flush=True)
model = WhisperModel(name, device=device, compute_type="float16" if device == "cuda" else "int8")
print("model loaded", file=sys.stderr, flush=True)
segs, _ = model.transcribe(np.load(npy), language="vi", word_timestamps=True, vad_filter=vad)
for s in segs:
    print(json.dumps({"end": s.end, "words": [[w.start, w.end, w.word, w.probability]
                                              for w in (s.words or [])]}), flush=True)
