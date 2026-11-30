"""LoRA fine-tuning for VieNeu-TTS v3 Turbo.

Three small modules, all built on the inference classes shipped in the ``vieneu`` SDK:

* :mod:`.data`  — turns (phones, codes, speaker embedding) rows of ONE speaker into the
  2-D token sequences the model reads (no in-context reference), and pads a batch.
* :mod:`.model` — teacher-forcing forward pass + loss for the v3 Turbo network.
* :mod:`.lora`  — attach LoRA adapters (PEFT), save / load / merge them.
"""
import importlib

# Lazy (PEP 562): the torch-free helpers (utils, segment) used by prepare_dataset.py and the
# Gradio data tab must import on a machine without torch.
_LAZY = {"V3TurboLoraDataset": "data", "collate_batch": "data", "load_rows": "data",
         "compute_loss": "model", "forward_train": "model",
         "attach_lora": "lora", "lora_state_dict": "lora", "merge_lora_into": "lora",
         "save_adapter": "lora", "load_adapter": "lora"}


def __getattr__(name):
    if name in _LAZY:
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "V3TurboLoraDataset", "collate_batch", "load_rows",
    "compute_loss", "forward_train",
    "attach_lora", "lora_state_dict", "merge_lora_into", "save_adapter", "load_adapter",
]
