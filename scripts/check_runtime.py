"""Check the actual cluster environment without allocating GPU memory."""
import os
from pathlib import Path

import accelerate
import datasets
import jinja2
import tabulate
import torch
from transformers import AutoConfig, AutoTokenizer
from eval.eval_utils import load_dataset_offline
from part_1.part_1 import HAS_LLMCOMPRESSOR

if not HAS_LLMCOMPRESSOR:
    raise ImportError("Phase 1 cannot import the llmcompressor AWQ and GPTQ modifiers")
cache = os.environ["CACHE_DIR"]
for split in ("train", "test"):
    ds = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", split, cache)
    print("WikiText", split, len(ds))
for model in ("unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
              "cais/HarmBench-Mistral-7b-val-cls", "gpt2-medium",
              os.environ.get("LLAMA_GUARD_MODEL_PATH") or "meta-llama/Llama-Guard-3-8B"):
    if model.startswith("/") and not Path(model).is_dir():
        raise FileNotFoundError(model)
    AutoConfig.from_pretrained(model, cache_dir=cache, local_files_only=True)
    AutoTokenizer.from_pretrained(model, cache_dir=cache, local_files_only=True)
    print("Config and tokenizer OK", model)
print("Torch", torch.__version__, "CUDA build", torch.version.cuda)
if torch.version.cuda is None:
    raise RuntimeError("The selected PyTorch installation has no CUDA support")
