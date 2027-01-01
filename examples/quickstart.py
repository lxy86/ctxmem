"""ctxmem quickstart (CPU, small model).

    pip install "git+https://github.com/lxy86/ctxmem.git"
    python examples/quickstart.py

Ingests a needle-in-filler document, prints the fixed-size state and
overflow signal, queries it, then saves and reloads the state file.
Swap the model id for a 7B 4-bit model on a 16 GB consumer GPU for the
configuration measured in the README.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ctxmem import CtxMem, CtxMemConfig
from ctxmem.cli import demo_document

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)

with CtxMem(model, tok, CtxMemConfig(retained_budget=2048)) as cm:
    cm.ingest_text(demo_document())
    print("state:", cm.state_info())
    if cm.overflow.overflowed:
        print("overflow: fall back to full-context retrieval")
    print(cm.generate("Question: What is the vault access code? Answer:"))
    cm.save("memory.ctxmem")

# Later / another process: same base model, restore the fixed-size state.
cm2 = CtxMem.from_state(model, tok, "memory.ctxmem")
print("reloaded:", cm2.state_info())
print(cm2.generate("Question: What is the vault access code? Answer:"))
