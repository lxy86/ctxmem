"""Build a single-file Colab script embedding ctxmem + bench, so one
allocation runs the whole GPU benchmark and prints raw JSON.

    python bench/make_colab_script.py --model Qwen/Qwen2.5-7B-Instruct \
        --lengths 4096,8192,16384,32768 --out /tmp/colab_ctxmem.py
Then: colab run --gpu L4 --timeout 0 /tmp/colab_ctxmem.py
"""
import argparse
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--out", default="/tmp/colab_ctxmem.py")
    ap.add_argument("--extra-args", default="")
    args = ap.parse_args()
    files = {}
    for rel in ["ctxmem/__init__.py", "ctxmem/core.py", "bench/run_bench.py",
                "bench/overflow_bench.py"]:
        files[rel] = base64.b64encode((ROOT / rel).read_bytes()).decode()
    script = f'''
import base64, os, subprocess, sys, threading, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
def _hb():
    while True:
        time.sleep(20); print("HB", time.strftime("%H:%M:%S"), flush=True)
threading.Thread(target=_hb, daemon=True).start()
os.makedirs("ctxmem", exist_ok=True); os.makedirs("bench", exist_ok=True)
os.makedirs("results", exist_ok=True)
FILES = {files!r}
for rel, b64 in FILES.items():
    open(rel, "wb").write(base64.b64decode(b64))
if "--load-4bit" in {args.extra_args!r}:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1"])
print(subprocess.run([sys.executable, "-c",
    "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30)"],
    capture_output=True, text=True).stdout, flush=True)
proc = subprocess.Popen([sys.executable, "-u", "bench/run_bench.py", "--model", {args.model!r},
                    "--lengths", {args.lengths!r}] + {args.extra_args.split()!r},
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="", flush=True)
proc.wait()
print("BENCH_EXIT", proc.returncode, flush=True)
for f in sorted(os.listdir("results")):
    print("===FILE", f, flush=True)
    print(open(os.path.join("results", f)).read(), flush=True)
'''
    Path(args.out).write_text(script)
    print("wrote", args.out, len(script), "bytes")


if __name__ == "__main__":
    main()
