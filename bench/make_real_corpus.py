"""Build a real-document corpus for the needle benchmark: concatenated
CPython standard-library source (real code, no repeated synthetic filler).

    python bench/make_real_corpus.py --out /tmp/ctxmem_corpus.txt

Source: an explicit list of well-known modules from the local CPython
install's stdlib (mixed sizes first, so even the 4k slice spans several
modules), concatenated until --min-bytes is reached. CPython is
licensed under the PSF License Agreement 2.0
(https://docs.python.org/3/license.html). The corpus file itself is not
redistributed with ctxmem; this script regenerates it and run_bench.py
records its sha256/size/token count in the results JSON.
"""
import argparse
import platform
import sysconfig
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/ctxmem_corpus.txt")
    ap.add_argument("--min-bytes", type=int, default=400_000)
    args = ap.parse_args()
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    modules = ["glob.py", "csv.py", "calendar.py", "fractions.py",
               "pathlib.py", "textwrap.py", "pprint.py", "statistics.py",
               "argparse.py", "difflib.py", "inspect.py", "tarfile.py",
               "typing.py", "zipfile/__init__.py", "threading.py",
               "configparser.py", "ast.py", "random.py", "gettext.py",
               "hashlib.py", "string.py", "re/__init__.py",
               "urllib/parse.py"]
    parts, used, total = [], [], 0
    for name in modules:
        p = stdlib / name
        text = p.read_text(encoding="utf-8", errors="replace")
        parts.append(f"\n\n# ==== {name} ====\n{text}")
        used.append(name)
        total += len(text)
        if total >= args.min_bytes:
            break
    Path(args.out).write_text("".join(parts), encoding="utf-8")
    print(f"python {platform.python_version()} stdlib={stdlib}")
    print(f"modules ({len(used)}): {', '.join(used)}")
    print(f"wrote {args.out} {total} chars")


if __name__ == "__main__":
    main()
