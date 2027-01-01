"""``python -m ctxmem`` entry point (same CLI as the ``ctxmem`` script)."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
