"""Call selected functions of a generator module, for generators that also build outputs the paper no longer uses.

    python paper/run_funcs.py make_tables lssh_main m4_main
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
mod = importlib.import_module(sys.argv[1])
for f in sys.argv[2:]:
    getattr(mod, f)()
