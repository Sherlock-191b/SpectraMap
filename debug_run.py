import runpy
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    runpy.run_path(
        str(ROOT / "main.py"),
        run_name="__main__",
    )
except Exception:
    traceback.print_exc()
    input("\nPress Enter to close...")