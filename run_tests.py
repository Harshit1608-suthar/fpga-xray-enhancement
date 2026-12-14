"""
run_tests.py -- run every test in tests/ with plain Python (no pytest needed).

    python run_tests.py

Each test_* function in tests/test_*.py is called; an AssertionError (or any
exception) is a FAIL, a tests.test_hls.Skip is a SKIP. Exit code 0 only if
nothing failed. The same files also work with `python -m pytest` if installed.
"""

import importlib
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def main():
    files = sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "tests"))
                   if f.startswith("test_") and f.endswith(".py"))
    passed = failed = skipped = 0
    t0 = time.time()
    for name in files:
        mod = importlib.import_module(name)
        print(f"\n{name}")
        for attr in sorted(a for a in dir(mod) if a.startswith("test_")):
            fn = getattr(mod, attr)
            if not callable(fn):
                continue
            try:
                fn()
                print(f"  PASS  {attr}")
                passed += 1
            except Exception as exc:                     # noqa: BLE001
                if type(exc).__name__ == "Skip":
                    print(f"  SKIP  {attr}  ({exc})")
                    skipped += 1
                else:
                    print(f"  FAIL  {attr}")
                    print("        " + "".join(traceback.format_exception_only(exc)).strip())
                    failed += 1
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped "
          f"in {time.time() - t0:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
