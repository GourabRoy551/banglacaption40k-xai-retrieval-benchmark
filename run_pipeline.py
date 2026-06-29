"""Run the exported notebook sections in order.

The files in src/ are section-by-section exports from the original notebook.
They intentionally share state, just like notebook cells do. This runner keeps a
single global namespace while executing the numbered scripts from top to bottom.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"


def main() -> None:
    namespace = {"__name__": "__main__"}
    scripts = sorted(SRC_DIR.glob("[0-9][0-9]_*.py"))

    if not scripts:
        raise FileNotFoundError(f"No exported section scripts found in {SRC_DIR}")

    for script in scripts:
        print(f"\n=== Running {script.relative_to(ROOT)} ===")
        code = script.read_text(encoding="utf-8")
        exec(compile(code, str(script), "exec"), namespace)


if __name__ == "__main__":
    main()
