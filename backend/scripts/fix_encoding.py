"""Patch generate_research_results.py for Windows UTF-8 compatibility."""
import re
from pathlib import Path

p = Path(__file__).parent / "generate_research_results.py"
txt = p.read_text(encoding="utf-8")

# 1. Fix print arrows  -> ASCII
txt = txt.replace('print("  \u2192 ', 'print("  -> ')
txt = txt.replace('print(f"  \u2192 ', 'print(f"  -> ')

# 2. Fix all open() calls for CSV and text files — add encoding="utf-8"
# Replace  open(OUT_DIR / "...", "w", newline="")  ->  open(..., "w", newline="", encoding="utf-8")
txt = re.sub(
    r'open\((OUT_DIR[^,]+),\s*"w",\s*newline=""\)',
    r'open(\1, "w", newline="", encoding="utf-8")',
    txt,
)
# Replace  open(OUT_DIR / "...", "w")  without newline
txt = re.sub(
    r'open\((OUT_DIR[^,]+),\s*"w"\)',
    r'open(\1, "w", encoding="utf-8")',
    txt,
)

# 3. Fix the cross-region table which has an arrow in the data
txt = txt.replace('"Train UK -> Test CG"', '"Train UK -> Test CG"')  # already ASCII, no-op

p.write_text(txt, encoding="utf-8")
print("Patched generate_research_results.py for UTF-8 / ASCII compatibility.")
