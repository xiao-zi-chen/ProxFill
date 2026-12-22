"""Check published values and regenerate the supplementary tables on CPU."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
scripts = ['audit_paper_numbers.py', 'scripts/build_appendix_tables.py',
           'scripts/build_matched_controls_appendix.py',
           'scripts/build_uois_transfer_appendix.py',
           'scripts/build_housecat_transfer_appendix.py']
for name in scripts:
    subprocess.run([sys.executable, str(ROOT / name)], cwd=ROOT, check=True)
expected = {p.name for p in (ROOT / "paper_tables").glob("*.tex")}
actual = {p.name for p in (ROOT / "regenerated_tables").glob("*.tex")}
if not expected or actual != expected:
    raise RuntimeError(f"Unexpected table inventory: {actual ^ expected}")
for name in sorted(expected):
    pair = [(ROOT / d / name).read_text(encoding="utf-8") for d in ("regenerated_tables", "paper_tables")]
    if pair[0] != pair[1]:
        raise RuntimeError(f"Regenerated table differs: {name}")
print(f"PASS: {len(actual)} regenerated sources match their archived versions.")
