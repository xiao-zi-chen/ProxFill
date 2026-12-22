"""Verify the frozen inputs, run CPU score audits and export an offline frame explorer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT / "evidence/sha256.json").read_text(encoding="utf-8"))
    if not manifest:
        raise RuntimeError("Empty evidence manifest")
    for name, expected in manifest.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or changed input: {name}")
    print(f"PASS: {len(manifest)} input hashes verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("hashes", "original", "tables", "explorer", "all"), default="all")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE to keep all archived checks enabled")
    verify()
    scripts = {"original": "evidence/original/reproduce.py", "tables": "evidence/check_tables.py",
               "explorer": "evidence/explore.py"}
    for job, script in scripts.items():
        if args.only in ("all", job):
            subprocess.run([sys.executable, "-X", "utf8", str(ROOT / script)], check=True, cwd=ROOT,
                           env=dict(os.environ, PYTHONUTF8="1"))
    if args.only != "hashes":
        verify()


if __name__ == "__main__":
    main()
