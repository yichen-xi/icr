#!/usr/bin/env python3
from __future__ import annotations
import hashlib
from pathlib import Path
def main() -> int:
 root=Path(__file__).resolve().parents[1]; manifest=root/'results/MANIFEST.sha256'; failures=[]
 for line in manifest.read_text('utf-8').splitlines():
  expected,rel=line.split('  ',1); p=root/rel
  actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else '<missing>'
  if actual!=expected: failures.append((rel,expected,actual))
 for rel,expected,actual in failures: print(f'FAIL {rel}: expected {expected}, got {actual}')
 if failures:return 1
 print(f'PASS: verified {len(manifest.read_text().splitlines())} committed result files');return 0
if __name__=='__main__':raise SystemExit(main())
