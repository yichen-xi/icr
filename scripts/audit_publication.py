#!/usr/bin/env python3
from __future__ import annotations
import argparse, re
from pathlib import Path
PATTERNS={
 "personal_path":re.compile(r"(?<![$\w.])/(?:home|data|Users)/[^/\s\"'<>]+"),
 "private_key":re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
 "api_token":re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|su8-[A-Za-z0-9_-]{16,})\b"),
 "private_ip":re.compile(r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.(?:\d{1,3}\.)\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.(?:\d{1,3}\.)\d{1,3})\b"),
}
def main()->int:
 ap=argparse.ArgumentParser(); ap.add_argument('root',nargs='?',default='.'); root=Path(ap.parse_args().root); findings=[]
 for p in root.rglob('*'):
  if not p.is_file() or '.git' in p.parts: continue
  try:text=p.read_text('utf-8')
  except UnicodeDecodeError:continue
  for kind,pat in PATTERNS.items():
   if pat.search(text):findings.append((kind,p.relative_to(root)))
 for kind,p in findings:print(f'{kind}: {p}')
 if findings:print(f'FAIL: {len(findings)} potential sensitive findings');return 1
 print('PASS: no configured sensitive patterns found');return 0
if __name__=='__main__':raise SystemExit(main())
