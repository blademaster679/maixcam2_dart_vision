#!/usr/bin/env python3
"""Verify the portable bundle with only Python's standard library."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent
def main():
    manifest=json.loads((root/'PACKAGE_FILES.json').read_text(encoding='utf-8'));bad=[]
    for name,expected in manifest['sha256'].items():
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():bad.append(name);continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:bad.append(name)
    if bad:print('FAILED: '+', '.join(bad));return 2
    print(f'OK: {len(manifest["sha256"])} package files verified. No training started.');return 0
if __name__=='__main__':sys.exit(main())
