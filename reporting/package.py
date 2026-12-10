#!/usr/bin/env python3
"""Package tracked submission artifacts and verify every archived checksum."""
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / 'submission.zip'
files = [root / name for name in subprocess.check_output(
    ['git', 'ls-files'], cwd=root, text=True).splitlines()
    if name != 'reports/previous-20261117.pdf' and not name.startswith('.git')]
checks = ''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' +
                 str(p.relative_to(root)) + '\n' for p in files)
with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, 'variant1/' + str(path.relative_to(root)))
    archive.writestr('variant1/SHA256SUMS', checks)
with zipfile.ZipFile(target) as archive:
    assert archive.testzip() is None
    for line in checks.splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256(archive.read('variant1/' + name)).hexdigest() == digest
print(target)
