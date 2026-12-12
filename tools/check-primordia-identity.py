"""CI-only check: verify canonical Git bytes without checkout EOL conversion."""

from hashlib import sha256
from subprocess import check_output

BASE = "556206601cf2b1d916c1074dfd6b0335c4c7c82f"
MARKER = b"### In Loving Memory of Ashlan Haley Rapponotti"
MEMORIAL_SHA256 = "4b206c50ca285c2c839d218938a41e0acfb1e172c61103d7b9d8c3d3ad0ab4ba"
UPSTREAM_LICENSE_SHA256 = "2b44d8d9a71aead092d67a6c365ed7c3ca54e8bbb265b1f4a8393aa66ef2cd80"


def canonical(path):
    return check_output(["git", "cat-file", "blob", f"HEAD:{path}"])


readme = canonical("README.md")
license_bytes = canonical("LICENSE.md")
if readme.count(MARKER) != 1:
    raise SystemExit("Expected exactly one memorial section.")
if sha256(readme[readme.index(MARKER):]).hexdigest() != MEMORIAL_SHA256:
    raise SystemExit("The complete memorial section changed.")
if sha256(license_bytes).hexdigest() != UPSTREAM_LICENSE_SHA256:
    raise SystemExit("The canonical upstream MIT license changed.")
print(f"Canonical memorial and upstream MIT license match {BASE}.")
