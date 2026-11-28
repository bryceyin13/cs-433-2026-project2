"""Project-relative input and output locations."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VMR_MANIFEST = ROOT / "data/vmr/manifest.json"
VMR_DATA = ROOT / "data/vmr/prepared"
TEMP = ROOT / "tmp"


def project_output(path):
    destination = (ROOT / path).resolve()
    destination.relative_to(ROOT)
    return destination
