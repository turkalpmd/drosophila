"""Central path resolution: every path is relative to the repository root (no hard-coded absolute paths)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
CHEXCHONET = DATA / 'chexchonet'
IMAGES = CHEXCHONET / 'images'
METADATA = CHEXCHONET / 'metadata.csv'
CONNECTOME = DATA / 'connectome' / 'banc'
CKPT = ROOT / 'checkpoints'
REPORTS = ROOT / 'reports'
RUNS = ROOT / 'runs'
for _p in (CKPT, REPORTS, RUNS):
    _p.mkdir(parents=True, exist_ok=True)
