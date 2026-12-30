import sys
from pathlib import Path

# In the built image the package is installed, and this directory does not exist
PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "diarization"
if PACKAGE_ROOT.is_dir():
    sys.path.insert(0, str(PACKAGE_ROOT))
