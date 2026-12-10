"""tractography/tractseg_v14.py (unchanged) with only its TractSeg install redirected to $TRACTO_ENV (TractSeg 2.10)
and HOME -> phase2/tractseg_home (holds the ~/.tractseg pretrained weights). Same arguments as tractseg_v14.py."""
import os
import sys
from pathlib import Path

P = Path(os.environ["MP"]) / "phase2"
os.environ["HOME"] = str(P / "tractseg_home")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tractseg_v14 as ts  # noqa: E402

ts.TRACTO = Path(os.environ["TRACTO_ENV"]) / "bin"
ts.main()
