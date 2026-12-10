"""One-off: rewrite b < 50 as exactly 0 in the input / test / staged gradient files of one subject (in place, atomic,
.bak kept; only b-value tokens < 50 change). Usage: fix_b0_bval.py <S>"""
import os
import shutil
import sys
from pathlib import Path

H = Path(os.environ["DATA_ROOT"])
S = sys.argv[1]
files = sorted(H.glob(f"data_v14/{S}/input/*/dwi.bval")) + sorted(H.glob(f"data_v14/{S}/input/*/test_dwi.bval")) + \
    sorted(H.glob(f"data_v14/{S}/input/*/dwi.b")) + sorted(H.glob(f"data_v14/{S}/input/*/test_dwi.b")) + \
    sorted(H.glob(f"midl_paper/data/{S}/staged/*/dwmri.bval"))
for f in files:
    txt = f.read_text()
    if f.suffix == ".bval":
        new = "\n".join(" ".join("0" if float(t) < 50 else t for t in line.split()) for line in txt.strip("\n").split("\n")) + "\n"
    else:
        out = []
        for line in txt.split("\n"):
            tok = line.split()
            if line.startswith("#") or len(tok) != 4 or float(tok[3]) >= 50:
                out.append(line)
            else:
                out.append(" ".join(tok[:3] + ["0"]))
        new = "\n".join(out)
    n = sum(1 for a, b in zip(txt.split(), new.split()) if a != b)
    if n == 0:
        print(f, "unchanged")
        continue
    bak = f.with_name(f.name + ".bak")
    if not bak.exists():
        shutil.copy2(f, bak)
    tmp = f.with_name(f".{f.name}.{os.getpid()}")
    tmp.write_text(new)
    os.replace(tmp, f)
    print(f, "tokens changed", n)
