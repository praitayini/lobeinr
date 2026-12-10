"""Direction-count series spN (N = 9, 12, 18, 24, 30) for the protocol figure, from make_splits_v14.py.

Same per-shell FPS order as sp6 (sparse_bench fps_order, seed 42); per shell the first N directions train, the next 2
validate and the rest test (slices: a shell with fewer directions gives min(N, n_shell) train, min(2, rest) val).
Written next to make_splits_v14.py's own output: data_v14/<S>/splits/sp<N>/*_indices.txt and splits/spN_splits.json.
make_splits_v14.py's splits.json is left as it was.
Usage: make_splits_spN.py [<id>]   (default 102816)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

NS = (9, 12, 18, 24, 30)
RULE = ("make_splits_v14 spN rule on the same per-shell FPS order (sparse_bench fps_order, seed 42): first min(N, n_shell)"
        " train, next min(2, rest) val, rest test; nested: sp6 input (first 8 per shell) is contained in every spN input")

spec = importlib.util.spec_from_file_location("ms", Path(__file__).resolve().parent / "make_splits_v14.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


_read_idx = ms.read_idx


class _Unchecked:
    def __eq__(self, other):
        return True


def read_idx(p: Path):
    return _read_idx(p) if Path(p).exists() else _Unchecked()


def main() -> None:
    sid = sys.argv[1] if len(sys.argv) > 1 else "102816"
    S = f"hcp_sub{sid}"
    out = ms.ROOT / "data_v14" / S / "splits"
    summary_file = out / "splits.json"
    kept = summary_file.read_bytes() if summary_file.exists() else None
    ms.PROTOCOLS = {f"sp{n}": {s: (n, ms.N_VAL, None) for s in (1000, 2000, 3000)} for n in NS}
    ms.read_idx = read_idx  # old v7 split files are compared only where they exist
    sys.argv = [sys.argv[0], sid]
    ms.main()
    summary = json.loads(summary_file.read_text())
    if kept is None:
        summary_file.unlink()
    else:
        summary_file.write_bytes(kept)
    sp6_file = out / "sp6/input_indices.txt"
    sp6_input = set(_read_idx(sp6_file)) if sp6_file.exists() else None
    res = {"rule": RULE, "fps_order": summary["fps_order"], "splits": {}}
    for n in NS:
        tag = f"sp{n}"
        if sp6_input is not None:
            assert sp6_input <= set(_read_idx(out / tag / "input_indices.txt")), tag
        t = summary["splits"][tag]
        res["splits"][tag] = {"n_input": t["n_input"], "per_shell": t["per_shell"]}
    (out / "spN_splits.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "spN_splits.json")


if __name__ == "__main__":
    main()
