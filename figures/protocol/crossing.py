import json, math, sys
D = json.load(open(sys.argv[1]))
XS = [6, 9, 12, 18, 24, 30]
METRICS = [("area full weak all", 1), ("area full weak 45-60", 1), ("area full weak >=60", 1),
           ("area cons weak all", 1), ("area cons weak 45-60", 1), ("area cons weak >=60", 1),
           ("wm_false", -1), ("default_weak full", 1), ("default_weak cons", 1), ("lobe2_rec_weak", 1),
           ("f1", 1), ("acc", 1), ("acc_l0", 1), ("nrmse_b1000", -1), ("nrmse_b3000", -1)]

def crossing(xs, ys, target, sign, logx=False):
    """Smallest x where the (linearly interpolated) CSD curve first reaches target; None if never; '<6' if already at 6."""
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    ok = lambda y: sign * (y - target) >= 0
    if ok(pts[0][1]):
        return "<=6"
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if ok(y1):
            t = (target - y0) / (y1 - y0)
            if logx:
                return math.exp(math.log(x0) + t * (math.log(x1) - math.log(x0)))
            return x0 + t * (x1 - x0)
    return None

def curve(l, k):
    return [D[f"MSMT-CSD l{l} @{x}"].get(k) for x in XS]

if __name__ == "__main__":
    for k, s in METRICS:
        row = [k]
        for who in ("A2 @6", "LobeINR fixed @6", "INR-MSMT-CSD @6"):
            t = D[who].get(k)
            c8, c8g, c4 = crossing(XS, curve(8, k), t, s), crossing(XS, curve(8, k), t, s, True), crossing(XS, curve(4, k), t, s)
            f = lambda v: "none" if v is None else (v if isinstance(v, str) else f"{v:.1f}")
            row.append(f"{who.split(' @')[0]}={t:.3f}: l8 {f(c8)} (log {f(c8g)}), l4 {f(c4)}")
        print(" | ".join(row))
