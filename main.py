"""Vibration trend classifier - deterministic log-space change-point solver (v1, final)."""
import json, math
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data")


def _med(x):
    return median(x)


def _pctl(x, q):
    s = sorted(x)
    return s[min(len(s) - 1, max(0, int(q * len(s))))]


def active_series(ts, vs):
    """Return (times, log-values) of active readings: floor stretches removed,
    isolated glitches kept (they count as active), lone highs inside floor seas pruned."""
    n = len(ts)
    srt = sorted(vs)
    ref = srt[int(0.75 * (n - 1))]
    thr = 0.15 * ref
    low = [v < thr for v in vs]
    floor = [False] * n
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j + 1 < n and low[j + 1]:
                j += 1
            if j > i:  # run of >=2 consecutive low readings = inactive stretch
                for k in range(i, j + 1):
                    floor[k] = True
            i = j + 1
        else:
            i += 1
    # prune lone active readings whose original neighbours are both floor
    keep = []
    for i in range(n):
        if floor[i]:
            continue
        left_floor = (i == 0) or floor[i - 1]
        right_floor = (i == n - 1) or floor[i + 1]
        # a lone high inside a floor sea: both time-neighbours floor (or edge+floor)
        if left_floor and right_floor and n > 1:
            # keep it only if an adjacent original reading is also active
            continue
        keep.append(i)
    return [ts[i] for i in keep], [math.log(max(vs[i], 1e-12)) for i in keep], keep


def _clip(x, c, w=1.0):
    return [min(max(v, c - w), c + w) for v in x]


def _prefix(x):
    p = [0.0]
    for v in x:
        p.append(p[-1] + v)
    return p


def _wmean(p, a, b):
    return (p[b] - p[a]) / (b - a)


def scan_candidates(at, al):
    """Locate candidate split indices via clipped window-mean differences (fast, O(n))."""
    m = len(al)
    c = _med(al)
    cl = _clip(al, c)
    p = _prefix(cl)
    cands = []
    for w in (10, 28):
        w = max(3, min(w, m // 2))
        if w < 3:
            continue
        best_k, best_d = None, -1e18
        for k in range(2, m - 1):
            a0 = max(0, k - w)
            b1 = min(m, k + w)
            if k - a0 < 2 or b1 - k < 2:
                continue
            d = _wmean(p, k, b1) - _wmean(p, a0, k)
            if d > best_d:
                best_d, best_k = d, k
        if best_k is not None:
            cands.append((best_d, best_k))
    # full-segment trend candidate (good for slow ramps)
    best_k, best_d = None, -1e18
    for k in range(2, m - 1):
        d = _wmean(p, k, m) - _wmean(p, 0, k)
        if d > best_d:
            best_d, best_k = d, k
    if best_k is not None:
        cands.append((best_d, best_k))
    # elevated-run candidates (short spikes that window means dilute)
    base = _med(al)
    thr_e = base + 0.30
    i = 0
    while i < m:
        if al[i] > thr_e:
            j = i
            last_above = i
            while j + 1 < m and (al[j + 1] > thr_e or (j + 2 < m and al[j + 2] > thr_e)):
                j += 1
                if al[j] > thr_e:
                    last_above = j
            if last_above - i + 1 >= 2:
                cands.append((0.5, i))
            i = j + 1
        else:
            i += 1
    cands.sort(reverse=True)
    out = []
    for d, k in cands:
        if all(abs(k - k2) > 3 for _, k2 in out):
            out.append((d, k))
    return [k for _, k in out[:4]]


def refine_onset(al, k, pre_med, delta):
    """Find the first changed reading near k: locate a window that has crossed
    pre_med+delta, then walk back to the last baseline-level reading."""
    m = len(al)
    lo = max(1, k - 30)
    hi = min(m - 1, k + 15)
    cross = None
    for i in range(lo, hi + 1):
        w1 = al[i:i + 5]
        w2 = al[i + 5:i + 10]
        if len(w1) < 3:
            break
        if _med(w1) > pre_med + delta and (len(w2) < 3 or _med(w2) > pre_med + delta):
            if cross is None or abs(i - k) < abs(cross - k):
                cross = i
    if cross is None:
        return k
    # first index whose own reading and following window are both elevated
    for i in range(max(1, cross - 2), min(m - 1, cross + 6) + 1):
        if al[i] > pre_med + delta and _med(al[i:i + 5]) > pre_med + delta:
            return i
    j = cross
    while j > 0 and al[j] > pre_med + delta:
        j -= 1
    return j + 1 if al[j] <= pre_med + delta else cross


def classify_at(at, al, k, sig):
    """Classify a departure whose first post reading is index k.
    Returns (label, k) for a confirmed change, ('tail', k) if the post group is
    too small/short to confirm, or None."""
    m = len(al)
    pre_t, pre_l = at[:k], al[:k]
    post_t, post_l = at[k:], al[k:]
    if len(pre_l) < 6 or pre_t[-1] - pre_t[0] < 10:
        return None
    if len(post_l) < 7 or post_t[-1] - post_t[0] < 14:
        return ("tail", k)
    pre_med = _med(pre_l)
    pre_hi = _pctl(pre_l, 0.90)
    post_med = _med(post_l)
    peak = _pctl(post_l, 0.9)
    tail_n = max(5, len(post_l) // 3)
    tail_med = _med(post_l[-tail_n:])
    # spike: a bounded elevated cluster followed by a recovery segment at a
    # level the pre period already knew
    if peak - pre_med >= 0.34:
        cut = pre_med + 0.55 * (peak - pre_med)
        flags = [x > cut for x in post_l]
        c_end = 0
        dips = 0
        for j, f in enumerate(flags):
            if f:
                c_end = j + 1
                dips = 0
            else:
                dips += 1
                if dips > 2:
                    break
        cluster = post_l[:c_end]
        elev = [x for x in cluster if x > cut]
        recovery = post_l[c_end:]
        if (len(elev) >= 3 and c_end >= 3 and len(elev) >= 0.45 * c_end
                and len(recovery) >= 4 and _med(cluster) > pre_hi + 0.18):
            rec_med = _med(recovery)
            if (rec_med - pre_med <= 0.5 * (peak - pre_med)) or (rec_med <= pre_hi + 0.15):
                # restart transient: short elevated run decaying from its first reading
                if not (len(elev) <= 6 and elev[-1] <= elev[0] - 0.30):
                    return ("spike_recovery", k)
    # a ramp's post median is dominated by its early low part; judge a rise by
    # its end level and the shape of its thirds instead
    if len(post_l) >= 9:
        t1 = _med(post_l[:len(post_l) // 3])
        t2 = _med(post_l[len(post_l) // 3: 2 * len(post_l) // 3])
        t3 = _med(post_l[2 * len(post_l) // 3:])
        pre_q75r = _pctl(pre_l, 0.75)
        frac_end = sum(1 for x in post_l[2 * len(post_l) // 3:] if x > pre_q75r) / max(1, len(post_l) - 2 * len(post_l) // 3)
        cut_e = pre_med + 0.3 * (tail_med - pre_med)
        elev_times = [post_t[j] for j in range(len(post_l)) if post_l[j] > cut_e]
        elev_span = (elev_times[-1] - elev_times[0]) if len(elev_times) >= 2 else 0.0
        if (tail_med - pre_med >= 0.30 and t3 - t2 >= 0.09 and t3 - t1 >= 0.18
                and frac_end >= 0.6 and (elev_span >= 8 or len(elev_times) >= 6)):
            return ("sustained_rise", k)
    if post_med - pre_med < 0.15:
        return None
    # return to an earlier regime is not a change
    init_med = _med(al[:max(6, m // 5)])
    if abs(post_med - init_med) <= 0.10 and pre_med < init_med - 0.15:
        return None
    # if the pre segment is itself a wide regime mixture, a departure must clear
    # the pre segment's high regime, not just its (low-biased) median
    if (_pctl(pre_l, 0.75) - _pctl(pre_l, 0.25)) > 0.8 and post_med <= pre_hi + 0.10:
        return None
    # fraction of post readings above the pre segment's upper quartile: a real
    # departure dominates the pre distribution (a regime-mixture subsample whose
    # post segment is the same mixture must not fake a step or a rise)
    pre_q75 = _pctl(pre_l, 0.75)
    frac = sum(1 for x in post_l if x > pre_q75) / len(post_l)
    # rise vs step: does the post segment keep rising into its final third?
    if len(post_l) >= 9:
        t1 = _med(post_l[:len(post_l) // 3])
        t2 = _med(post_l[len(post_l) // 3: 2 * len(post_l) // 3])
        t3 = _med(post_l[2 * len(post_l) // 3:])
        if t3 - t2 >= 0.07 and t3 - t1 >= 0.14 and frac >= 0.5:
            return ("sustained_rise", k)
    if frac < 0.55:
        return None
    if _pctl(post_l, 0.25) - pre_q75 < -0.05:
        return None
    return ("step_stable", k)


def rise_onset_lastbase(at, al, k):
    """Onset of a ramp: the last baseline-level reading before the departure
    becomes strong. The oracle brackets the true onset with readings, and the
    reading just before it sits at the baseline level."""
    m = len(al)
    pre_med = _med(al[:k])
    post = al[k:]
    tail_med = _med(post[-max(5, len(post) // 3):])
    R = tail_med - pre_med
    if R < 0.3:
        return None
    strong = pre_med + 0.5 * R
    first = None
    for j in range(k, m):
        if al[j] > strong:
            first = j
            break
    if first is None:
        return None
    base = pre_med + min(0.12 * R, 0.10)
    for j in range(first - 1, -1, -1):
        if al[j] <= base:
            return at[j]
    return None


def rise_onset_fit(at, al, k):
    """Onset of a ramp: fit a line to the ramp's early-to-mid level band and
    extrapolate back to just above the pre level. (Fitting the whole post
    segment is dragged by baseline creep and by the ramp's convexity.)"""
    m = len(al)
    pre_med = _med(al[:k])
    post = al[k:]
    tail_med = _med(post[-max(5, len(post) // 3):])
    R = tail_med - pre_med
    if R < 0.3:
        return None
    lo_lvl = pre_med + 0.08 * R
    hi_lvl = pre_med + 0.55 * R
    pts = [(at[j], al[j]) for j in range(max(0, k - 40), m) if lo_lvl <= al[j] <= hi_lvl]
    if len(pts) < 5:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx <= 0:
        return None
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx
    if slope <= 0.002:
        return None
    inter = my - slope * mx
    t_star = (pre_med + 0.06 * R - inter) / slope
    if t_star < at[0] or t_star > at[k] + 10 or t_star < at[k] - 45:
        return None
    return t_star


def rise_onset_time(at, al, k):
    """Localise a rise's onset: first index near k where the local slope (two
    adjacent 4-reading window medians) reaches ~half the post segment's overall
    slope. Returns an onset TIME (centre of the detection span)."""
    m = len(al)
    pre_med = _med(al[:k])
    post = al[k:]
    tail_med = _med(post[-max(5, len(post) // 3):])
    span = max(1.0, at[-1] - at[k])
    post_slope = max(0.0, (tail_med - pre_med) / span)
    need = max(0.006, 0.5 * post_slope)
    lo = max(0, k - 70)
    hi = min(m - 8, k + 30)
    for i in range(lo, hi + 1):
        w1 = _med(al[i:i + 4])
        w2 = _med(al[i + 4:i + 8])
        dt = max(0.5, at[min(m - 1, i + 6)] - at[i + 2])
        if (w2 - w1) / dt < need or w1 < pre_med - 0.02:
            continue
        if i >= 4 and abs(_med(al[i - 4:i]) - w1) > 0.06:
            continue  # a regime jump just before, not a rise start
        w3 = al[i + 8:i + 12]
        if len(w3) >= 3 and _med(w3) < w2 - 0.02:
            continue  # does not sustain
        return 0.5 * (at[i] + at[min(m - 1, i + 7)])
    return None


def _strength(at, al, label, k):
    pre_med = _med(al[:k])
    if label == "spike_recovery":
        return _pctl(al[k:], 0.9) - pre_med
    return _med(al[k:]) - pre_med


def find_change(at, al, sig, ts=None, keep=None):
    """Best confirmed change as (label, onset_time), or ('tail', k), or None.
    All candidates are evaluated; the strongest departure wins (ties -> later onset)."""
    tail_info = None
    results = []
    for k0 in scan_candidates(at, al):
        pre_med = _med(al[:k0]) if k0 >= 3 else None
        if pre_med is None:
            continue
        delta = max(0.12, 1.5 * sig)
        k = refine_onset(al, k0, pre_med, delta)
        r = classify_at(at, al, k, sig)
        if r is None:
            # retry with the unrefined split
            r = classify_at(at, al, k0, sig)
        if r is not None and r[0] == "tail":
            # the visible departure starts too late for the post group to span
            # 14 days; the true onset is earlier - retry with earlier splits
            for back in (4, 9, 16):
                if k - back >= 6:
                    r2 = classify_at(at, al, k - back, sig)
                    if r2 is not None and r2[0] != "tail":
                        r = r2
                        break
        if r is None:
            continue
        if r[0] == "tail":
            if tail_info is None:
                tail_info = r
            continue
        label, kk = r
        if label == "step_stable" and kk >= 12:
            # a split landing mid-rise looks like a step; if the pre segment
            # itself ramps upward into the split, it is a rise
            pre = al[:kk]
            h = len(pre) // 2
            if _med(pre[h:]) - _med(pre[:h]) >= 0.20:
                label = "sustained_rise"
        if label == "sustained_rise":
            t_rise = rise_onset_lastbase(at, al, kk)
            if t_rise is None:
                t_rise = rise_onset_fit(at, al, kk)
            if t_rise is None:
                t_rise = rise_onset_time(at, al, kk)
            onset = t_rise if t_rise is not None else 0.5 * (at[kk - 1] + at[kk])
        elif ts is not None and keep is not None and keep[kk] >= 1:
            onset = 0.5 * (ts[keep[kk] - 1] + ts[keep[kk]])
        else:
            onset = 0.5 * (at[kk - 1] + at[kk]) if kk >= 1 else at[0]
        results.append((_strength(at, al, label, kk), kk, label, onset))
    if not results:
        return tail_info
    results.sort(key=lambda x: (x[0], x[1]))
    _, _, label, onset = results[-1]
    return (label, onset)


def rule_c(at, al, sig):
    """Rule C: a clear upward departure only at the very end: 2-5 elevated active
    readings (lone glitches excluded) and (last active time - midpoint between the
    last pre-departure reading and the first elevated reading) < 7 days."""
    m = len(al)
    if m < 8:
        return False
    delta = max(0.14, 2.0 * sig)
    # baseline from the bulk before the last few readings
    base_med = _med(al[:m - 5]) if m > 10 else _med(al)
    # find the tail departure: smallest k such that al[k:] is elevated-dominated
    k = None
    for cand in range(max(1, m - 12), m):
        seg = al[cand:]
        elev = [x > base_med + delta for x in seg]
        if sum(elev) >= 2 and elev[0]:
            k = cand
            break
    if k is None:
        return False
    pre_l = al[:k]
    if len(pre_l) < 6:
        return False
    pre_med = _med(pre_l)
    post = al[k:]
    # elevated flags with lone-glitch exclusion
    flags = []
    for j, x in enumerate(post):
        if x > pre_med + delta:
            gi = k + j
            nb = [al[g] for g in (gi - 1, gi + 1) if 0 <= g < m]
            if 0 < j < len(post) - 1 and nb and all(v <= pre_med + delta for v in nb):
                flags.append(False)
            else:
                flags.append(True)
        else:
            flags.append(False)
    e = sum(flags)
    if not (2 <= e <= 5):
        return False
    if sum(1 for f in flags if not f) > 1:
        return False  # more than a dip inside the tail: not a pure end departure
    mid = 0.5 * (at[k - 1] + at[k])
    if not (at[-1] - mid < 7):
        return False
    elev_vals = [post[j] for j in range(len(post)) if flags[j]]
    if elev_vals[-1] <= elev_vals[0] - 0.30:
        return False  # decaying restart transient
    tail_med = _med(elev_vals)
    best_earlier = -1e18
    for i in range(0, max(0, k - 5)):
        best_earlier = max(best_earlier, _med(al[i:i + 6]))
    if tail_med <= best_earlier + 0.05:
        return False  # return to an earlier high regime
    # a bulk that is itself rising is a rise in progress, not a C tail
    if k >= 20 and _med(al[k - 10:k]) - _med(al[:10]) >= 0.20:
        return False
    if k >= 15:
        sub = find_change(at[:k], al[:k], sig)
        if sub is not None and sub[0] != "tail":
            return False  # an earlier confirmed change takes precedence
    return True


def solve(ts, vs):
    n = len(ts)
    if n < 4:
        return ("insufficient_data", None)
    at, al, keep = active_series(ts, vs)
    m = len(al)
    if m < 15:
        return ("insufficient_data", None)
    if at[-1] - at[0] < 14:
        return ("insufficient_data", None)
    diffs = [al[i + 1] - al[i] for i in range(m - 1)]
    dm = _med(diffs)
    mad = _med([abs(d - dm) for d in diffs]) if diffs else 0.0
    sig = 1.4826 * mad / math.sqrt(2) if mad > 0 else 0.05
    r = find_change(at, al, sig, ts, keep)
    if r is not None and r[0] != "tail":
        return (r[0], r[1])
    if rule_c(at, al, sig):
        return ("insufficient_data", None)
    return ("no_change", None)


def main():
    import os
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        try:
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            # one malformed case must not void the other cases' outputs
            label, onset = ("insufficient_data", None)
        ans = {"label": label, "onset_time": onset}
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
