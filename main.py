#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per case from
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR
(default /output), using the same stem.

Method (standard library only, fully deterministic):
  * work in log space (amplitudes are multiplicative);
  * drop low "floor" readings logged while the machine is inactive:
    the largest gap in the sorted log values, accepted only when the
    upper cluster sits at least 1 log unit above the lower one, plus
    a local pass that drops any reading sitting far below the active
    level on both sides of it in time;
  * rules A/B: fewer than 15 active readings, or an active span under
    14 days, is insufficient_data;
  * rule C: a clear upward departure confined to the last 2-5 active
    readings, within 7 days of the end, is insufficient_data (a lone
    glitch, a decaying restart transient or a return to an earlier
    high regime does not trigger it);
  * otherwise fit four shapes to binned medians of the active series
    (flat / step / flat-then-linear rise / spike with recovery) and
    pick by BIC with a noise floor, guarded by materiality thresholds
    (a step must also be tight inside each of its segments, and a
    spike must stand clear of the bin-median noise).  The bin values
    are despiked first (only a bin deviating from both neighbours is
    replaced), so one glitch reading cannot fake a step or a spike,
    and a spike's bump boundaries are tightened on the raw readings
    before the sustained-second-half test;
  * a short spike that the 30-bin medians smear away is caught by a
    raw-reading scan (at least 3 consecutive elevated readings over
    at least 2 days, noise-guarded, sustained second half, recovery
    toward the earlier baseline, with the run extended back over a
    gradual leading edge) when the binned shapes say no change;
  * refine the onset on the raw active readings (two-constant split
    on 3-median-smoothed values for steps; the median of the log-space,
    value-space and binned hockey-stick kinks for rises, refined to
    the sharpest sustained jump that starts near the baseline and
    disagrees with the fitted hockey line, or pushed later only when
    the kink sits on an elevated level (a flat pre-onset plateau);
    the bump's 35%-height leading edge for spikes);
  * a detected change is only confirmed when at least 6 readings
    spanning 8 days precede it and at least 7 readings spanning
    12 days follow it, else it is insufficient_data (a decaying
    tail is a transient and reads no_change).
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def robust_sigma(xs, center):
    """MAD-based robust standard deviation of xs around center."""
    if not xs:
        return 0.0
    dev = sorted(abs(x - center) for x in xs)
    n = len(dev)
    mad = dev[n // 2] if n % 2 else 0.5 * (dev[n // 2 - 1] + dev[n // 2])
    return 1.4826 * mad


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


# ---------------------------------------------------------------- floor

def floor_mask(t, y):
    """Indices of low inactive (floor) readings, or an empty set."""
    n = len(y)
    if n < 4:
        return set()
    sy = sorted(y)
    # The largest gap is the floor split only when the upper side is
    # a real cluster: a lone upward glitch can open a bigger gap above
    # the active readings than the floor gap, and taking it would
    # discard the whole active series (seen on a synthetic step case).
    min_hi = max(5, int(math.ceil(0.1 * n)))
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        if n - (i + 1) < min_hi:
            continue
        g = sy[i + 1] - sy[i]
        if g > best_gap:
            best_gap, best_i = g, i
    floor = set()
    if best_gap >= 0.35 and best_i >= 0:
        lo = sy[:best_i + 1]
        hi = sy[best_i + 1:]
        if median(hi) - median(lo) >= 1.0:
            thr = 0.5 * (sy[best_i] + sy[best_i + 1])
            floor = {j for j in range(n) if y[j] < thr}
    # local pass: a reading far below the active level on both sides
    # in time is a floor reading even when its level drifts with the
    # trend (a step or a rise is only low on one side, never both).
    extra = set()
    for j in range(n):
        if j in floor:
            continue
        before = [y[k] for k in range(max(0, j - 4), j)]
        after = [y[k] for k in range(j + 1, min(n, j + 5))]
        if len(before) < 2 or len(after) < 2:
            continue
        if t[j] - t[j - len(before)] > 14.0:
            continue
        if t[j + len(after)] - t[j] > 14.0:
            continue
        if y[j] < median(before) - 1.5 and y[j] < median(after) - 1.5:
            extra.add(j)
    floor |= extra
    return floor


# ------------------------------------------------------- binned shapes

def make_bins(ta, ya, nb=30):
    """Quantile bins: (center time, median log value, count, first, last)."""
    na = len(ta)
    if na < 8:
        nb = max(1, na // 2)
    per = na / float(nb)
    bins = []
    for b in range(nb):
        lo = int(b * per)
        hi = int((b + 1) * per)
        if hi <= lo:
            continue
        bins.append((median(ta[lo:hi]), median(ya[lo:hi]),
                     float(hi - lo), lo, hi))
    return bins


def _wmean(vals, wts):
    return sum(a * b for a, b in zip(vals, wts)) / sum(wts)


def _sse_const(vals, wts):
    m = _wmean(vals, wts)
    return sum(b * (a - m) ** 2 for a, b in zip(vals, wts)), m


def fit_hockey_bins(ts, ys, ws):
    """Flat-then-linear fit on binned data; returns (sse, k, a, slope)."""
    nb = len(ts)
    best = (float("inf"), None, None, None)
    for k in range(2, nb - 2):
        tk = ts[k]
        s00 = s01 = s11 = sy0 = sy1 = 0.0
        for i in range(nb):
            x = 0.0 if i < k else ts[i] - tk
            w = ws[i]
            s00 += w
            s01 += w * x
            s11 += w * x * x
            sy0 += w * ys[i]
            sy1 += w * x * ys[i]
        det = s00 * s11 - s01 * s01
        if abs(det) < 1e-12:
            continue
        a = (sy0 * s11 - sy1 * s01) / det
        s = (s00 * sy1 - s01 * sy0) / det
        if s <= 0:
            continue
        sse = 0.0
        for i in range(nb):
            pred = a if i < k else a + s * (ts[i] - tk)
            sse += ws[i] * (ys[i] - pred) ** 2
        if sse < best[0]:
            best = (sse, k, a, s)
    return best


# ------------------------------------------------- prefix-sum raw fits

def _prefix(ta, ya):
    """Prefix sums of 1, t, t^2, y, t*y, y^2 for fast segment fits."""
    n = len(ta)
    p0 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    for i in range(n):
        t = ta[i]
        y = ya[i]
        p0[i + 1] = p0[i] + 1.0
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        py[i + 1] = py[i] + y
        pty[i + 1] = pty[i] + t * y
        py2[i + 1] = py2[i] + y * y
    return p0, pt, pt2, py, pty, py2


def _seg_sse(p, i0, i1):
    p0, pt, pt2, py, pty, py2 = p
    cnt = i1 - i0
    if cnt <= 0:
        return 0.0
    s = py[i1] - py[i0]
    s2 = py2[i1] - py2[i0]
    v = s2 - s * s / cnt
    return v if v > 0.0 else 0.0


def best_two_const(ta, ya, lo_i, hi_i, min_side=3):
    """Best split of ya[lo_i:hi_i] into two constants; returns (sse, k)."""
    p = _prefix(ta, ya)
    best = (float("inf"), None)
    for k in range(lo_i + min_side, hi_i - min_side + 1):
        tot = _seg_sse(p, lo_i, k) + _seg_sse(p, k, hi_i)
        if tot < best[0]:
            best = (tot, k)
    return best


def best_hockey_raw(ta, ya, min_post_span, min_post=8):
    """Best flat-then-linear kink on raw data (prefix sums, O(n)).

    Returns the kink time, or None.  A coarse grid plus a local
    refine keeps this fast even for 30000 readings.
    """
    n = len(ta)
    if n < 12:
        return None
    p0, pt, pt2, py, pty, py2 = _prefix(ta, ya)
    total_y2 = py2[n]

    def eval_k(k):
        tk = ta[k]
        cnt_post = n - k
        if cnt_post < min_post:
            return None
        if ta[-1] - tk < min_post_span:
            return None
        s00 = float(n)
        s01 = (pt[n] - pt[k]) - tk * cnt_post
        s11 = (pt2[n] - pt2[k]) - 2.0 * tk * (pt[n] - pt[k]) \
            + tk * tk * cnt_post
        sy0 = py[n]
        sy1 = (pty[n] - pty[k]) - tk * (py[n] - py[k])
        det = s00 * s11 - s01 * s01
        if abs(det) < 1e-12:
            return None
        a = (sy0 * s11 - sy1 * s01) / det
        s = (s00 * sy1 - s01 * sy0) / det
        if s <= 0:
            return None
        sse = total_y2 - (a * sy0 + s * sy1)
        return (sse if sse > 0.0 else 0.0, k)

    step = max(1, n // 2000)
    best = (float("inf"), None)
    for k in range(5, n - 4, step):
        r = eval_k(k)
        if r is not None and r[0] < best[0]:
            best = r
    if best[1] is None:
        return None
    lo = max(5, best[1] - 2 * step)
    hi = min(n - 5, best[1] + 2 * step)
    for k in range(lo, hi + 1):
        r = eval_k(k)
        if r is not None and r[0] < best[0]:
            best = r
    return ta[best[1]] if best[1] is not None else None


def med3(xs):
    """3-point running median; kills isolated glitches, preserves a
    sustained level shift exactly (edges pass through unchanged)."""
    n = len(xs)
    if n < 3:
        return list(xs)
    out = [xs[0]]
    for i in range(1, n - 1):
        out.append(median([xs[i - 1], xs[i], xs[i + 1]]))
    out.append(xs[-1])
    return out


def despike_bins(ys, thresh=0.3):
    """Replace only a bin that deviates from BOTH neighbours by more
    than thresh (a lone glitch bin); a genuine 2-bin spike, a step
    edge, or a level block deviates from at most one neighbour and
    is kept.  Edge bins are replaced by their single neighbour when
    they deviate that far (a tail-burst bin at the very end)."""
    n = len(ys)
    if n < 3:
        return list(ys)
    out = list(ys)
    for i in range(1, n - 1):
        if (abs(ys[i] - ys[i - 1]) > thresh
                and abs(ys[i] - ys[i + 1]) > thresh):
            out[i] = median([ys[i - 1], ys[i], ys[i + 1]])
    if abs(ys[0] - ys[1]) > thresh:
        out[0] = ys[1]
    if abs(ys[-1] - ys[-2]) > thresh:
        out[-1] = ys[-2]
    return out


def refine_bump(ta, ya, a_raw, b_raw, base):
    """Tighten a bump's raw boundaries to the maximal run of readings
    above base + 0.2 (one dip allowed), inside [a_raw, b_raw).

    The binned fit's bin edges can overshoot a spike's true end, which
    drags the second-half median down and fails the sustained test.
    Returns (a, b) raw indices, or None when the run is too short.
    """
    lo = max(0, a_raw)
    hi = min(len(ya), b_raw)
    if hi - lo < 3:
        return None
    thr = base + 0.2
    best = (0, None)
    i = lo
    while i < hi:
        if ya[i] <= thr:
            i += 1
            continue
        j = i
        dips = 0
        last_above = i
        while j < hi:
            if ya[j] > thr:
                last_above = j
                dips = 0
            else:
                dips += 1
                if dips >= 2:
                    break
            j += 1
        run = (last_above + 1 - i, i, last_above + 1)
        if run[0] > best[0]:
            best = (run[0], run[1], run[2])
        i = last_above + 1
    if best[1] is None or best[0] < 3:
        return None
    return (best[1], best[2])


def raw_spike_scan(ta, ya):
    """Scan raw active readings for a genuine spike the 30-bin medians
    smear away (a 3-reading, few-day spike vanishes in bin medians).

    Returns (onset, a, b) for the strongest qualifying run, or None.
    A run must be at least 3 consecutive elevated readings over at
    least 2 days, clearly above the pre-window (noise-guarded), with a
    sustained second half and a recovery toward the earlier baseline
    (a flat operating-level block or a decaying restart transient
    fails one of those guards).
    """
    na = len(ta)
    best = None
    a = 6
    while a < na - 7:
        pre_lo = max(0, a - 15)
        pre = ya[pre_lo:a]
        if len(pre) < 6 or ta[a - 1] - ta[pre_lo] < 10.0:
            a += 1
            continue
        pmed = median(pre)
        if ya[a] <= pmed + 0.25 or ya[a + 1] <= pmed + 0.35:
            a += 1
            continue
        # extend while elevated; one dip allowed
        b = a
        dips = 0
        last_above = a
        while b < na:
            if ya[b] > pmed + 0.3:
                last_above = b
                dips = 0
            else:
                dips += 1
                if dips >= 2:
                    break
            b += 1
        b = last_above + 1
        while a > 0 and ya[a - 1] > pmed + 0.25:
            a -= 1
        if b - a >= 3 and ta[b - 1] - ta[a] >= 2.0:
            run = ya[a:b]
            bump = median(run)
            elev = bump - pmed
            # noise from successive differences: a recurring level
            # block inside the pre window would inflate an MAD-based
            # sigma, but barely moves the typical step between
            # neighbouring readings
            diffs = sorted(abs(ya[i + 1] - ya[i])
                           for i in range(pre_lo, a - 1))
            pnoise = (1.4826 * median(diffs) / math.sqrt(2.0)
                      if diffs else 0.0)
            post_lo = b
            post_hi = min(na, b + 15)
            post = ya[post_lo:post_hi]
            if (elev >= max(0.45, 3.5 * pnoise)
                    and len(post) >= 7
                    and ta[post_hi - 1] - ta[post_lo] >= 14.0):
                pmed_post = median(post)
                if abs(pmed_post - pmed) <= 0.4 * elev:
                    mid = (a + b) // 2
                    first_half = median(ya[a:mid])
                    second_half = median(ya[mid:b])
                    if (second_half - pmed
                            >= 0.4 * (first_half - pmed)):
                        if best is None or elev > best[0]:
                            onset = 0.5 * (ta[a - 1] + ta[a])
                            best = (elev, onset, a, b)
        a = b if b > a + 1 else a + 1
    if best is None:
        return None
    return (best[1], best[2], best[3])


def _rise_onset(ta, ya, va, span, binned_kink):
    """Onset of a rise: the median of the log-space hockey kink, the
    value-space hockey kink and the binned hockey kink.

    The value-space kink runs late for a convex (in value space) rise
    and the log-space kink can run early; the median of the three is
    closer to the true onset than their average on the public
    example's shape and on synthetic rises.
    """
    min_post_span = max(7.0, 0.1 * span)
    kinks = [best_hockey_raw(ta, ya, min_post_span),
             best_hockey_raw(ta, va, min_post_span),
             binned_kink]
    kinks = [k for k in kinks if k is not None]
    if not kinks:
        return binned_kink
    return median(kinks)


def _jump_refine_rise(ta, ya, o0, baseline, a2, s2, kink_t):
    """Refine a rise onset to the sharpest sustained jump near it.

    A two-stage rise (or a fast first stage) can pull the hockey kink
    far from the true onset, and a recurring level block just before
    the onset can pull it the other way.  The true departure is the
    sharpest sustained level jump that starts from near the baseline:
    compare medians of up to 4 readings either side of each split in
    [o0-12, o0+25]; take the largest jump >= 0.25 whose pre-jump level
    sits within 0.15 of the baseline and whose post level stays up.
    A jump only counts when it also disagrees with the fitted hockey
    line: either the pre-jump level lags the line by 0.15 (the kink
    was placed too early and the line has outrun the data) or the
    post-jump level leads the line by 0.30 (the kink was placed too
    late and the rise is already steep).  A recurring level block
    sitting on the fitted line fails both, so it cannot hijack the
    onset.  Returns the bracketing midpoint, or None.
    """
    if a2 is None or s2 is None or kink_t is None:
        return None
    n = len(ta)
    best = (0.25, None)
    for i in range(1, n):
        s = ta[i]
        if s < o0 - 12.0 or s > o0 + 25.0:
            continue
        before = [ya[j] for j in range(max(0, i - 4), i)
                  if s - ta[j] <= 5.0]
        after = [ya[j] for j in range(i, min(n, i + 4))
                 if ta[j] - s <= 5.0]
        if len(before) < 3 or len(after) < 3:
            continue
        bmed = median(before)
        amed = median(after)
        if bmed > baseline + 0.15:
            continue
        jump = amed - bmed
        if jump < 0.25:
            continue
        pred = a2 if s <= kink_t else a2 + s2 * (s - kink_t)
        if not (bmed <= pred - 0.15 or amed >= pred + 0.30):
            continue
        later = [ya[j] for j in range(n)
                 if s + 5.0 <= ta[j] <= s + 15.0]
        if later and median(later) < amed - 0.1:
            continue
        if jump > best[0]:
            best = (jump, 0.5 * (ta[i - 1] + ta[i]))
    return best[1]


def _correct_rise_onset(ta, ya, o0, slope, baseline):
    """Push a rise onset later when the fitted kink lands inside a
    flat pre-onset plateau (a recurring operating level): the kink
    fit reads the plateau as the rise's start, but the plateau's
    slope is far below the rise's fitted slope.  Scan forward from
    the kink for the first 12-day window whose slope reaches 60% of
    the fitted slope and whose level clears the baseline; that
    window's start is the real departure.  A genuine (even slow)
    rise passes the slope test at once, so it is left alone.
    """
    if slope is None or slope <= 0:
        return o0
    n = len(ta)
    # only a kink that already sits on an elevated level can be a
    # plateau read as the rise's start; a genuine slow or accelerating
    # rise starts at the baseline and must not be pushed later
    win = [ya[j] for j in range(n) if o0 <= ta[j] <= o0 + 8.0]
    if not win or median(win) <= baseline + 0.15:
        return o0
    i0 = None
    for i in range(n):
        if ta[i] >= o0:
            i0 = i
            break
    if i0 is None:
        return o0
    thr_slope = 0.6 * slope
    for i in range(i0, n):
        t_start = ta[i]
        if t_start - o0 > 20.0:
            break
        # a 12-day window with too few readings cannot estimate a
        # slope at all (a sampling gap at the onset); widen it until
        # it holds 4 readings rather than skipping the start outright
        span = 12.0
        win = [j for j in range(i, n) if ta[j] - t_start <= span]
        while len(win) < 4 and span < 30.0:
            span += 4.0
            win = [j for j in range(i, n) if ta[j] - t_start <= span]
        if len(win) < 4:
            continue
        xs = [ta[j] for j in win]
        ys = [ya[j] for j in win]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            continue
        sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        if sl >= thr_slope and my > baseline + 0.2:
            return t_start
    return o0


# ---------------------------------------------------------------- solve

def solve(t, v):
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    y = [math.log(vi) if vi > 0 else -690.0 for vi in v]
    floor = floor_mask(t, y)
    ta = [t[j] for j in range(n) if j not in floor]
    ya = [y[j] for j in range(n) if j not in floor]
    va = [v[j] for j in range(n) if j not in floor]
    na = len(ta)
    if na < 15:
        return ("insufficient_data", None)
    span = ta[-1] - ta[0]
    if span < 14.0:
        return ("insufficient_data", None)

    # ---- rule C: a clear upward departure only at the very end ----
    cut = int(na * 0.7)
    lbase = median(ya[:cut]) if cut > 0 else median(ya)
    k = 0
    while k < na and ya[na - 1 - k] > lbase + 0.35:
        k += 1
    if 2 <= k <= 5:
        first_tail = na - k
        pre_idx = first_tail - 1
        if pre_idx >= 0 and ya[pre_idx] <= lbase + 0.2:
            mid = 0.5 * (ta[pre_idx] + ta[first_tail])
            if ta[-1] - mid < 7.0:
                tail_level = median(ya[first_tail:])
                earlier_high = False
                for j in range(0, max(0, pre_idx - 2)):
                    if (ya[j] > tail_level - 0.2
                            and ya[j + 1] > tail_level - 0.2
                            and ya[j + 2] > tail_level - 0.2):
                        earlier_high = True
                        break
                tail_last = median(ya[first_tail + max(0, k - 2):])
                earlier_change = False
                if pre_idx >= 29:
                    early_base = median(ya[:15])
                    near = median(ya[max(0, pre_idx - 14):pre_idx + 1])
                    far = median(ya[pre_idx - 29:pre_idx - 14])
                    if (near - early_base >= 0.3
                            and far - early_base >= 0.3):
                        earlier_change = True
                if (not earlier_high and not earlier_change
                        and tail_last > tail_level - 0.3):
                    return ("insufficient_data", None)

    # ---- binned shape fits (on despiked bin values, so a single
    # glitch reading cannot fake a step or a spike) ----
    bins = make_bins(ta, ya)
    nb = len(bins)
    if nb < 5:
        return ("no_change", None)
    ts = [b[0] for b in bins]
    ys = despike_bins([b[1] for b in bins])
    ws = [b[2] for b in bins]
    sse0, m0 = _sse_const(ys, ws)

    # step (upward only): the split must leave a real pre-segment,
    # and each side must be tight around its own level, so a slow
    # operating-level wobble does not read as a step.
    min_pre_span = max(10.0, 0.2 * (ts[-1] - ts[0]))
    best1 = (float("inf"), None, None, None)
    for kk in range(2, nb - 1):
        if ts[kk] - ts[0] < min_pre_span:
            continue
        if ts[-1] - ts[kk] < 10.0:
            continue
        s1, m1 = _sse_const(ys[:kk], ws[:kk])
        s2, m2 = _sse_const(ys[kk:], ws[kk:])
        if s1 + s2 < best1[0]:
            best1 = (s1 + s2, kk, m1, m2)
    sse1, k1, mpre1, mpost1 = best1
    step_tight = False
    if k1 is not None and mpost1 - mpre1 >= 0.12 and sse1 < 0.85 * sse0:
        d = mpost1 - mpre1
        sig_pre = robust_sigma(ys[:k1], mpre1)
        sig_post = robust_sigma(ys[k1:], mpost1)
        step_tight = sig_pre <= 0.8 * d and sig_post <= 0.8 * d

    # rise (hockey)
    sse2, k2, a2, s2 = fit_hockey_bins(ts, ys, ws)

    # spike (constant, bump, constant)
    best3 = (float("inf"), None, None, None, None, None)
    for a_ in range(1, nb - 2):
        for b_ in range(a_ + 1, nb - 1):
            s1, m1 = _sse_const(ys[:a_], ws[:a_])
            s2b, m2 = _sse_const(ys[a_:b_], ws[a_:b_])
            s3, m3 = _sse_const(ys[b_:], ws[b_:])
            if s1 + s2b + s3 < best3[0]:
                best3 = (s1 + s2b + s3, a_, b_, m1, m2, m3)
    sse3, ka, kb, mp3, mm3, mq3 = best3

    def bic(sse, kpar):
        return na * math.log(max(sse, na * 0.0025) / na) + kpar * math.log(na)

    cands = [("no_change", bic(sse0, 1), None)]
    if step_tight:
        cands.append(("step", bic(sse1, 3), ("step", k1)))
    if k2 is not None:
        end_level = a2 + s2 * (ts[-1] - ts[k2])
        if end_level - a2 >= 0.25 and sse2 < 0.8 * sse0:
            cands.append(("rise", bic(sse2, 3), ("rise", k2)))
    spike_ok = False
    if (ka is not None and mm3 - mp3 >= 0.3
            and abs(mq3 - mp3) <= 0.4 * (mm3 - mp3)
            and sse3 < 0.9 * sse0):
        # the bump must stand clear of the bin-median noise measured
        # on the pre-bump segment (the post level may sit higher
        # after a partial recovery, which would inflate the noise)
        pre = ys[:ka]
        if len(pre) >= 5:
            pre_noise = robust_sigma(pre, median(pre))
        else:
            rest = [ys[i] for i in range(nb) if not (ka <= i < kb)]
            pre_noise = robust_sigma(rest, median(rest)) if rest else 0.0
        if mm3 - mp3 < max(0.3, 3.5 * pre_noise):
            spike_ok = False
        else:
            # tighten the bump's boundaries on the raw readings first:
            # bin edges can overshoot the spike's true end and drag
            # the second-half median down (a peaked spike then looks
            # like a decaying transient)
            rb = refine_bump(ta, ya, bins[ka][3], bins[kb - 1][4], mp3)
            if rb is not None:
                blo, bhi = rb
            else:
                blo, bhi = bins[ka][3], bins[kb - 1][4]
            dur = ta[bhi - 1] - ta[blo]
            cnt = bhi - blo
            if dur >= 2.0 and cnt >= 4:
                # sustained, not a decaying transient: second half of
                # the bump stays elevated relative to the first half
                mid_i = (blo + bhi) // 2
                if bhi - blo >= 4:
                    first_half = median(ya[blo:mid_i])
                    second_half = median(ya[mid_i:bhi])
                    if second_half - mp3 >= 0.5 * (first_half - mp3):
                        spike_ok = True
                else:
                    spike_ok = True
    if spike_ok:
        cands.append(("spike", bic(sse3, 4), ("spike", ka, kb)))
    cands.sort(key=lambda c: c[1])
    label, _bic, det = cands[0]
    if label == "no_change":
        # a short spike vanishes in 30-bin medians; scan the raw
        # readings for one before settling on no change
        scan = raw_spike_scan(ta, ya)
        if scan is not None:
            onset, _a, _b = scan
            return confirm("spike_recovery", onset, ta, ya)
        return ("no_change", None)

    # ---- onset refinement on raw active data ----
    # two-constant splits run on 3-median-smoothed log values, so an
    # isolated glitch inside the window cannot pull the split point
    yas = med3(ya)
    onset = None
    if det[0] == "step":
        tc = ts[k1]
        w = max(12.0, 0.2 * span)
        idx = [j for j in range(na) if abs(ta[j] - tc) <= w]
        if len(idx) >= 8:
            lo_i, hi_i = idx[0], idx[-1] + 1
            _sse, kk = best_two_const(ta, yas, lo_i, hi_i)
            if kk is not None:
                onset = 0.5 * (ta[kk - 1] + ta[kk])
        if onset is None:
            onset = tc
        # a step whose plateau keeps rising, and whose rise model is
        # competitive, is a rise rather than a step.  Measure the
        # post-segment rise as the median of its last three bins
        # minus the median of three bins past the transition (a finite
        # ramp, an overshoot or a glitch bin can sit right after the
        # jump and masquerade as the plateau's starting level; the
        # last bin is skipped because a tail burst lives there).
        post_idx = list(range(k1 + 1, nb - 1))
        if len(post_idx) >= 8:
            # skip two bins past the transition
            first3 = median([ys[i] for i in post_idx[2:5]])
            last3 = median([ys[i] for i in post_idx[-3:]])
            post_rise = last3 - first3
        elif len(post_idx) >= 6:
            first3 = median([ys[i] for i in post_idx[:3]])
            last3 = median([ys[i] for i in post_idx[-3:]])
            post_rise = last3 - first3
        else:
            post_rise = 0.0
        if post_rise >= 0.25:
            rise_bic = [c[1] for c in cands if c[0] == "rise"]
            if rise_bic and rise_bic[0] <= cands[0][1] + 15.0:
                return confirm("sustained_rise", onset, ta, ya)
        return confirm("step_stable", onset, ta, ya)
    if det[0] == "rise":
        onset = _rise_onset(ta, ya, va, span, ts[k2])
        pre = [ya[j] for j in range(na) if ta[j] < onset]
        baseline = median(pre) if pre else median(ya)
        jump = _jump_refine_rise(ta, ya, onset, baseline, a2, s2,
                                 ts[k2] if k2 is not None else None)
        if jump is not None:
            onset = jump
        else:
            onset = _correct_rise_onset(ta, ya, onset, s2, baseline)
        return confirm("sustained_rise", onset, ta, ya)
    if det[0] == "spike":
        # onset from the bump's leading edge: walk back from the peak
        # to where readings first clear half the peak height (two in a
        # row, so noise cannot trigger it).  A two-constant split is
        # pulled early by a recurring level block sitting just before
        # the spike, which the half-height rule ignores; the peak's
        # half height sits safely above such blocks.  The peak level
        # comes from the median of the three highest readings, so a
        # lone glitch sitting on the spike cannot inflate it.
        rb = refine_bump(ta, ya, bins[ka][3], bins[kb - 1][4], mp3)
        if rb is not None:
            a_r, b_r = rb
            top = sorted((ya[j] for j in range(a_r, b_r)), reverse=True)
            peak_level = median(top[:3])
            thr = mp3 + 0.35 * (peak_level - mp3)
            j = None
            for jj in range(a_r, b_r - 1):
                if ya[jj] > thr and ya[jj + 1] > thr:
                    j = jj
                    break
            if j is not None and j > 0:
                onset = 0.5 * (ta[j - 1] + ta[j])
        if onset is None:
            tc = ts[ka]
            w = max(12.0, 0.2 * span)
            idx = [j for j in range(na) if abs(ta[j] - tc) <= w]
            if len(idx) >= 7:
                lo_i, hi_i = idx[0], idx[-1] + 1
                _sse, kk = best_two_const(ta, yas, lo_i, hi_i)
                if kk is not None:
                    onset = 0.5 * (ta[kk - 1] + ta[kk])
            if onset is None:
                onset = tc
        return confirm("spike_recovery", onset, ta, ya)
    return ("no_change", None)


def confirm(label, onset, ta, ya):
    """A change counts only with enough readings on both sides."""
    na = len(ta)
    pre = [j for j in range(na) if ta[j] < onset]
    post = [j for j in range(na) if ta[j] >= onset]
    if len(pre) < 6 or len(post) < 7:
        return ("insufficient_data", None)
    if pre and ta[pre[-1]] - ta[pre[0]] < 8.0:
        return ("insufficient_data", None)
    if post and ta[post[-1]] - ta[post[0]] < 12.0:
        # a short, decaying tail is a restart transient, not a change
        if 2 <= len(post) <= 5:
            first_half = median(ya[post[0]:post[len(post) // 2]])
            second_half = median(ya[post[len(post) // 2]:])
            if second_half < first_half - 0.25:
                return ("no_change", None)
        return ("insufficient_data", None)
    return (label, onset)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(fn for fn in os.listdir(in_dir)
                       if fn.endswith(".in"))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                case = json.load(fh)
            t = [float(x) for x in case["timestamps"]]
            v = [float(x) for x in case["values"]]
            label, onset = solve(t, v)
            if onset is not None:
                onset = clamp(float(onset), t[0], t[-1])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
