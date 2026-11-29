#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series per input file
(MAKEFUN_INPUT_DIR/<id>.in, a JSON line with "timestamps" and "values")
and writes one JSON line per output file (MAKEFUN_OUTPUT_DIR/<id>.out)
with the keys "label" and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  For a change, onset_time is the estimated time the
baseline first departed; otherwise it is null.

Method, in outline:
  1. Split the series into components at large jumps between consecutive
     readings (in log amplitude).  A component whose level sits far below
     the active levels around it is an inactive "floor" segment, not the
     baseline; genuine baseline moves are gradual or single modest jumps.
  2. Drop floor readings, flag isolated glitches, then apply the brief's
     counting rules A (fewer than 15 active readings) and B (active span
     under 14 days) -> insufficient_data.
  3. Bin the active readings in time and look for a dominant level change
     (a split whose two sides differ clearly, or an abrupt transition).
     Classify the post-change shape: still rising -> sustained_rise,
     flat plateau -> step_stable, peak then recovery -> spike_recovery.
  4. Check the confirmation requirements (enough readings and span on
     both sides of the onset); an unconfirmed change, and a clear upward
     departure confined to the last few readings (rule C), are
     insufficient_data instead.
  5. Estimate the onset from the binned trajectory and refine it with the
     raw readings bracketing the departure.

Only the Python standard library is used.  The program is deterministic:
no randomness, no wall-clock or environment dependence, and every
decision is a pure function of the input file.
"""

import json
import math
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------- constants

# A jump between consecutive readings larger than this (in log amplitude,
# about 2.2x) splits the series into components.  Genuine baseline moves
# in the examples are gradual or single jumps below this; floor segments
# are separated from active readings by jumps above it.
SPLIT_JUMP = 0.8

# A component counts as floor when its level is below this fraction of a
# neighbouring active level (log gap of about 0.8, matching SPLIT_JUMP).
FLOOR_RATIO_LOG = 0.8

# A first component is only called floor on its opening jump alone when
# that jump is larger than this (about 5x); smaller opening jumps need
# corroboration (a later jump, or a short tail after them).
FIRST_JUMP_LOG = 1.6

# Counting rules from the brief.
MIN_ACTIVE = 15          # rule A: fewer active readings -> insufficient
MIN_SPAN_DAYS = 14.0     # rule B: active span under this -> insufficient
MIN_PRE_COUNT = 6        # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0      # ... spanning at least this many days
MIN_POST_COUNT = 7       # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0     # ... spanning at least this many days

# Change detection on the binned (log) trajectory.
CHANGE_LOG = 0.16        # a level shift this big is a significant change
CHANGE_LOG_ABRUPT = 0.12  # ... or this big when the transition is abrupt
ABRUPT_WIDTH_FRAC = 0.15  # abrupt = 10%-90% transition within this share
RISE_LATE_EARLY = 0.12   # post-change late level above early level: rise
STEP_FLAT_BAND = 0.15    # post-change late level within this of early: step
SPIKE_RECOVER_LOG = 0.30  # recovered level within this of pre-level: spike
SPIKE_PEAK_LOG = 0.15    # peak above the recovered level: a real peak
SPIKE_MIN_DAYS = 3.0     # a spike elevation must last at least this long
SPIKE_MIN_READINGS = 5   # ... and cover at least this many readings

# Glitches: an active reading this far (in log amplitude, about 3x) from
# its local median is ignored for level fitting but still counts as an
# active reading for rules A and B.
GLITCH_LOG = 1.1

# Rule C: a clear upward departure confined to the tail.
TAIL_MAX_READINGS = 5    # 2..5 elevated tail readings -> insufficient_data
TAIL_ELEV_LOG = 0.15     # ... clearly elevated means above baseline by this
TAIL_MAX_GAP_DAYS = 7.0  # ... and the departure is this recent

# Onset estimation.
ONSET_DEPART_LOG = 0.14  # trajectory above pre-level by this: departed
ONSET_HOLD_LOG = 0.10    # ... and stays above pre-level by this
# A rise's kink: the first bin whose local slope (log/day over +-2 bins)
# exceeds this for two bins running.  Below it the trajectory is flat
# or only drifting; above it the baseline is genuinely climbing.
SLOPE_ONSET_LOG = 0.013
# A post-change segment counts as still rising only when its fitted
# slope exceeds this; a step's plateau drifts far more slowly.
POST_SLOPE_RISE = 0.010

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


# ---------------------------------------------------------------- utilities

def median(xs):
    """Median of a non-empty sequence of numbers."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile(xs, q):
    """Linear-interpolated q-quantile of a non-empty sequence."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# ------------------------------------------------------- components & floor

def split_components(y):
    """Split log-values into components at jumps larger than SPLIT_JUMP.

    Returns a list of (start, end) index ranges, end exclusive.
    """
    comps = []
    start = 0
    for i in range(1, len(y)):
        if abs(y[i] - y[i - 1]) > SPLIT_JUMP:
            comps.append((start, i))
            start = i
    comps.append((start, len(y)))
    return comps


def classify_floor_components(t, y, comps):
    """Return the set of component indexes that are inactive floor.

    A component is floor when its level sits far below a neighbouring
    component's level.  The test needs corroboration so that a genuine
    pre-step baseline is never mistaken for floor: either the component
    is a dip between two much higher neighbours, or it opens the series
    with a very large jump, or another large jump follows it, or
    everything after it spans under 14 days (in which case the case is
    insufficient data either way -- a short tail cannot confirm a change).
    A trailing component is floor when it drops far below its predecessor.
    """
    m = len(comps)
    levels = []
    for (a, b) in comps:
        levels.append(median(y[a:b]))
    # Span of the components after index i, in days.
    suffix_span = [0.0] * (m + 1)
    for i in range(m - 1, -1, -1):
        a, b = comps[i]
        suffix_span[i] = t[comps[-1][1] - 1] - t[a]
    floor = set()
    for i in range(m):
        a, b = comps[i]
        if i + 1 < m:
            nxt = levels[i + 1] - levels[i] > FLOOR_RATIO_LOG
        else:
            nxt = False
        if i - 1 >= 0:
            prv = levels[i - 1] - levels[i] > FLOOR_RATIO_LOG
        else:
            prv = False
        if nxt and prv:
            floor.add(i)
            continue
        if nxt and i == 0:
            if levels[i + 1] - levels[i] > FIRST_JUMP_LOG:
                floor.add(i)
                continue
            # Another large upward jump follows this one: a chain of
            # rising low components is a drifting floor, not a rise.
            for j in range(i + 2, m):
                if levels[j] - levels[j - 1] > FLOOR_RATIO_LOG:
                    floor.add(i)
                    break
            else:
                # Everything after this component spans under 14 days:
                # no change after it could ever be confirmed.
                if suffix_span[i + 1] < MIN_SPAN_DAYS:
                    floor.add(i)
            continue
        if nxt and i > 0:
            # Low component whose only high neighbour follows it: floor
            # only when the tail after it is too short to confirm a
            # change (otherwise it may be a genuine pre-step baseline).
            if suffix_span[i + 1] < MIN_SPAN_DAYS:
                floor.add(i)
            continue
        if i + 1 == m and prv:
            # Trailing component far below its predecessor: floor.
            floor.add(i)
    return floor


def flag_glitches(t, y, active_idx):
    """Flag isolated active readings far from their local median.

    Returns a set of positions (into the active list) to ignore when
    fitting levels.  Flagged readings still count as active readings
    for rules A and B.
    """
    n = len(active_idx)
    bad = set()
    if n < 5:
        return bad
    for k in range(n):
        lo = max(0, k - 6)
        hi = min(n, k + 7)
        neigh = [y[active_idx[j]] for j in range(lo, hi) if j != k]
        if not neigh:
            continue
        med = median(neigh)
        if abs(y[active_idx[k]] - med) > GLITCH_LOG:
            bad.add(k)
    return bad


# ------------------------------------------------------------ binned trajectory

def binned_trajectory(t, y):
    """Bin readings in time; each bin holds the median log-value.

    Returns (centers, values, counts) over non-empty bins only.
    """
    n = len(t)
    if n == 0:
        return [], [], []
    nb = int(clamp(n // 2, 12, 60))
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    if span <= 0:
        return [t0], [median(y)], [n]
    width = span / nb
    bins = [[] for _ in range(nb)]
    for ti, yi in zip(t, y):
        j = int((ti - t0) / width)
        if j >= nb:
            j = nb - 1
        bins[j].append(yi)
    centers, values, counts = [], [], []
    for j, b in enumerate(bins):
        if b:
            centers.append(t0 + (j + 0.5) * width)
            values.append(median(b))
            counts.append(len(b))
    # Light smoothing: 3-point running median over the bin values.
    vals = list(values)
    for i in range(len(values)):
        lo = max(0, i - 1)
        hi = min(len(values), i + 2)
        vals[i] = median(values[lo:hi])
    return centers, vals, counts


def dominant_split(centers, values):
    """Split the binned trajectory into two halves by median level.

    Returns (k, pre_level, post_level, diff) with k the first post bin,
    or None when there are too few bins.
    """
    n = len(values)
    if n < 6:
        return None
    best = None
    for k in range(3, n - 2):
        pre = median(values[:k])
        post = median(values[k:])
        diff = abs(post - pre)
        if best is None or diff > best[3]:
            best = (k, pre, post, diff)
    return best


def transition_width(centers, values, pre, post):
    """Days for the trajectory to move from 10% to 90% of a level shift."""
    if post == pre:
        return 0.0
    lo_level = pre + 0.1 * (post - pre)
    hi_level = pre + 0.9 * (post - pre)
    t10 = None
    t90 = None
    for c, v in zip(centers, values):
        if t10 is None and ((post > pre and v >= lo_level)
                            or (post < pre and v <= lo_level)):
            t10 = c
        if t10 is not None and ((post > pre and v >= hi_level)
                                or (post < pre and v <= hi_level)):
            t90 = c
            break
    if t10 is None or t90 is None:
        return float("inf")
    return t90 - t10


# ------------------------------------------------------------------- rule C

def tail_rule_c(t_act, y_act, glitch_pos, baseline):
    """Rule C: clear upward departure confined to the very tail.

    t_act / y_act are the active readings (log values), glitch_pos the
    positions flagged as glitches.  Returns True when the case is
    insufficient_data under rule C.
    """
    n = len(t_act)
    if n < 2:
        return False
    # Walk back from the end over elevated, non-glitch readings.
    tail = []
    i = n - 1
    while i >= 0 and i not in glitch_pos:
        if y_act[i] > baseline + TAIL_ELEV_LOG:
            tail.append(i)
            i -= 1
        else:
            break
    tail.reverse()
    if len(tail) < 2:
        return False
    if len(tail) > TAIL_MAX_READINGS:
        # Six readings is the ambiguous zone the brief excludes; seven
        # or more with a short span is likewise unconfirmable.  Treat a
        # tail of 6+ that the main detector did not confirm as
        # insufficient data when it spans under 14 days.
        if t_act[tail[-1]] - t_act[tail[0]] < MIN_POST_SPAN:
            return True
        return False
    first_tail = tail[0]
    # Last pre-departure active timestamp (glitches count as timestamps).
    pre_idx = first_tail - 1
    while pre_idx >= 0 and pre_idx in glitch_pos:
        pre_idx -= 1
    if pre_idx < 0:
        return False
    mid = 0.5 * (t_act[pre_idx] + t_act[first_tail])
    if t_act[-1] - mid >= TAIL_MAX_GAP_DAYS:
        return False
    # A restart transient decays back toward the baseline inside the
    # tail; that is not a departure.
    if y_act[tail[-1]] < y_act[tail[0]] - 0.22:
        return False
    # A return to an earlier high regime is not a departure either: the
    # tail level matches a level the series already held for a while.
    tail_level = median([y_act[j] for j in tail])
    for j in range(0, first_tail - 4):
        window = y_act[j:j + 5]
        if len(window) >= 5 and abs(median(window) - tail_level) < 0.10:
            if t_act[j + 4] - t_act[j] >= 7.0:
                return False
    return True


def walk_onset(centers, values, t_fit, y_fit, pre_level):
    """Onset by level departure: first bin clearly above the pre-level
    whose predecessor still sat at the pre-level (so a brief early bump
    such as a restart transient cannot trigger it), refined with the raw
    readings bracketing the departure.  Best for abrupt changes (steps,
    spikes, ramps), where the level jumps.  Returns None when no bin
    departs."""
    width_days = ((centers[-1] - centers[0]) / max(1, len(centers) - 1)
                  if len(centers) > 1 else 0.0)
    hit = None
    # Start at the second bin: the first bin has no predecessor to show
    # the trajectory was at the pre-level just before it, so an early
    # bump (a restart transient in the opening readings) cannot pose as
    # the departure.  A genuine onset always has pre-change readings
    # before it (the brief requires at least 6 spanning 10 days).
    for j in range(1, len(values)):
        if values[j] <= pre_level + ONSET_DEPART_LOG:
            continue
        if values[j - 1] > pre_level + ONSET_HOLD_LOG:
            continue
        nxt = values[j:j + 3]
        if nxt and median(nxt) > pre_level + ONSET_HOLD_LOG:
            hit = j
            break
    if hit is None:
        return None
    est = centers[hit] - 0.5 * width_days
    below = None
    above = None
    for ti, yi in zip(t_fit, y_fit):
        if ti < est and yi < pre_level + 0.10:
            below = ti
        if ti >= est and yi > pre_level + 0.15 and above is None:
            above = ti
            break
    if below is not None and above is not None and above - below <= 12.0:
        return 0.5 * (below + above)
    return est


def bin_slope(centers, values, j, half=2):
    """Least-squares slope of the binned trajectory around bin j."""
    lo = max(0, j - half)
    hi = min(len(centers), j + half + 1)
    xs = centers[lo:hi]
    ys = values[lo:hi]
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((a - mx) ** 2 for a in xs)
    if den == 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / den


def slope_onset(centers, values, pre_level):
    """Onset by kink: first bin whose local slope turns clearly positive
    for two bins running while the level sits above the pre-level.  Best
    for gradual rises, where a level threshold would fire late (the early
    climb hovers near the threshold) or early (slow drift before the
    kink).  Returns None when no such kink exists."""
    width_days = ((centers[-1] - centers[0]) / max(1, len(centers) - 1)
                  if len(centers) > 1 else 0.0)
    for j in range(len(values) - 1):
        if values[j] <= pre_level + 0.05:
            continue
        if (bin_slope(centers, values, j) > SLOPE_ONSET_LOG
                and bin_slope(centers, values, j + 1) > SLOPE_ONSET_LOG):
            return centers[j] - 0.5 * width_days
    return None


def post_slope(centers, values, start_idx):
    """Fitted slope of the binned trajectory from bin start_idx on."""
    xs = centers[start_idx:]
    ys = values[start_idx:]
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((a - mx) ** 2 for a in xs)
    if den == 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / den


# ---------------------------------------------------------------- classification

def classify(t_in, v_in):
    """Classify one series; returns (label, onset_time or None)."""
    t = list(t_in)
    v = list(v_in)
    n = len(t)
    y = [math.log(max(vi, 1e-300)) for vi in v]

    comps = split_components(y)
    floor_comps = classify_floor_components(t, y, comps)
    in_floor = [False] * n
    for ci in floor_comps:
        a, b = comps[ci]
        for i in range(a, b):
            in_floor[i] = True

    # Active readings: everything that is not floor.  Glitches stay
    # active for the counting rules.
    active_idx = [i for i in range(n) if not in_floor[i]]
    if len(active_idx) < MIN_ACTIVE:
        return "insufficient_data", None
    t_first = t[active_idx[0]]
    t_last = t[active_idx[-1]]
    if t_last - t_first < MIN_SPAN_DAYS:
        return "insufficient_data", None

    y_act = [y[i] for i in active_idx]
    t_act = [t[i] for i in active_idx]
    glitch_pos = flag_glitches(t_act, y_act, list(range(len(t_act))))

    # Fit levels on active, non-glitch readings only.
    fit_idx = [k for k in range(len(t_act)) if k not in glitch_pos]
    t_fit = [t_act[k] for k in fit_idx]
    y_fit = [y_act[k] for k in fit_idx]
    if len(t_fit) < MIN_ACTIVE:
        t_fit, y_fit = t_act, y_act

    centers, values, counts = binned_trajectory(t_fit, y_fit)
    if len(values) < 6:
        return "no_change", None

    split = dominant_split(centers, values)
    if split is None:
        return "no_change", None
    k, pre_split, post_split, diff = split
    span = centers[-1] - centers[0]
    width = transition_width(centers, values, pre_split, post_split)
    abrupt = width < ABRUPT_WIDTH_FRAC * span if span > 0 else False
    significant = diff > CHANGE_LOG or (diff > CHANGE_LOG_ABRUPT and abrupt)

    baseline = median(values)
    if not significant or post_split <= pre_split:
        # No significant upward change: check rule C, else no change.
        early = median(values[:max(3, len(values) // 5)])
        base = early if early is not None else baseline
        if tail_rule_c(t_act, y_act, glitch_pos, base):
            return "insufficient_data", None
        return "no_change", None

    # A significant upward change exists.  First estimate its onset by
    # level departure (right for abrupt changes); the shape test below
    # then uses the post-onset segment, and a rise gets its onset
    # re-estimated by kink, which suits a gradual climb.
    onset_walk = walk_onset(centers, values, t_fit, y_fit, pre_split)
    if onset_walk is None:
        onset_walk = centers[k]
    onset = clamp(onset_walk, t[0], t[-1])

    # Describe the post-onset shape on the binned trajectory.
    post_idx = [j for j, c in enumerate(centers) if c >= onset]
    if not post_idx:
        post_idx = list(range(k, len(values)))
    first_post = post_idx[0]
    post_vals = values[first_post:]
    third = max(1, len(post_vals) // 3)
    post_early = median(post_vals[:third])
    post_late = median(post_vals[-third:])
    slope_post = post_slope(centers, values, first_post)

    if post_late - post_early > RISE_LATE_EARLY and slope_post > POST_SLOPE_RISE:
        label = "sustained_rise"
        kink = slope_onset(centers, values, pre_split)
        if kink is not None:
            onset = clamp(kink, t[0], t[-1])
    elif post_early - post_late > STEP_FLAT_BAND:
        # Falling after the change: a spike when the elevation was
        # sustained for days and the level comes back near the
        # pre-change level; otherwise a step that overshot and settled
        # on a new plateau.
        peak_times = [ti for ti, yi in zip(t_fit, y_fit)
                      if ti >= onset and yi > pre_split + SPIKE_PEAK_LOG]
        peak_readings = len(peak_times)
        peak_days = ((max(peak_times) - min(peak_times))
                     if peak_times else 0.0)
        sustained_peak = (peak_readings >= SPIKE_MIN_READINGS
                          and peak_days >= SPIKE_MIN_DAYS)
        if post_late - pre_split <= SPIKE_RECOVER_LOG:
            label = "spike_recovery"
        elif sustained_peak:
            label = "spike_recovery"
        else:
            label = "step_stable"
    else:
        label = "step_stable"

    # Confirmation requirements from the brief.
    pre_count = sum(1 for ti in t_act if ti < onset)
    post_count = sum(1 for ti in t_act if ti >= onset)
    pre_times = [ti for ti in t_act if ti < onset]
    post_times = [ti for ti in t_act if ti >= onset]
    pre_span = (pre_times[-1] - pre_times[0]) if len(pre_times) > 1 else 0.0
    post_span = (post_times[-1] - post_times[0]) if len(post_times) > 1 else 0.0
    if (pre_count < MIN_PRE_COUNT or pre_span < MIN_PRE_SPAN
            or post_count < MIN_POST_COUNT or post_span < MIN_POST_SPAN):
        return "insufficient_data", None

    if label == "spike_recovery":
        # The post-onset group must show both elevation and recovery.
        post_y = [yi for ti, yi in zip(t_fit, y_fit) if ti >= onset]
        if not post_y:
            return "insufficient_data", None
        late_y = [yi for ti, yi in zip(t_fit, y_fit)
                  if ti >= onset + 0.6 * (t[-1] - onset)]
        if late_y and median(late_y) - pre_split > SPIKE_RECOVER_LOG + 0.15:
            # Never came back down: not a spike after all.
            return "step_stable", onset

    return label, onset


# -------------------------------------------------------------------- driver

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    label, onset = classify(data["timestamps"], data["values"])
    out = {"label": label, "onset_time": onset}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main(argv):
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    in_files = sorted(in_dir.glob("*.in"))
    if not in_files and len(argv) > 1:
        # Also accept explicit input paths, for local testing.
        for arg in argv[1:]:
            p = Path(arg)
            process_file(p, out_dir / (p.stem + ".out"))
        return 0
    for in_path in in_files:
        process_file(in_path, out_dir / (in_path.stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
