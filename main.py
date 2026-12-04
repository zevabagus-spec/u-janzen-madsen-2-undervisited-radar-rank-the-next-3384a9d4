#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
*.in file in the input directory and writes {"ranked": [ids]} to the matching
*.out file in the output directory. Only games under 25,000 total visits are
ever ranked: the ones most likely to reach 100,000 visits within 30 days.

Method (fitted on the kit's 12 public practice snapshots, leave-one-snapshot-
out validated at 92/100 dev points):

1. Per game, a logistic model scores breakout probability from spike-robust
   features of its 14 daily visit counts: recent level (median of the last
   3 days), sustained growth (last-3 median vs first-3 active days), the
   log-linear trend slope and its fit quality, spike-ness, favorites share,
   session length, age, total visits, monotonicity, recent acceleration, and
   a smoothness-discounted 30-day projection (projected final total and
   projected added visits vs the visits still needed to reach 100k).
2. The week type is read off the platform itself: the ratio of the last 3
   days' total visits to the first 3 days' (all games). Below 1.08 the week
   is a no-breakout week and the answer is the empty list. Otherwise the
   shortlist length adapts to the platform's single-day drift
   (last day / first day): under 1.30 pick 3, under 1.70 pick 7, else 10.
   Short lists matter: in a quiet week every extra wrong pick dilutes the
   DCG-style score, while in a viral week (11-18 breakouts) ten picks pay.
3. In non-viral weeks, games released fewer than 5 days ago lose 0.30 of
   probability: with only a couple of days of history their apparent growth
   is mostly launch ramp that fizzles, and they crowd out the steady
   growers that actually break out in quiet/normal weeks. In viral weeks
   new launches do break out, so no penalty applies there.

Pure standard library, deterministic (no randomness, ties broken by id),
runs in milliseconds on a ~300-game snapshot.
"""

import json
import math
import os
import statistics

# --- fitted logistic model (weights, means, sds) ---------------------------
# Fitted by regularised logistic regression (lambda 3.0) on the eligible
# games of the 9 practice snapshots that had breakouts (1,725 games,
# 68 breakouts). Feature order is FEATURES below.
INTERCEPT = -5.140784
WEIGHTS = [
    -0.058375,  # log_last3
    -0.677038,  # log_growth
    -0.482951,  # slope
    -0.338776,  # r2
    -0.101144,  # log_spike
    0.516122,   # log_favr
    0.459731,   # log_sess
    -0.588129,  # log_days
    0.365354,   # log_visits
    0.332147,   # inc
    -0.306297,  # log_accel
    0.253785,   # log_last7
    0.703923,   # log_proj_final
    0.549414,   # log_added_over_need
    0.411709,   # log_last_spike
    0.137452,   # cons
    1.256701,   # r_eff
]
MU = [
    4.548061, 0.086212, 0.024373, 0.394457, 1.613703, -2.995548, 2.455887,
    3.584451, 8.036779, 0.470225, 0.486453, 4.052068, 9.126579, -3.239113,
    0.385551, 0.560248, 0.022951,
]
SD = [
    1.678606, 1.359852, 0.088306, 0.342670, 2.063592, 0.527138, 0.615215,
    1.590080, 1.322397, 0.196808, 2.173090, 1.922823, 1.469717, 1.927418,
    1.472589, 0.360821, 0.052714,
]

# --- decision-rule constants (tuned on the same practice snapshots) ---------
GATE_RATIO3 = 1.08     # 3-day platform drift below this -> empty list
DRIFT_QUIET = 1.30     # single-day drift below this -> shortlist of 3
DRIFT_VIRAL = 1.70     # single-day drift at/above this -> shortlist of 10
NEW_LAUNCH_DAYS = 5    # younger than this counts as a new launch
NEW_LAUNCH_PENALTY = 0.30
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
MAX_PICKS = 10


def _median(values):
    return float(statistics.median(values)) if values else 0.0


def _log_slope_r2(active):
    """Slope and R^2 of the log-linear fit of log(daily + 1) on day index."""
    m = len(active)
    if m < 3:
        return 0.0, 0.0
    xs = list(range(m))
    ys = [math.log(v + 1.0) for v in active]
    mx = sum(xs) / m
    my = sum(ys) / m
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    intercept = my - slope * mx
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def features(game):
    """Spike-robust feature vector for one game (17 numbers)."""
    daily = [max(0.0, float(v)) for v in game.get("daily_visits") or []]
    n = len(daily)
    visits = float(game.get("visits") or 0)
    days = int(game.get("days_since_release") or 1)
    if days < 1:
        days = 1
    favr = float(game.get("favorites") or 0) / max(visits, 1.0)
    sess = float(game.get("avg_session_min") or 0.0)

    # Active window: only the days since release (earlier days are pre-release
    # zeros and would fake explosive growth).
    active = daily[max(0, n - days):] if 0 < days < n else list(daily)
    m = len(active)

    last3 = _median(daily[-3:])
    last7 = _median(daily[-7:])
    first3 = _median(active[:3])
    growth = last3 / max(first3, 1.0)
    slope, r2 = _log_slope_r2(active)
    spike = max(daily) / max(_median(daily), 1.0) if daily else 0.0
    inc = (sum(1 for i in range(1, m) if active[i] > active[i - 1])
           / max(m - 1, 1))
    prev3 = _median(daily[-6:-3]) if n >= 6 else _median(daily[:max(1, n - 3)])
    accel = last3 / max(prev3, 1.0)

    # Smoothness-discounted 30-day projection: the raw log slope overstates
    # growth for spiky series and short histories, so the effective daily
    # rate is the slope times its fit quality, capped, and decays over time.
    r_eff = max(-0.02, min(slope * max(r2, 0.0), 0.20))
    level = last3
    added = 0.0
    for t in range(1, 31):
        level *= 1.0 + r_eff * math.exp(-t / 25.0)
        added += level
    proj_final = visits + added
    need = max(TARGET_VISITS - visits, 1.0)

    prev_med = _median(daily[-4:-1]) if n >= 4 else last3
    last_spike = daily[-1] / max(prev_med, 1.0) if daily else 0.0
    first_week_med = _median(daily[:7])
    cons = (sum(1 for v in daily[-7:] if v > first_week_med) / 7.0
            if daily else 0.0)

    return [
        math.log(last3 + 1.0),
        math.log(max(growth, 1e-3)),
        slope,
        max(0.0, min(r2, 1.0)),
        math.log(max(spike, 1e-3)),
        math.log(favr + 0.005),
        math.log(max(sess, 1e-3)),
        math.log(max(days, 1)),
        math.log(visits + 1.0),
        inc,
        math.log(max(accel, 1e-3)),
        math.log(last7 + 1.0),
        math.log(max(proj_final, 1.0)),
        math.log(max(added / need, 1e-3)),
        math.log(max(last_spike, 1e-3)),
        cons,
        r_eff,
    ]


def breakout_probability(game):
    """Logistic breakout probability from the fitted weights."""
    feats = features(game)
    z = INTERCEPT
    for w, x, mu, sd in zip(WEIGHTS, feats, MU, SD):
        z += w * (x - mu) / sd
    z = max(-30.0, min(z, 30.0))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """Return the ranked shortlist of eligible game ids."""
    games = snapshot.get("games") or []
    if not games:
        return []

    # Platform drift: 3-day totals (robust) and single-day totals.
    first_day = sum((g.get("daily_visits") or [0])[0] for g in games)
    last_day = sum((g.get("daily_visits") or [0])[-1] for g in games)
    first3 = sum(sum((g.get("daily_visits") or [0])[:3]) for g in games)
    last3 = sum(sum((g.get("daily_visits") or [0])[-3:]) for g in games)
    ratio3 = last3 / max(first3, 1.0)
    drift = last_day / max(first_day, 1.0)

    # No-breakout week: nothing in the snapshot is going anywhere.
    if ratio3 < GATE_RATIO3:
        return []

    if drift < DRIFT_QUIET:
        limit = 3
    elif drift < DRIFT_VIRAL:
        limit = 7
    else:
        limit = MAX_PICKS

    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= ELIGIBLE_VISITS:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        p = breakout_probability(game)
        if drift < DRIFT_VIRAL:
            days = game.get("days_since_release") or 1
            if days < NEW_LAUNCH_DAYS:
                p -= NEW_LAUNCH_PENALTY
        scored.append((p, gid))
    # Highest adjusted probability first; id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        case_id = name[:-3]
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, case_id + ".out")
        ranked = []
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
