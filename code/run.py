"""Decoder drift and cheap recalibration on a human intracortical BCI (FALCON H1, DANDI 000954).

Public portions only: held-in calibration + minival (days 0-19) and held-out calibration
(days 25-39). The benchmark's private held-out evaluation data are not used.

Decoder: causal linear filter (ridge regression) from 176-channel spike counts in 20 ms bins,
with 10 bins (200 ms) of history, to 7-DoF arm velocity. Metric: variance-weighted R^2 over the
7 dimensions, on bins flagged by the dataset's eval_mask.

F1 same-day     held-in days: train on that day's calibration, test on that day's minival
F2 stale        train on day 0 only; test on every later day (held-in minival / held-out test)
F3 recalibrate  each held-out day: test = its second recording block (fixed); calibration
                budget = first 0..3 trials of its first block (~16 s each). Strategies:
                  new-only     ridge on the new trials alone
                  old+new      ridge on all held-in days plus the new trials
                  old+renorm   old decoder, features re-standardized with the new day's
                               neural statistics only (no movement labels at all)
                  old          old decoder unchanged
"""
import glob
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LAGS = 10
BIN = 0.02
ALPHAS = [1, 10, 100, 1000, 10000]


def load(f):
    h = h5py.File(f, "r")
    vel = h["acquisition/OpenLoopKinematicsVelocity/data"][()].astype(np.float32)
    t0 = float(h["acquisition/OpenLoopKinematicsVelocity/starting_time"][()])
    n = len(vel)
    idx = h["units/spike_times_index"][()]
    st = h["units/spike_times"][()]
    counts = np.zeros((n, len(idx)), np.float32)
    lo = 0
    for u, hi in enumerate(idx):
        b = np.floor((st[lo:hi] - t0) / BIN).astype(int)
        b = b[(b >= 0) & (b < n)]
        np.add.at(counts[:, u], b, 1)
        lo = hi
    mask = h["acquisition/eval_mask/data"][()].astype(bool)
    trial = h["acquisition/TrialNum/data"][()]
    return counts, vel, mask, trial


def lagged(c):
    out = np.zeros((len(c), c.shape[1] * LAGS), np.float32)
    for k in range(LAGS):
        out[k:, k * c.shape[1]:(k + 1) * c.shape[1]] = c[: len(c) - k]
    return out


def day_of(f):
    m = re.search(r"ses-(\d{4})(\d{2})(\d{2})T(\d{4})", f)
    return (date(int(m[1]), int(m[2]), int(m[3])) - date(1925, 1, 1)).days, m[4]


blocks = defaultdict(list)          # (split, day) -> list of (time, X, Y, mask, trial)
for split in ["held-in-calib", "held-in-minival", "held-out-calib"]:
    for f in sorted(glob.glob(str(DATA / f"sub-HumanPitt-{split}" / "*.nwb"))):
        d, hhmm = day_of(f)
        c, v, m, tr = load(f)
        blocks[(split, d)].append((hhmm, lagged(c), v, m, tr))
for k in blocks:
    blocks[k].sort(key=lambda x: x[0])
HELD_IN = sorted({d for s, d in blocks if s == "held-in-calib"})
HELD_OUT = sorted({d for s, d in blocks if s == "held-out-calib"})
print("held-in days", HELD_IN, "held-out days", HELD_OUT)


def cat(bs, masked=False):
    X = np.vstack([b[1] for b in bs]); Y = np.vstack([b[2] for b in bs])
    if masked:
        M = np.concatenate([b[3] for b in bs]); return X[M], Y[M]
    return X, Y


class Dec:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, Y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-3
        self.m = Ridge(alpha=self.alpha).fit((X - self.mu) / self.sd, Y)
        return self

    def predict(self, X, mu=None, sd=None):
        mu = self.mu if mu is None else mu
        sd = self.sd if sd is None else sd
        return self.m.predict((X - mu) / sd)


def r2(Y, P):
    return float(r2_score(Y, P, multioutput="variance_weighted"))


# choose alpha once: train day-0 calibration, validate on day-0 minival
Xtr, Ytr = cat(blocks[("held-in-calib", HELD_IN[0])])
Xva, Yva = cat(blocks[("held-in-minival", HELD_IN[0])], masked=True)
scores = {a: r2(Yva, Dec(a).fit(Xtr, Ytr).predict(Xva)) for a in ALPHAS}
ALPHA = max(scores, key=scores.get)
print("alpha scores", {a: round(s, 3) for a, s in scores.items()}, "->", ALPHA)

R = {"alpha": ALPHA, "alpha_scores": scores, "held_in_days": HELD_IN, "held_out_days": HELD_OUT,
     "F1": {}, "F2": {}, "F3": {}}

# F1 same-day
for d in HELD_IN:
    dec = Dec(ALPHA).fit(*cat(blocks[("held-in-calib", d)]))
    Xt, Yt = cat(blocks[("held-in-minival", d)], masked=True)
    R["F1"][d] = r2(Yt, dec.predict(Xt))
print("F1", {d: round(v, 3) for d, v in R["F1"].items()})


def heldout_split(d):
    b1, b2 = blocks[("held-out-calib", d)][0], blocks[("held-out-calib", d)][1]
    return b1, b2


# F2 stale: day-0 decoder applied to every later day
dec0 = Dec(ALPHA).fit(*cat(blocks[("held-in-calib", HELD_IN[0])]))
for d in HELD_IN[1:]:
    Xt, Yt = cat(blocks[("held-in-minival", d)], masked=True)
    R["F2"][d] = r2(Yt, dec0.predict(Xt))
for d in HELD_OUT:
    _, b2 = heldout_split(d)
    Xt, Yt = b2[1][b2[3]], b2[2][b2[3]]
    R["F2"][d] = r2(Yt, dec0.predict(Xt))
print("F2", {d: round(v, 3) for d, v in R["F2"].items()})

# Hyperparameters for F3, chosen ONLY on held-in days by simulating the same procedure:
# "new" = first k trials of held-in day d's calibration; "old" = the other held-in days;
# validate on day d's minival. Grid: ridge alpha for new-only; (alpha, weight on new samples) for old+new.
WEIGHTS = [1, 10, 100]
ALPHA_GRID = [1, 10, 100, 1000, 10000, 100000]


def first_trials(bs, k):
    b = bs[0]
    trials = list(dict.fromkeys(b[4].tolist()))
    sel = np.isin(b[4], trials[:k])
    return b[1][sel], b[2][sel]


def fit_w(X, Y, w, alpha, n_new):
    sw = np.ones(len(X)); sw[len(X) - n_new:] = w
    d = Dec(alpha); d.mu, d.sd = X.mean(0), X.std(0) + 1e-3
    d.m = Ridge(alpha=alpha).fit((X - d.mu) / d.sd, Y, sample_weight=sw)
    return d


HP = {}
for k in (1, 2, 3):
    sc_new = defaultdict(list); sc_on = defaultdict(list)
    for d in HELD_IN[1:]:
        Xn, Yn = first_trials(blocks[("held-in-calib", d)], k)
        Xv, Yv = cat(blocks[("held-in-minival", d)], masked=True)
        Xo, Yo = cat([b for e in HELD_IN if e != d for b in blocks[("held-in-calib", e)]])
        for a_ in ALPHA_GRID:
            sc_new[a_].append(r2(Yv, Dec(a_).fit(Xn, Yn).predict(Xv)))
            for w in WEIGHTS:
                sc_on[(a_, w)].append(r2(Yv, fit_w(np.vstack([Xo, Xn]), np.vstack([Yo, Yn]), w, a_, len(Xn)).predict(Xv)))
    HP[k] = {"new_only_alpha": max(sc_new, key=lambda a_: np.mean(sc_new[a_])),
             "old_new": max(sc_on, key=lambda z: np.mean(sc_on[z]))}
    print("HP", k, HP[k], flush=True)
R["HP"] = {k: {"new_only_alpha": v["new_only_alpha"], "old_new_alpha": v["old_new"][0], "old_new_weight": v["old_new"][1]} for k, v in HP.items()}

# F3 recalibration on held-out days
Xold, Yold = cat([b for d in HELD_IN for s in ("held-in-calib", "held-in-minival") for b in blocks[(s, d)]])
dec_old = Dec(ALPHA).fit(Xold, Yold)
for d in HELD_OUT:
    b1, b2 = heldout_split(d)
    Xt, Yt = b2[1][b2[3]], b2[2][b2[3]]
    trials = list(dict.fromkeys(b1[4].tolist()))
    out = {"old": r2(Yt, dec_old.predict(Xt))}
    out["old+renorm"] = r2(Yt, dec_old.predict(Xt, mu=b1[1].mean(0), sd=b1[1].std(0) + 1e-3))
    for k in (1, 2, 3):
        sel = np.isin(b1[4], trials[:k])
        Xn, Yn = b1[1][sel], b1[2][sel]
        out[f"new_only_{k}"] = r2(Yt, Dec(HP[k]["new_only_alpha"]).fit(Xn, Yn).predict(Xt))
        a_, w = HP[k]["old_new"]
        out[f"old+new_{k}"] = r2(Yt, fit_w(np.vstack([Xold, Xn]), np.vstack([Yold, Yn]), w, a_, len(Xn)).predict(Xt))
        out[f"seconds_{k}"] = float(sel.sum() * BIN)
    # reference: a decoder trained on ALL of this day's first block (the most new data available)
    R["F3"][d] = out
    print("F3 day", d, {k: round(v, 3) for k, v in out.items() if not k.startswith("seconds")}, flush=True)

(ROOT / "results.json").write_text(json.dumps(R, indent=1, default=float))
print("wrote results.json")
