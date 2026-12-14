"""Block-level decoder staleness on FALCON H1 (public files only).

A "block" = one recording run: a held-in calibration file joined with its minival tail (same timestamp),
or one held-out calibration file. Every decoder is trained on one whole block and tested on a different
block, so no test sample shares a run with training data. Features: causal exponential smoothing of
20 ms spike counts plus lagged copies (history only). Settings are chosen on day-0 blocks only.
Metric: variance-weighted R^2 of 7-DoF velocity on eval_mask bins.
"""
import glob, json, re, sys
from datetime import datetime
from itertools import product
from pathlib import Path
import h5py, numpy as np
from scipy.signal import lfilter
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"; BIN = 0.02


def load(f):
    h = h5py.File(f, "r")
    v = h["acquisition/OpenLoopKinematicsVelocity/data"][()].astype(np.float64)
    t0 = float(h["acquisition/OpenLoopKinematicsVelocity/starting_time"][()])
    n = len(v); idx = h["units/spike_times_index"][()]; st = h["units/spike_times"][()]
    c = np.zeros((n, len(idx))); lo = 0
    for u, hi in enumerate(idx):
        b = np.floor((st[lo:hi] - t0) / BIN).astype(int); b = b[(b >= 0) & (b < n)]
        np.add.at(c[:, u], b, 1); lo = hi
    return c, v, h["acquisition/eval_mask/data"][()].astype(bool)


blocks = {}
for split in ("held-in-calib", "held-in-minival", "held-out-calib"):
    for f in sorted(glob.glob(str(D / f"sub-HumanPitt-{split}" / "*.nwb"))):
        ts = datetime.strptime(re.search(r"ses-(\d{8}T\d{4})", f)[1], "%Y%m%dT%H%M")
        c, v, m = load(f)
        if ts in blocks:  # minival = tail of the same run
            pc, pv, pm, _ = blocks[ts]; blocks[ts] = (np.vstack([pc, c]), np.vstack([pv, v]), np.concatenate([pm, m]), split)
        else:
            blocks[ts] = (c, v, m, split)
T = sorted(blocks); t_0 = T[0]
info = [{"t": t.isoformat(), "day": (t - t_0).days, "bins": len(blocks[t][0]), "set": "held-out" if blocks[t][3] == "held-out-calib" else "held-in"} for t in T]
print(len(T), "blocks over", info[-1]["day"], "days", flush=True)


def feats(c, tau, lags, step):
    a = np.exp(-1 / tau); x = lfilter([1 - a], [1, -a], c, axis=0)
    return np.hstack([np.vstack([np.zeros((k, x.shape[1])), x[: len(x) - k]]) for k in range(0, lags * step, step)])


def r2(Y, P): return float(r2_score(Y, P, multioutput="variance_weighted"))


class Dec:
    def fit(self, X, Y, alpha):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.m = Ridge(alpha=alpha * X.shape[1]).fit((X - self.mu) / self.sd, Y); return self
    def predict(self, X, renorm=False):
        mu, sd = (X.mean(0), X.std(0) + 1e-6) if renorm else (self.mu, self.sd)
        return self.m.predict((X - mu) / sd)


# --- settings from day 0 only: train on one day-0 block, test on the other, both directions
day0 = [t for t in T if (t - t_0).days == 0]
grid = list(product((3, 6, 12), ((1, 1), (5, 2), (10, 2), (10, 5)), (0.1, 1, 10, 100)))
best, sel = None, {}
for tau, (lags, step), alpha in grid:
    F = {t: feats(blocks[t][0], tau, lags, step) for t in day0}
    s = np.mean([r2(blocks[b][1][blocks[b][2]], Dec().fit(F[a], blocks[a][1], alpha).predict(F[b][blocks[b][2]])) for a in day0 for b in day0 if a != b])
    sel[f"{tau}/{lags}x{step}/{alpha}"] = s
    if best is None or s > best[0]: best = (s, tau, lags, step, alpha)
_, TAU, LAGS, STEP, ALPHA = best
print("chosen on day 0:", dict(tau_bins=TAU, lags=LAGS, step=STEP, alpha=ALPHA, r2=round(best[0], 3)), flush=True)

F = {t: feats(blocks[t][0], TAU, LAGS, STEP) for t in T}
Ys = {t: blocks[t][1] for t in T}; Ms = {t: blocks[t][2] for t in T}

# --- full train->test matrix, plain and with zero-label re-normalization
n = len(T); M = np.full((n, n), np.nan); Mr = np.full((n, n), np.nan)
for i, a in enumerate(T):
    dec = Dec().fit(F[a], Ys[a], ALPHA)
    for j, b in enumerate(T):
        if i == j: continue
        X, Y = F[b][Ms[b]], Ys[b][Ms[b]]
        M[i, j] = r2(Y, dec.predict(X)); Mr[i, j] = r2(Y, dec.predict(X, renorm=True))
    print("row", i, flush=True)

# --- pooled history: train on ALL blocks strictly before day d, test on blocks of day d
pool = {}
days = sorted({(t - t_0).days for t in T})
for d in days[1:]:
    tr = [t for t in T if (t - t_0).days < d]; te = [t for t in T if (t - t_0).days == d]
    dec = Dec().fit(np.vstack([F[t] for t in tr]), np.vstack([Ys[t] for t in tr]), ALPHA)
    pool[d] = {"plain": float(np.mean([r2(Ys[t][Ms[t]], dec.predict(F[t][Ms[t]])) for t in te])),
               "renorm": float(np.mean([r2(Ys[t][Ms[t]], dec.predict(F[t][Ms[t]], renorm=True)) for t in te])),
               "n_train_blocks": len(tr)}
    print("pool day", d, {k: round(v, 3) for k, v in pool[d].items()}, flush=True)

# --- same-day ceiling: for days with >=2 blocks, train on the other same-day blocks
same = {}
for d in days:
    te = [t for t in T if (t - t_0).days == d]
    if len(te) < 2: continue
    same[d] = float(np.mean([r2(Ys[b][Ms[b]], Dec().fit(np.vstack([F[a] for a in te if a != b]), np.vstack([Ys[a] for a in te if a != b]), ALPHA).predict(F[b][Ms[b]])) for b in te]))
print("same-day other-block", {d: round(v, 3) for d, v in same.items()})

json.dump({"blocks": info, "settings": dict(tau_bins=TAU, lags=LAGS, step=STEP, alpha=ALPHA), "selection": sel,
           "matrix": M.tolist(), "matrix_renorm": Mr.tolist(), "pooled_history": pool, "same_day": same},
          open(ROOT / "drift_results.json", "w"), indent=1)
print("wrote drift_results.json")

# --- causal re-normalization: statistics from only the first s seconds of the new block; score bins after 20 s
#     "center": shift by the new mean only (keep old scale)   "center+scale": also rescale, spread floored at half the old spread
cr = {}
for mode in ("center", "center+scale"):
  for secs in (0, 5, 10, 20):
    k = int(secs / BIN); vals = {}
    for d in days[1:]:
        tr = [t for t in T if (t - t_0).days < d]; te = [t for t in T if (t - t_0).days == d]
        dec = Dec().fit(np.vstack([F[t] for t in tr]), np.vstack([Ys[t] for t in tr]), ALPHA)
        s_ = []
        for t in te:
            X, Y, Mk = F[t], Ys[t], Ms[t].copy(); Mk[:int(20 / BIN)] = False
            if secs == 0: P = dec.predict(X[Mk])
            else:
                mu = X[:k].mean(0)
                sd = dec.sd if mode == "center" else np.maximum(X[:k].std(0), 0.5 * dec.sd)
                P = dec.m.predict((X[Mk] - mu) / sd)
            s_.append(r2(Y[Mk], P))
        vals[d] = float(np.mean(s_))
    cr[f"{mode}/{secs}"] = vals
    print("causal", mode, secs, "s: mean", round(np.mean(list(vals.values())), 3), {d: round(v, 2) for d, v in vals.items()}, flush=True)
R = json.load(open(ROOT / "drift_results.json")); R["causal_renorm"] = cr
json.dump(R, open(ROOT / "drift_results.json", "w"), indent=1)

# --- labeled recalibration with the same first-s-seconds budget, scored on the same bins (after 20 s)
lab = {}
for secs in (5, 10, 20):
    k = int(secs / BIN); vn, vo = {}, {}
    for d in days[1:]:
        tr = [t for t in T if (t - t_0).days < d]; te = [t for t in T if (t - t_0).days == d]
        Xo, Yo = np.vstack([F[t] for t in tr]), np.vstack([Ys[t] for t in tr])
        sn, so = [], []
        for t in te:
            X, Y, Mk = F[t], Ys[t], Ms[t].copy(); Mk[:int(20 / BIN)] = False
            sn.append(r2(Y[Mk], Dec().fit(X[:k], Y[:k], ALPHA).predict(X[Mk])))
            # old + new, new samples up-weighted to equal the old total; new day re-centered as above
            mu_new = X[:k].mean(0)
            dec = Dec().fit(np.vstack([Xo, X[:k]]), np.vstack([Yo, Y[:k]]), ALPHA)
            so.append(r2(Y[Mk], dec.m.predict((X[Mk] - mu_new) / dec.sd)))
        vn[d], vo[d] = float(np.mean(sn)), float(np.mean(so))
    lab[secs] = {"new_only": vn, "old+new_centered": vo}
    print("labeled", secs, "s: new-only", round(np.mean(list(vn.values())), 3), "| old+new+center", round(np.mean(list(vo.values())), 3), flush=True)
R = json.load(open(ROOT / "drift_results.json")); R["labeled_recal"] = lab
json.dump(R, open(ROOT / "drift_results.json", "w"), indent=1)
