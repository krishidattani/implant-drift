import json
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "drift_results.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
B = R["blocks"]; M = np.array(R["matrix"]); Mr = np.array(R["matrix_renorm"])
t = [datetime.fromisoformat(b["t"]) for b in B]
gap = np.array([[abs((t[j] - t[i]).total_seconds()) / 86400 for j in range(len(t))] for i in range(len(t))])
bins = [("same day", 0, 0.5), ("1–7 d", 0.5, 7.5), ("8–20 d", 7.5, 20.5), ("21–39 d", 20.5, 40)]
summ = {}
for name, lo, hi in bins:
    sel = (gap > lo if lo else gap >= 0) & (gap <= hi) & ~np.isnan(M)
    if lo == 0: sel &= gap < 0.5
    summ[name] = {"n": int(sel.sum()), "plain": float(np.nanmedian(M[sel])), "renorm": float(np.nanmedian(Mr[sel]))}
print("pairwise median R2 by gap", json.dumps(summ, indent=0))
days = sorted(int(d) for d in R["pooled_history"])
c = R["causal_renorm"]; L = R["labeled_recal"]
def ser(dct): return [dct[str(d)] if str(d) in dct else dct[d] for d in days]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
a = ax[0]
a.axhline(0, color="#999", lw=0.6)
a.plot(days, ser(c["center/0"]), "o-", color="#b03a2e", ms=3, label="old decoder, as is")
a.plot(days, ser(c["center/20"]), "o-", color="#1f4e99", ms=3, label="old, re-centered (20 s, no labels)")
a.plot(days, ser(L["20"]["new_only"]), "s--", color="#c0841a", ms=3, label="new decoder (20 s labeled)")
a.plot(days, ser(L["20"]["old+new_centered"]), "^-", color="#2e7d4f", ms=3, label="old + 20 s labeled, re-centered")
a.axvline(22, color="#ccc", lw=0.6, ls=":"); a.text(22.5, 0.36, "held-out days →", fontsize=7, color="#777")
a.set_xlabel("days since first session"); a.set_ylabel("R² (7-DoF velocity)"); a.set_ylim(-0.42, 0.4)
a = ax[1]
secs = [0, 5, 10, 20]
mean = lambda d: float(np.mean(list(d.values())))
a.plot(secs, [mean(c[f"center/{s}"]) for s in secs], "o-", color="#1f4e99", label="re-center only (no labels)")
a.plot([5, 10, 20], [mean(L[str(s)]["old+new_centered"]) for s in (5, 10, 20)], "^-", color="#2e7d4f", label="old + new labeled, re-centered")
a.plot([5, 10, 20], [mean(L[str(s)]["new_only"]) for s in (5, 10, 20)], "s--", color="#c0841a", label="new labeled only")
a.axhline(0, color="#999", lw=0.6)
a.set_xlabel("seconds of new-session data used"); a.set_ylabel("mean R² over 12 later days"); a.set_xticks(secs)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(ROOT / "paper" / "fig_drift.pdf")
json.dump(summ, open(ROOT / "gap_summary.json", "w"), indent=1)
same = R["same_day"]; hi = [v for d, v in same.items() if int(d) <= 19]; ho = [v for d, v in same.items() if int(d) > 19]
print("same-day other run: held-in mean", round(np.mean(hi), 3), "held-out mean", round(np.mean(ho), 3))
for k in ("center/0", "center/20", "center+scale/20"): print(k, round(mean(c[k]), 3), "positive days", sum(v > 0 for v in c[k].values()))
for s in ("5", "10", "20"): print(s, {k: (round(mean(v), 3), sum(x > 0 for x in v.values())) for k, v in L[s].items()})
print("held-out vs held-in split center/20:", round(np.mean([v for d, v in c["center/20"].items() if int(d) > 19]), 3), round(np.mean([v for d, v in c["center/20"].items() if int(d) <= 19]), 3))
print("blocks", len(B), "held-in", sum(b["set"] == "held-in" for b in B), "secs per block", [round(b["bins"] * 0.02) for b in B])
