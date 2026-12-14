"""Optimistic check: train on a held-in calibration file, test on its minival tail (same run), chosen settings."""
import glob, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
src = (Path(__file__).resolve().parent / "drift.py").read_text()
ns = {"__file__": str(Path(__file__).resolve().parent / "drift.py")}
exec(src[: src.index("blocks = {}")], ns); exec(src[src.index("def feats"): src.index("# --- settings")], ns)
S = json.loads((ROOT / "drift_results.json").read_text())["settings"]
out = []
for f in sorted(glob.glob(str(ns["D"] / "sub-HumanPitt-held-in-calib" / "*.nwb"))):
    g = f.replace("held-in-calib", "held-in-minival").replace("_ecephys", "_ecephys")
    stem = re.search(r"ses-\w+", f)[0]; gm = glob.glob(str(ns["D"] / "sub-HumanPitt-held-in-minival" / f"*{stem}*.nwb"))
    if not gm: continue
    c, v, m = ns["load"](f); c2, v2, m2 = ns["load"](gm[0])
    X = ns["feats"](c, S["tau_bins"], S["lags"], S["step"]); X2 = ns["feats"](c2, S["tau_bins"], S["lags"], S["step"])
    out.append(ns["r2"](v2[m2], ns["Dec"]().fit(X, v, S["alpha"]).predict(X2[m2])))
print("same-run tail R2: mean", round(float(np.mean(out)), 3), "n", len(out), np.round(out, 2))
json.dump({"same_run_tail": out}, open(ROOT / "same_run.json", "w"))
