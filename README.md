# Brain Implants Go Stale Overnight. Twenty Seconds Helps.

Implanted brain-computer interfaces turn neural activity into movement, but their decoders degrade as the recorded signals change, and users spend time recalibrating. This repo measures that drift on public human intracortical data, and tests the cheapest ways to recover.

**Paper:** [`paper/main.pdf`](paper/main.pdf) · Write-up: [achalalabs.com/research/implant-drift](https://www.achalalabs.com/research/implant-drift)

## Results

FALCON H1 (DANDI 000954): one participant, 176 channels, 7 degrees of freedom of attempted arm and hand movement, 27 runs over 39 days. Causal linear decoder, settings fixed on day one.

| Finding | Number |
|---|---|
| Evaluation protocol dominates | Same run R² **0.65**; another run the same day about **0.22**; later days median below zero |
| A stale decoder is useless | Trained on all earlier days, used unchanged: mean R² **0.00** over 12 later days |
| Re-centering on 20 s of unlabeled activity | Mean R² **0.18**, better on **12 of 12** days |
| A new decoder on the same 20 s, with labels | Mean R² **0.04** |
| Old decoder + 20 labeled seconds + re-centering | Mean R² **0.21** |

The cheapest step, no labels at all, recovers most of what can be recovered.

## Reproduce

Data: the public portions of FALCON H1 on DANDI (held-in calibration, minival, held-out calibration). The benchmark's private evaluation data are not used.

```bash
pip install dandi h5py numpy scikit-learn matplotlib
mkdir -p data && cd data && dandi download DANDI:000954 && cd ..   # or fetch the files listed in assets.txt
python code/run.py && python code/same_run.py && python code/drift.py && python code/figures.py
```

Results land in `results/*.json`; every number in the paper comes from them.

## Limits

One participant and a linear decoder. The direction of the findings is clear; how far they generalize to other people and stronger decoders is open.
