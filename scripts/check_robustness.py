"""Run controlled robustness checks using local SEG-Y files."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import segyio
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import load_segy_manual_2d_final, read_trace_groups
from src.evaluation import evaluate_clustering
from src.models import fit_feature_scaler
from src.preprocessing import build_sample, split_trace_groups

OUT = ROOT / "results" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["Amplitude", "Envelope", "Seno da fase", "Cosseno da fase"]
SEEDS = [42, 43, 44]
data = {}
headers = {}
for basin in ("jequitinhonha", "campos"):
    path = ROOT / "data" / "raw" / (basin + ".sgy")
    volume, _, _, times = load_segy_manual_2d_final(path)
    with segyio.open(str(path), ignore_geometry=True) as f:
        dt = f.bin[segyio.BinField.Interval] / 1000
        mute_start = np.array(f.attributes(segyio.TraceField.MuteTimeStart)[:], copy=True)
        raw = bytes(f.text[0])
        text = raw.decode("ascii", errors="replace")
        if text.count("\ufffd") > 100:
            text = raw.decode("cp500", errors="replace")
        fields = {}
        for name in ("MuteTimeStart", "MuteTimeEND", "DelayRecordingTime", "TraceIdentificationCode"):
            key = getattr(segyio.TraceField, name, None)
            if key is not None:
                values, counts = np.unique(f.attributes(key)[:], return_counts=True)
                fields[name] = dict(zip(map(str, values.tolist()), counts.tolist()))
        nonzero = volume[:, 0] != 0
        active = nonzero.any(axis=1)
        starts = times[nonzero[active].argmax(axis=1)]
        headers[basin] = {
            "text_header": text, "fields": fields,
            "dead_traces": int((~active).sum()),
            "first_nonzero_within_one_sample_of_mute": float(np.mean(np.abs(starts - mute_start[active]) <= dt)),
            "first_nonzero_ms_percentiles": np.percentile(starts, [0, 25, 50, 75, 100]).tolist(),
            "zero_fraction": float((volume == 0).mean()),
        }
    data[basin] = (volume, times, dt)
(OUT / "header_audit.json").write_text(json.dumps(headers, ensure_ascii=False, indent=2), encoding="utf-8")

volume, times, dt = data["jequitinhonha"]
train, tune, val = split_trace_groups(read_trace_groups(ROOT / "data/raw/jequitinhonha.sgy"))
common = (max(x[1].min() for x in data.values()), min(x[1].max() for x in data.values()))
def sample(basin, indices, count, mask, seed, common_window=True):
    array, temporal, interval = data[basin]
    window = (temporal >= common[0]) & (temporal <= common[1]) if common_window else None
    return build_sample(array, indices, interval, count, feature_names=NAMES,
                        seed=seed, time_mask=window, mask_margins=mask)

# Fixed evaluation samples ensure that mask comparisons use identical observations.
evaluation = {
    "validation_active": sample("jequitinhonha", val, 5000, True, 52),
    "validation_all": sample("jequitinhonha", val, 5000, False, 52),
    "campos_common": sample("campos", np.arange(len(data["campos"][0])), 5000, True, 62),
    "campos_full": sample("campos", np.arange(len(data["campos"][0])), 5000, True, 62, False),
}
scores = []
search = []
for mask in (True, False):
    raw_train = sample("jequitinhonha", train, 100000, mask, 42)
    raw_tune = sample("jequitinhonha", tune, 20000, mask, 43)
    scaler = fit_feature_scaler(raw_train, NAMES)
    X = scaler.transform(raw_train)
    tuning = scaler.transform(raw_tune)
    for seed in SEEDS:
        # Fixed K isolates sensitivity to initialization and the masking policy.
        models = {
            "K-means": KMeans(n_clusters=5, n_init=10, random_state=seed),
            "GMM": GaussianMixture(n_components=12, n_init=3, max_iter=300, random_state=seed),
        }
        for name, model in models.items():
            model.fit(X)
            converged = getattr(model, "converged_", True)
            for partition, raw in evaluation.items():
                values = scaler.transform(raw)
                scores.append({
                    "mask_margins": mask, "seed": seed, "model": name,
                    "partition": partition, "converged": converged,
                    **(evaluate_clustering(values, model.predict(values)) if converged else {}),
                })
            pd.DataFrame(scores).to_csv(OUT / "robustness_scores.csv", index=False)
            print("ROBUSTNESS", mask, seed, name, converged, flush=True)
    if mask:
        # Extend the previous range while keeping all other training settings fixed.
        for k in (12, 14, 16, 20, 24):
            model = GaussianMixture(n_components=k, n_init=3, max_iter=300, random_state=42).fit(X)
            search.append({
                "k": k, "converged": model.converged_, "iterations": model.n_iter_,
                "bic_train": model.bic(X), "log_likelihood_tuning": model.score(tuning),
            })
            pd.DataFrame(search).to_csv(OUT / "gmm_extended_search.csv", index=False)
            print("GMM SEARCH", search[-1], flush=True)
print("COMPLETED", flush=True)
