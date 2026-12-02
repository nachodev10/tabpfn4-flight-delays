"""Fetch a prediction whose client wait timed out (id from results/client.log) and log it like run_experiment.py.

Usage: python src/recover_prediction.py <id> <model> <n_train> <submit_utc_iso>
total_s is approximate: from the estimated submit time to when the result was fetched.
"""
import sys, os, json, time, platform, numpy as np, pandas as pd
sys.path.insert(0, "src")
from run_experiment import load, N_TEST
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
import tabpfn_client
from tabpfn_client.service_wrapper import InferenceClient

pid, model, n_train, submit = sys.argv[1], sys.argv[2], int(sys.argv[3]), pd.Timestamp(sys.argv[4])
tabpfn_client.init()
r = InferenceClient.wait_for_predict(pid)
done = pd.Timestamp.utcnow()
print("timings", r.timings, "metadata keys", list(r.metadata)[:10])
y = np.asarray(r.y_pred)
p = y[:, 1] if y.ndim == 2 else y
_, test = load()
yte = test["ArrDel15"].values
assert len(p) == len(yte) == N_TEST
res = dict(roc_auc=roc_auc_score(yte, p), log_loss=log_loss(yte, p), accuracy=accuracy_score(yte, p > 0.5))
np.save(f"results/pred_{model}_clf_{n_train}.npy", p)
srv = sum(v for v in (r.timings or {}).values() if isinstance(v, (int, float)))
total = (done - submit).total_seconds()
row = dict(model=model, task="clf", n_train=n_train, n_test=N_TEST, fit_s=np.nan, predict_s=np.nan,
           total_s=round(total, 1),
           hardware=f"Prior Labs API (cloud GPU), client: {os.cpu_count()} vCPU {platform.machine()}; total_s approx (recovered after client timeout)",
           ts=done.isoformat(), **{k: round(float(v), 5) for k, v in res.items()})
print(json.dumps(row, default=str), "server_timings_sum", srv)
pd.DataFrame([row]).to_csv("results/runs.csv", mode="a", header=False, index=False)
