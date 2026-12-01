"""One TabPFN (or baseline) run on the 2025 US flights data.

Usage: python src/run_experiment.py --model v4 --task clf --n-train 100000
Results are appended to results/runs.csv.
"""
import argparse, time, os, json, platform, logging, numpy as np, pandas as pd
os.makedirs("results", exist_ok=True)
logging.basicConfig(filename="results/client.log", level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, mean_squared_error, mean_absolute_error

FEATURES = ["Month","DayofMonth","DayOfWeek","Reporting_Airline","Flight_Number_Reporting_Airline",
            "Origin","Dest","CRSDepTime","CRSArrTime","CRSElapsedTime","Distance"]
CAT = ["Reporting_Airline","Origin","Dest"]
N_TEST, SEED = 20_000, 42

def load():
    df = pd.read_parquet("data/flights_2025.parquet")
    for c in CAT:
        df[c] = df[c].cat.codes.astype("int32")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df))
    test = df.iloc[perm[:N_TEST]]
    pool = df.iloc[perm[N_TEST:]]          # training pool, shuffled once; samples are prefixes -> nested
    return pool, test

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)          # v4 | v3.5 | xgb
    ap.add_argument("--task", default="clf")            # clf | reg
    ap.add_argument("--n-train", type=int, default=0)   # 0 = full pool
    a = ap.parse_args()
    pool, test = load()
    tr = pool if a.n_train == 0 else pool.iloc[:a.n_train]
    y_col = "ArrDel15" if a.task == "clf" else "ArrDelay"
    Xtr, ytr, Xte, yte = tr[FEATURES], tr[y_col].values, test[FEATURES], test[y_col].values
    if a.task == "reg":   # clip extreme delays so RMSE isn't dominated by a few 1000-minute outliers
        ytr = np.clip(ytr, -60, 300); yte_c = np.clip(yte, -60, 300)
    cat_idx = [FEATURES.index(c) for c in CAT]
    t0 = time.time()
    if a.model == "xgb":
        import xgboost as xgb
        M = xgb.XGBClassifier if a.task == "clf" else xgb.XGBRegressor
        m = M(n_estimators=600, learning_rate=0.08, max_depth=9, tree_method="hist", n_jobs=os.cpu_count())
        m.fit(Xtr, ytr)
    else:
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor
        M = TabPFNClassifier if a.task == "clf" else TabPFNRegressor
        m = M(model_path=f"{a.model}_default", categorical_features_indices=cat_idx)
        m.fit(Xtr, ytr)
    t_fit = time.time() - t0
    t1 = time.time()
    if a.task == "clf":
        p = m.predict_proba(Xte)[:, 1]
        t_pred = time.time() - t1
        res = dict(roc_auc=roc_auc_score(yte, p), log_loss=log_loss(yte, p), accuracy=accuracy_score(yte, p > 0.5))
        np.save(f"results/pred_{a.model}_{a.task}_{len(tr)}.npy", p)
    else:
        p = m.predict(Xte)
        t_pred = time.time() - t1
        res = dict(rmse=float(np.sqrt(mean_squared_error(yte_c, p))), mae=float(mean_absolute_error(yte_c, p)))
        np.save(f"results/pred_{a.model}_{a.task}_{len(tr)}.npy", p)
    row = dict(model=a.model, task=a.task, n_train=len(tr), n_test=len(test), fit_s=round(t_fit,1),
               predict_s=round(t_pred,1), total_s=round(t_fit+t_pred,1),
               hardware=("Prior Labs API (cloud GPU), client: " if a.model != "xgb" else "local: ") + f"{os.cpu_count()} vCPU {platform.machine()}",
               ts=pd.Timestamp.utcnow().isoformat(), **{k: round(float(v),5) for k,v in res.items()})
    print(json.dumps(row))
    os.makedirs("results", exist_ok=True)
    f = "results/runs.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)

if __name__ == "__main__":
    main()
