"""Make the scaling plot and the 'where do extra rows help' table from results/."""
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import sys; sys.path.insert(0, "src")
from run_experiment import load

runs = pd.read_csv("results/runs.csv").drop_duplicates(["model","task","n_train"], keep="last")
clf = runs[runs.task == "clf"].sort_values("n_train")
names = {"v4": "TabPFN-4", "v3.5": "TabPFN-3.5", "xgb": "XGBoost (tuned defaults)"}
style = {"v4": ("#d62728","o"), "v3.5": ("#1f77b4","s"), "xgb": ("#7f7f7f","^")}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for m, g in clf.groupby("model"):
    c, mk = style[m]
    ax[0].plot(g.n_train, g.roc_auc, marker=mk, color=c, label=names[m], lw=2)
    ax[1].plot(g.n_train, g.total_s, marker=mk, color=c, label=names[m], lw=2)
for a in ax: a.set_xscale("log"); a.set_xlabel("training rows"); a.grid(alpha=.3); a.legend()
ax[0].set_ylabel("ROC AUC (20k held-out flights)"); ax[0].set_title("Will this flight arrive 15+ min late?")
ax[1].set_ylabel("wall-clock seconds (fit + predict)"); ax[1].set_yscale("log"); ax[1].set_title("Runtime")
plt.tight_layout(); plt.savefig("results/scaling.png", dpi=150)

# Where do the extra rows help? AUC by how often the test flight's route appears in a 100k sample
pool, test = load()
r100 = (pool.Origin.iloc[:100_000].astype(str) + "-" + pool.Dest.iloc[:100_000].astype(str)).value_counts()
route = test.Origin.astype(str) + "-" + test.Dest.astype(str)
seen = route.map(r100).fillna(0)
bins = pd.cut(seen, [-1, 0, 5, 20, 1e9], labels=["0 (never seen)", "1-5", "6-20", ">20"])
y = test.ArrDel15.values
rows = []
for f in sorted(glob.glob("results/pred_*_clf_*.npy")):
    _, m, _, n = f[:-4].split("_"); p = np.load(f)
    for b in bins.cat.categories:
        k = (bins == b).values
        rows.append(dict(model=m, n_train=int(n), bucket=b, n_test=int(k.sum()), auc=roc_auc_score(y[k], p[k])))
t = pd.DataFrame(rows).pivot_table(index=["model","n_train"], columns="bucket", values="auc").round(3)
t.to_csv("results/auc_by_route_rarity.csv"); print(t)
print(bins.value_counts())
