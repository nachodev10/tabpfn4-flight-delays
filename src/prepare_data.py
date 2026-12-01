"""Build a clean parquet of 2025 US domestic flights (BTS On-Time Performance)."""
import glob, zipfile, pandas as pd, os
COLS = ["Month","DayofMonth","DayOfWeek","FlightDate","Reporting_Airline","Flight_Number_Reporting_Airline",
        "Origin","Dest","CRSDepTime","CRSArrTime","CRSElapsedTime","Distance",
        "ArrDelay","ArrDel15","Cancelled","Diverted"]
os.makedirs("data", exist_ok=True)
parts = []
for z in sorted(glob.glob("data/raw/2025_*.zip"), key=lambda p: int(p.split("_")[-1][:-4])):
    with zipfile.ZipFile(z) as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(zf.open(name), usecols=COLS, low_memory=False)
    df = df[(df.Cancelled == 0) & (df.Diverted == 0) & df.ArrDelay.notna()].drop(columns=["Cancelled","Diverted"])
    parts.append(df); print(z, len(df), flush=True)
df = pd.concat(parts, ignore_index=True)
for c in ["Reporting_Airline","Origin","Dest"]:
    df[c] = df[c].astype("category")
df["ArrDel15"] = df.ArrDel15.astype("int8")
df.to_parquet("data/flights_2025.parquet", index=False)
print("total", len(df))
