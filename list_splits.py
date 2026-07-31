"""List every split in the cached raw files — run from your project directory."""
import glob
import os

import pandas as pd

found = False
for path in sorted(glob.glob(os.path.join("data", "raw", "*.csv"))):
    df = pd.read_csv(path)
    if "splitFactor" not in df:
        continue
    sp = df[df["splitFactor"] != 1.0]
    if len(sp):
        found = True
        ticker = os.path.splitext(os.path.basename(path))[0]
        for _, r in sp.iterrows():
            print(f"{ticker:<6} {str(r['date'])[:10]}  factor {r['splitFactor']}")

if not found:
    print("No splits found in the cached panel.")
