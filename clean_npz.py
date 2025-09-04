import os, glob, json, shutil
import numpy as np
from pathlib import Path

SRC = "data/processed/clips"
DST = "data/processed/clips_clean"
thr = 0.004
lo = thr * 0.90
hi = thr * 1.10

os.makedirs(DST, exist_ok=True)
kept = dict(standing=0, walking=0); dropped = 0

for f in glob.glob(f"{SRC}/*.npz"):
    z = np.load(f, allow_pickle=True)
    meta = json.loads(z["meta"].item())
    labname = meta["label_name"]
    spd = float(meta.get("avg_speed", 0))
    keep = (labname=="standing" and spd<=lo) or (labname=="walking" and spd>=hi)
    if keep:
        shutil.copy2(f, f"{DST}/{Path(f).name}")
        kept[labname]+=1
    else:
        dropped+=1

print("kept:", kept, "| dropped:", dropped)
