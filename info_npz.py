import glob, json, numpy as np, collections

files = glob.glob('data/processed/clips/*.npz')
cnt = collections.Counter()
speeds = {'standing': [], 'walking': []}

for f in files:
    z = np.load(f, allow_pickle=True)
    meta = json.loads(z['meta'].item())
    labname = meta.get('label_name','?')
    cnt[labname]+=1
    speeds[labname].append(meta.get('avg_speed',0))

print("Class counts:", cnt)
for k,v in speeds.items():
    if v: print(k, "mean:", np.mean(v), "p50:", np.percentile(v,50), "p90:", np.percentile(v,90))
