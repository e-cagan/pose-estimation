#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, pickle, numpy as np, torch, torch.nn as nn

class PoseTCN(nn.Module):
    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv1d(128, 128, 3, padding=2, dilation=2), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv1d(128, 256, 3, padding=4, dilation=4), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.head = nn.Linear(256, num_classes)
    def forward(self, x):  # x: (B, C*V, T)
        h = self.net(x).mean(dim=-1)
        return self.head(h)

def load_ckpt(path: str, num_classes: int, device: torch.device) -> nn.Module:
    ck = torch.load(path, map_location=device)
    in_ch = ck.get("in_ch", 51)
    m = PoseTCN(in_ch, num_classes).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m

def fix_length_center(x_51_T: np.ndarray, target_T: int) -> np.ndarray:
    C51, T = x_51_T.shape
    if T == target_T: return x_51_T
    if T > target_T:
        s = (T - target_T)//2
        return x_51_T[:, s:s+target_T]
    pad = np.repeat(x_51_T[:, -1:], target_T - T, axis=1)
    return np.concatenate([x_51_T, pad], axis=1)

def fix_length_uniform(x_51_T: np.ndarray, target_T: int) -> np.ndarray:
    C51, T = x_51_T.shape
    if T == target_T: return x_51_T
    idx = np.linspace(0, T-1, num=target_T)
    i0 = np.floor(idx).astype(int); i1 = np.minimum(i0+1, T-1)
    a = (idx - i0)[None,:]
    return (1-a)*x_51_T[:, i0] + a*x_51_T[:, i1]

def eval_with_threshold(data, model, device, classes, thr_standing=0.5, fix_T=0, fix_mode="center"):
    assert len(classes)==2, "threshold only implemented for 2 classes"
    idx_stand = classes.index("standing")
    K=len(classes)
    cm=np.zeros((K,K),dtype=int)
    correct=0; total=0
    with torch.no_grad():
        for s in data:
            kp=s["keypoint"][0]  # (T,17,3)
            T,V,C=kp.shape
            x=kp.transpose(2,1,0).reshape(C*V, T)
            if fix_T>0:
                x = fix_length_center(x, fix_T) if fix_mode=="center" else fix_length_uniform(x, fix_T)
            xt=torch.from_numpy(x[None,...].astype(np.float32)).to(device)
            logits=model(xt); prob=torch.softmax(logits,dim=1)[0].cpu().numpy()
            p_stand = prob[idx_stand]
            pred = idx_stand if p_stand >= thr_standing else 1-idx_stand
            y=int(s["label"])
            cm[y,pred]+=1; correct += int(pred==y); total += 1
    # metrics
    prec=[]; rec=[]
    for i in range(K):
        tp=cm[i,i]; fn=cm[i,:].sum()-tp; fp=cm[:,i].sum()-tp
        prec.append(tp/(tp+fp+1e-9)); rec.append(tp/(tp+fn+1e-9))
    macro_f1 = np.mean([2*p*r/(p+r+1e-9) for p,r in zip(prec,rec)])
    acc = correct/max(1,total)
    return acc, cm, prec, rec, macro_f1

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--classes", required=True)  # "standing,walking"
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fix-T", type=int, default=0)
    ap.add_argument("--fix-mode", choices=["center","uniform"], default="center")
    ap.add_argument("--thr-standing", type=float, default=0.5, help="P(standing) threshold")
    ap.add_argument("--tune-threshold", action="store_true", help="grid search 0.2..0.8 macro-F1")
    args=ap.parse_args()

    classes=tuple(s.strip() for s in args.classes.split(",") if s.strip())
    assert set(classes)=={"standing","walking"}, "Bu tuner 2 sınıf (standing,walking) için yazıldı"
    dev=torch.device(args.device)

    with open(args.pkl,"rb") as f: data=pickle.load(f)
    model=load_ckpt(args.ckpt, num_classes=len(classes), device=dev)

    if args.tune_threshold:
        best=(None,-1.0,None,None,None)
        for t in np.linspace(0.2,0.8,25):
            acc,cm,prec,rec,macro_f1 = eval_with_threshold(
                data, model, dev, list(classes), thr_standing=float(t),
                fix_T=args.fix_T, fix_mode=args.fix_mode)
            if macro_f1>best[1]:
                best=(t,macro_f1,acc,cm,(prec,rec))
        t,macro_f1,acc,cm,(prec,rec)=best
        print(f"[tune] best thr_standing={t:.3f} | macro-F1={macro_f1:.3f} | ACC={acc*100:.2f}%")
        print("Confusion (rows=true, cols=pred):\n", cm)
        for i,n in enumerate(classes):
            print(f"{n:>9s}: prec {prec[i]:.2f} | rec {rec[i]:.2f}")
    else:
        acc,cm,prec,rec,macro_f1 = eval_with_threshold(
            data, model, dev, list(classes), thr_standing=args.thr_standing,
            fix_T=args.fix_T, fix_mode=args.fix_mode)
        print(f"ACC: {acc*100:.2f}% | macro-F1={macro_f1:.3f} | thr_standing={args.thr_standing:.3f}")
        print("Confusion (rows=true, cols=pred):\n", cm)
        for i,n in enumerate(classes):
            print(f"{n:>9s}: prec {prec[i]:.2f} | rec {rec[i]:.2f}")

if __name__=="__main__":
    main()
