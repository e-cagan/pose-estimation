#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, pickle, numpy as np, torch, torch.nn as nn, random
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import Counter

# ---------------- Dataset ----------------
class SkelDS(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path,'rb') as f:
            self.samples = pickle.load(f)
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        kp = s["keypoint"][0]              # (T,17,3)
        T,V,C = kp.shape
        x = kp.transpose(2,1,0).reshape(C*V, T).astype(np.float32)  # (51,T)
        y = int(s["label"])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

def class_counts(pkl_path, num_classes):
    with open(pkl_path,'rb') as f: data = pickle.load(f)
    cnt = Counter(int(s["label"]) for s in data)
    return [cnt.get(i,0) for i in range(num_classes)]

# ---------------- Model ----------------
class PoseTCN(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch,128,3,padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv1d(128,128,3,padding=2,dilation=2), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv1d(128,256,3,padding=4,dilation=4), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.head = nn.Linear(256, num_classes)
    def forward(self, x):  # (B,51,T)
        h = self.net(x).mean(dim=-1)
        return self.head(h)

# ---------------- Train/Eval ----------------
def run_epoch(model, loader, crit, opt=None, device="cpu"):
    model.train(bool(opt))
    total=0; ok=0; loss_sum=0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = crit(logits, yb)
        if opt:
            opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += float(loss.item()) * xb.size(0)
        ok += int((logits.argmax(1) == yb).sum().item())
        total += xb.size(0)
    return loss_sum/max(1,total), 100.0*ok/max(1,total)

def make_sampler_weights(labels, num_classes):
    cnt = Counter(labels)
    # class freq -> per-class weight = 1/freq (sıfırsa koru)
    w_per_class = {c: 1.0/max(1, cnt.get(c,0)) for c in range(num_classes)}
    return [w_per_class[int(y)] for y in labels]

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--classes", required=True)  # "standing,walking"
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # dengeleme kontrolleri
    ap.add_argument("--sampler", choices=["balanced","none"], default="balanced")
    ap.add_argument("--loss-weights", choices=["auto","none"], default="auto")
    args = ap.parse_args()

    # seed/cihaz
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    dev = torch.device(args.device)
    class_names = [s.strip() for s in args.classes.split(",") if s.strip()]
    K = len(class_names)
    print(f"[info] device={dev} | classes={class_names} (K={K})")

    # dataloaders
    tr_ds, va_ds = SkelDS(args.train), SkelDS(args.val)

    if args.sampler == "balanced":
        with open(args.train,'rb') as f: tr_list = pickle.load(f)
        y_train = [int(s["label"]) for s in tr_list]
        sample_weights = make_sampler_weights(y_train, K)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, drop_last=False)
        print(f"[sampler] balanced on train (N={len(y_train)})")
    else:
        train_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    val_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    # model/opt/loss
    model = PoseTCN(in_ch=51, num_classes=K).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.loss_weights == "auto":
        counts = class_counts(args.train, K)
        N = sum(counts)
        w = [N/(K*max(c,1)) for c in counts]  # az olan sınıfa büyük ağırlık
        weight = torch.tensor(w, dtype=torch.float32, device=dev)
        crit = nn.CrossEntropyLoss(weight=weight)
        print(f"[weights] train counts={counts} → CE weights={w}")
    else:
        crit = nn.CrossEntropyLoss()

    # train loop
    best = -1.0
    for ep in range(1, args.epochs+1):
        tr_loss, tr_acc = run_epoch(model, train_loader, crit, opt, dev)
        va_loss, va_acc = run_epoch(model, val_loader, crit, None, dev)
        print(f"[epoch {ep:02d}] train loss {tr_loss:.4f} acc {tr_acc:.1f}% | val loss {va_loss:.4f} acc {va_acc:.1f}%")
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "in_ch": 51}, args.out)
            print(f"[save] best ckpt → {args.out} (val acc {va_acc:.1f}%)")
    print(f"[done] best val acc: {best:.1f}% | ckpt: {args.out}")

if __name__ == "__main__":
    main()
