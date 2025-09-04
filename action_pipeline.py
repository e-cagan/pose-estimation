#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
action_pipeline.py — Human-centric Action MVP (2 sınıf veya 3 sınıf)

YOLO-pose + tracker → kişi başına iskelet serisi → T uzunluklu klip (NPZ, heuristik label)
İsteğe bağlı overlay: heur (hız) veya model (PoseTCN)
(opsiyonel) NPZ → MMAction2 skeleton train/val .pkl (T sabitleme destekli)

Örnekler:
  # 2 sınıf + MODEL overlay (sadece overlay; veri de toplar)
  python action_pipeline.py --source data/raw/videos/street_0001.mp4 \
    --classes standing,walking \
    --model-ckpt checkpoints/pose_tcn_sw.pth \
    --overlay-source model \
    --decision-thr-standing 0.60 \
    --imgsz 640 --T 32 --stride 8 --smooth-window 5 \
    --save-overlay-video

  # Heuristik etiketle klip topla (uzak kişi yürüyüşünü görmek için eşik küçük)
  python action_pipeline.py --source data/raw/videos/street_0001.mp4 \
    --classes standing,walking \
    --speed-metric box --thr-walking 0.004 \
    --imgsz 480 --T 32 --stride 8 \
    --save-overlay-video

  # Toplanan NPZ'lerden PKL üret (T sabitle)
  python action_pipeline.py --build-pkl \
    --npz-dir data/processed/clips_clean \
    --pkl-dir data/processed/mmaction_skeleton/annotations \
    --val-ratio 0.2 \
    --fix-T 32 --fix-mode center
"""

import os
import cv2
import json
import math
import glob
import pickle
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, Deque, Tuple, Optional
from collections import defaultdict, deque, Counter

from ultralytics import YOLO


# =========================
# 0) Konfig
# =========================
@dataclass
class Config:
    # Kaynak: dosya yolu / URL / webcam id (int)
    source: str = "data/raw/videos/street_0001.mp4"

    # Çıktılar
    out_clip_dir: str = "data/processed/clips"
    meta_dir: str = "data/processed/mmaction_skeleton/meta"
    save_overlay_video: bool = True
    overlay_out: str = "outputs/demos/overlay.mp4"

    # Gösterim
    show_window: bool = True
    window_name: str = "Action Demo"
    display_max_side: int = 960    # pencere ölçeği (uzun kenar)
    draw_boxes: bool = True

    # YOLO / tracking
    yolo_pose_ckpt: str = "yolo11s-pose.pt"
    tracker_yaml: str = "bytetrack.yaml"     # alternatifi: 'botsort.yaml'
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.5
    device: int = 0            # GPU:0, CPU:-1
    half: bool = True          # FP16

    # FPS (URL/webcam’da bilinmeyebilir → default/override)
    fps_default: float = 25.0
    fps_override: Optional[float] = None

    # Klip penceresi
    T: int = 32
    stride: int = 8
    min_kp_vis: float = 0.10   # düşük güvenli kp çizme eşiği

    # Hız ölçümü modu (ölçek uyumlu)
    speed_metric: str = "box"  # "box" | "pose" | "frame"

    # Heuristik eşikler (etiketleme/overlay-heur için)
    thr_standing: float = 0.010
    thr_walking: float = 0.060  # 2 sınıfta önemli olan bu (walking eşiği)

    # Sınıf isimleri (sıralama önemli!)
    classes: Tuple[str, ...] = ("standing", "walking", "running")

    # Model overlay opsiyonları
    model_ckpt: Optional[str] = None           # checkpoints/pose_tcn_sw.pth
    overlay_source: str = "heur"               # 'heur' | 'model'
    decision_thr_standing: float = 0.5         # 2 sınıfta P(standing) ≥ τ → standing

    # Yumuşatma & hız lag
    smooth_window: int = 0                     # 0=kapalı, >0 çoğunluk oyu penceresi
    speed_lag: int = 1                         # 1=komşu kare; 2-5: kare atlayarak hız


# =========================
# Model (PoseTCN) + yükleyici
# =========================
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


def load_pose_tcn(ckpt_path: str, num_classes: int, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device)
    in_ch = ck.get("in_ch", 51)
    m = PoseTCN(in_ch=in_ch, num_classes=num_classes).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


@torch.no_grad()
def predict_pose_tcn(model: Optional[nn.Module], keypoints_1tv3: np.ndarray, device: torch.device):
    if model is None:
        return None, None, None
    x = keypoints_1tv3[0]               # (T,17,3)
    T,V,C = x.shape
    x = np.transpose(x,(2,1,0)).reshape(C*V,T)[None,...]
    xt = torch.from_numpy(x.astype(np.float32)).to(device)
    logits = model(xt)
    prob = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    pred = int(prob.argmax())
    conf = float(prob[pred])
    return pred, conf, prob


# =========================
# Yardımcılar
# =========================
def write_class_map(cfg: Config):
    """Sınıf haritasını tek kaynak olarak yazar (her çalışmada günceller)."""
    os.makedirs(cfg.meta_dir, exist_ok=True)
    class_map_path = os.path.join(cfg.meta_dir, "class_map.json")
    class_map = {name: idx for idx, name in enumerate(cfg.classes)}
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2, ensure_ascii=False)
    print(f"[meta] class_map → {class_map_path}: {class_map}")


def ensure_dirs(cfg: Config):
    """Klasörleri hazırla ve class_map.json yaz."""
    for d in [cfg.out_clip_dir, os.path.dirname(cfg.overlay_out), cfg.meta_dir]:
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
    write_class_map(cfg)


class SpeedMeter:
    """ID başına hız değerleri tamponu (zaman içinde ortalama)."""
    def __init__(self, T: int):
        self.buf: Dict[int, Deque[float]] = defaultdict(lambda: deque(maxlen=T))

    def append(self, track_id: int, value: float):
        self.buf[track_id].append(float(value))

    def avg_speed(self, track_id: int) -> float:
        b = self.buf.get(track_id, None)
        if not b:
            return 0.0
        return float(sum(b) / len(b))


def speed_to_label(cfg: Config, avg_speed: float) -> int:
    """
    Dinamik sınıf eşleme:
    - 3 sınıf: standing (<thr_standing), walking (<thr_walking), running (>=thr_walking)
    - 2 sınıf: standing (<thr_walking) / walking (>=thr_walking)
    """
    names = tuple(cfg.classes)
    if names == ("standing", "walking", "running"):
        if avg_speed < cfg.thr_standing:
            name = "standing"
        elif avg_speed < cfg.thr_walking:
            name = "walking"
        else:
            name = "running"
    elif names == ("standing", "walking"):
        name = "standing" if avg_speed < cfg.thr_walking else "walking"
    else:
        name = "standing" if avg_speed < cfg.thr_walking else "walking"
    return names.index(name)


# COCO-17 iskelet kenarları (çizim için)
COCO_SKELETON = [
    (5, 7), (7, 9),      # left arm
    (6, 8), (8, 10),     # right arm
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
    (5, 6), (5, 11), (6, 12), (11, 12)  # torso/shoulders/hips
]


def draw_skeleton(cfg: Config, frame, kps_xyn: np.ndarray, kp_conf: Optional[np.ndarray]):
    """COCO-17 iskeletini çizer (debug/overlay)."""
    H, W = frame.shape[:2]
    V = kps_xyn.shape[0]
    for i in range(V):
        x = int(kps_xyn[i, 0] * W)
        y = int(kps_xyn[i, 1] * H)
        c = 1.0 if kp_conf is None else float(kp_conf[i])
        if c >= cfg.min_kp_vis:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
    for a, b in COCO_SKELETON:
        if a < V and b < V:
            ca = 1.0 if kp_conf is None else float(kp_conf[a])
            cb = 1.0 if kp_conf is None else float(kp_conf[b])
            if ca >= cfg.min_kp_vis and cb >= cfg.min_kp_vis:
                xa = int(kps_xyn[a, 0] * W); ya = int(kps_xyn[a, 1] * H)
                xb = int(kps_xyn[b, 0] * W); yb = int(kps_xyn[b, 1] * H)
                cv2.line(frame, (xa, ya), (xb, yb), (0, 200, 255), 2)


# ---------- Ölçek uyumlu hız metrikleri ----------
def box_speed_norm(xyxy_prev, xyxy_cur) -> float:
    """Merkez piksel hareketini mevcut bbox yüksekliğine böler (uzakta kişi yürüyüşü görünür)."""
    x1p, y1p, x2p, y2p = xyxy_prev
    x1c, y1c, x2c, y2c = xyxy_cur
    cxp = (x1p + x2p) * 0.5; cyp = (y1p + y2p) * 0.5
    cxc = (x1c + x2c) * 0.5; cyc = (y1c + y2c) * 0.5
    dist_px = math.hypot(cxc - cxp, cyc - cyp)
    h = max(1.0, (y2c - y1c))
    return float(dist_px / h)


_POSE_JOINTS = [15, 16, 13, 14, 11, 12]  # ankles, knees, hips
def pose_speed_norm(kp_prev_17x3: np.ndarray, kp_cur_17x3: np.ndarray, min_vis=0.10) -> float:
    """Alt eklem farklarını omuz/kalça genişliğine normalize eder (mesafe etkisine dayanıklı)."""
    def safe_dist(a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])
    sh_w = safe_dist(kp_cur_17x3[5], kp_cur_17x3[6])    # shoulders L-R
    hip_w = safe_dist(kp_cur_17x3[11], kp_cur_17x3[12]) # hips L-R
    denom = max(1e-6, (sh_w + hip_w) * 0.5)
    vals = []
    for j in _POSE_JOINTS:
        if kp_prev_17x3[j, 2] >= min_vis and kp_cur_17x3[j, 2] >= min_vis:
            dx = kp_cur_17x3[j, 0] - kp_prev_17x3[j, 0]
            dy = kp_cur_17x3[j, 1] - kp_prev_17x3[j, 1]
            vals.append(math.hypot(dx, dy))
    if not vals:
        return 0.0
    return float((sum(vals) / len(vals)) / denom)


def write_npz_clip(cfg: Config, source_base: str, tid: int, frame_idx: int,
                   keypoints_1tv3: np.ndarray, avg_spd: float, heur_label: int,
                   model_pred: Optional[int] = None, model_conf: Optional[float] = None):
    """
    Klip NPZ yaz (MMAction2 girişiyle uyumlu şekil: (1,T,V=17,C=3)).
    Heuristik label zorunlu (dataset toplama); model_pred/conf meta'da opsiyonel.
    """
    label_name = cfg.classes[heur_label]
    out_name = f"{source_base}_id-{tid}_T{cfg.T}_s{cfg.stride}_f{frame_idx:06d}.npz"
    out_path = os.path.join(cfg.out_clip_dir, out_name)
    meta = {
        "video_id": source_base,
        "id": tid,
        "start_frame": frame_idx - cfg.T + 1,
        "stride": cfg.stride,
        "avg_speed": avg_spd,
        "label_name": label_name,
        "model_pred": None if model_pred is None else cfg.classes[model_pred],
        "model_conf": model_conf
    }
    np.savez_compressed(out_path, keypoints=keypoints_1tv3, label=heur_label, meta=json.dumps(meta))
    print(f"[clip] {out_path} | heur={label_name} spd={avg_spd:.5f}"
          + ("" if model_pred is None else f" | model={cfg.classes[model_pred]}({model_conf:.2f})"))


# =========================
# 1) Akış: detect→track→pose→klip (+ overlay)
# =========================
def draw_label_tl(frame, x1, y1, text):
    # kutunun sol-üstüne arkaplanlı yazı
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.55, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    y = max(0, y1 - th - 4)
    cv2.rectangle(frame, (x1, y), (x1 + tw + 6, y + th + 6), (0, 0, 0), -1)
    cv2.putText(frame, text, (x1 + 3, y + th + 2), font, scale, (0, 255, 255), thick, cv2.LINE_AA)


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union

def _center_dist_norm(a, b, W, H):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
    bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
    d = ((acx - bcx)**2 + (acy - bcy)**2) ** 0.5
    return d / max(1.0, (W + H) * 0.5)

def _crop_safe(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(max(0, v)) for v in box]
    x1 = min(x1, w-1); x2 = min(x2, w-1)
    y1 = min(y1, h-1); y2 = min(y2, h-1)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]

def _hsv_hist_feature(frame, box, bins=16):
    """16x3 HSV histogram (L2 norm)."""
    patch = _crop_safe(frame, box)
    if patch is None or patch.size == 0:
        return np.zeros((bins*3,), dtype=np.float32)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    histH = cv2.calcHist([hsv],[0],None,[bins],[0,180]).flatten()
    histS = cv2.calcHist([hsv],[1],None,[bins],[0,256]).flatten()
    histV = cv2.calcHist([hsv],[2],None,[bins],[0,256]).flatten()
    feat = np.concatenate([histH, histS, histV]).astype(np.float32)
    n = np.linalg.norm(feat) + 1e-6
    return (feat / n)

_POSE_J = {'LAnk':15, 'RAnk':16, 'LKnee':13, 'RKnee':14, 'LHip':11, 'RHip':12, 'LSh':5, 'RSh':6}
def _pose_signature(kp_17x3):
    """Basit poz imzası: LR mesafeleri/torso ile normalize."""
    if kp_17x3.shape[0] < 17:
        return np.zeros((6,), dtype=np.float32)
    def dist(a,b):
        return float(np.hypot(kp_17x3[a,0]-kp_17x3[b,0], kp_17x3[a,1]-kp_17x3[b,1]))
    torso = max(1e-6, (dist(_POSE_J['LSh'],_POSE_J['RSh']) + dist(_POSE_J['LHip'],_POSE_J['RHip'])) * 0.5)
    vals = [
        dist(_POSE_J['LAnk'], _POSE_J['RAnk'])/torso,
        dist(_POSE_J['LKnee'], _POSE_J['RKnee'])/torso,
        dist(_POSE_J['LHip'], _POSE_J['RHip'])/torso,
        dist(_POSE_J['LSh'], _POSE_J['RSh'])/torso,
        (kp_17x3[_POSE_J['LAnk'],1] + kp_17x3[_POSE_J['RAnk'],1]) * 0.5,
        (kp_17x3[_POSE_J['LKnee'],1] + kp_17x3[_POSE_J['RKnee'],1]) * 0.5,
    ]
    return np.array(vals, dtype=np.float32)

def _cosine_dist(a, b):
    an = np.linalg.norm(a) + 1e-6
    bn = np.linalg.norm(b) + 1e-6
    return float(1.0 - np.dot(a,b) / (an*bn))

class EnhancedIDStitcher:
    """Occlusion sonrası yeniden girişler için: IoU + merkez + appearance(HSV) + pose + basit hız öngörüsü."""
    def __init__(self, max_gap=90, iou_thr=0.20, dist_thr=0.04,
                 w_iou=2.0, w_dist=1.0, w_app=1.5, w_pose=0.5, w_pred=1.0,
                 app_gate=0.40, pose_gate=1.00):
        self.max_gap=max_gap; self.iou_thr=iou_thr; self.dist_thr=dist_thr
        self.w_iou=w_iou; self.w_dist=w_dist; self.w_app=w_app; self.w_pose=w_pose; self.w_pred=w_pred
        self.app_gate=app_gate; self.pose_gate=pose_gate
        self.next_sid=1
        self.tid2sid={}
        self.sid_last={}   # SID -> {'box','frame','vel','app','pose'}
        # aynı karede SID tekilliği
        self._cur_frame = -1
        self._used_in_frame = set()

    def _predict_box(self, rec, dt):
        x1,y1,x2,y2 = rec['box']
        dx, dy = rec.get('vel',(0,0))
        return np.array([x1+dx*dt, y1+dy*dt, x2+dx*dt, y2+dy*dt], dtype=float)

    def assign(self, frame_idx, tid, box, W, H, frame, kp_17x3):
        # frame içi tekillik reset
        if frame_idx != self._cur_frame:
            self._used_in_frame.clear()
            self._cur_frame = frame_idx

        # özellikler
        app = _hsv_hist_feature(frame, box)
        pose = _pose_signature(kp_17x3)

        # tid zaten bağlıysa doğrudan güncelle
        if tid in self.tid2sid:
            sid = self.tid2sid[tid]
            prev = self.sid_last.get(sid, None)
            if prev is not None:
                dx = (box[0]+box[2]-prev['box'][0]-prev['box'][2])*0.5
                dy = (box[1]+box[3]-prev['box'][1]-prev['box'][3])*0.5
                self.sid_last[sid] = {'box': box, 'frame': frame_idx, 'vel': (dx,dy), 'app': app, 'pose': pose}
            else:
                self.sid_last[sid] = {'box': box, 'frame': frame_idx, 'vel': (0,0), 'app': app, 'pose': pose}
            self._used_in_frame.add(sid)
            return sid

        # aday SID’ler (max_gap içinde ve bu karede kullanılmamış)
        best_sid, best_score = None, -1e9
        for sid, rec in self.sid_last.items():
            if sid in self._used_in_frame:
                continue
            dt = frame_idx - rec['frame']
            if dt > self.max_gap:
                continue
            iou = _iou(box, rec['box'])
            dist = _center_dist_norm(box, rec['box'], W, H)
            pbox = self._predict_box(rec, dt)
            iou_pred = _iou(box, pbox)
            app_d = _cosine_dist(app, rec.get('app', app))
            pose_d= float(np.linalg.norm(pose - rec.get('pose', pose)))

            # kapılar
            if not (iou >= self.iou_thr or dist <= self.dist_thr or app_d <= self.app_gate):
                continue
            if pose_d > self.pose_gate:
                continue

            score = (self.w_iou * iou) + (self.w_pred * iou_pred) \
                    - (self.w_dist * dist) - (self.w_app * app_d) - (self.w_pose * pose_d)

            if score > best_score:
                best_sid, best_score = sid, score

        sid = best_sid if best_sid is not None else self.next_sid
        if best_sid is None:
            self.next_sid += 1

        # state güncelle
        prev = self.sid_last.get(sid, None)
        if prev is not None:
            dx = (box[0]+box[2]-prev['box'][0]-prev['box'][2])*0.5
            dy = (box[1]+box[3]-prev['box'][1]-prev['box'][3])*0.5
        else:
            dx, dy = 0.0, 0.0
        self.tid2sid[tid] = sid
        self.sid_last[sid] = {'box': box, 'frame': frame_idx, 'vel': (dx,dy), 'app': app, 'pose': pose}
        self._used_in_frame.add(sid)
        return sid

    def gc(self, frame_idx):
        # eski SID’leri temizle
        drop = [sid for sid, rec in self.sid_last.items() if frame_idx - rec['frame'] > self.max_gap]
        for sid in drop:
            self.sid_last.pop(sid, None)
        stale = [tid for tid, sid in self.tid2sid.items() if sid not in self.sid_last]
        for tid in stale:
            self.tid2sid.pop(tid, None)


def _extract_kp3(i, kps_xyn, kps_conf):
    """
    i. kişi için (17,3) döndürür ve geçerlilik bayrağı verir.
    yoksa (zeros, False) döner. 
    """
    if kps_xyn is None:
        return np.zeros((17,3), dtype=np.float32), False
    kp = kps_xyn[i]
    if kp is None or kp.shape[0] < 17:
        return np.zeros((17,3), dtype=np.float32), False
    if kps_conf is not None:
        conf_vec = np.nan_to_num(kps_conf[i], nan=0.0)
    else:
        conf_vec = np.ones((kp.shape[0],), dtype=np.float32)
    kp_3 = np.concatenate([kp, conf_vec[:, None]], axis=1).astype(np.float32)  # (17,3)
    return kp_3, True


def run_stream(cfg: Config):
    ensure_dirs(cfg)
    yolo = YOLO(cfg.yolo_pose_ckpt)

    # Model (opsiyonel)
    infer_device = torch.device("cuda" if (torch.cuda.is_available() and cfg.device != -1) else "cpu")
    model_infer = None
    if cfg.model_ckpt:
        model_infer = load_pose_tcn(cfg.model_ckpt, num_classes=len(cfg.classes), device=infer_device)
        print(f"[model] loaded: {cfg.model_ckpt} on {infer_device} | classes={cfg.classes}")

    # FPS/Video writer lazy-init
    fps = cfg.fps_override if cfg.fps_override else cfg.fps_default
    W = H = None
    writer = None
    if cfg.show_window:
        cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)

    # State
    stitch = EnhancedIDStitcher(
        max_gap=90,        # occlusion sonrası geri dönüşler için geniş pencere
        iou_thr=0.20,      # kalabalık sahnelerde düşük başla
        dist_thr=0.04,     # (W+H)/2 ile normalize merkez mesafe eşiği
        w_iou=2.0, w_dist=1.0, w_app=1.5, w_pose=0.5, w_pred=1.0,
        app_gate=0.40, pose_gate=1.00
    )

    # --- State (SID ile indekslenecek) ---
    id2buf: Dict[int, Deque[np.ndarray]] = defaultdict(lambda: deque(maxlen=cfg.T))     # SID→(T,17,3)
    speed = SpeedMeter(cfg.T)                                                            # SID→hız
    last_boxes: Dict[int, Deque[np.ndarray]] = defaultdict(lambda: deque(maxlen=max(2, cfg.speed_lag + 1)))
    id2votes: Dict[int, Deque[int]] = defaultdict(lambda: deque(maxlen=max(1, cfg.smooth_window)))
    id2last_pred_text: Dict[int, str] = {}

    frame_idx = 0
    for result in yolo.track(
        source=cfg.source, stream=True, tracker=cfg.tracker_yaml,
        imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou, device=cfg.device, half=cfg.half,
        classes=[0], persist=True, verbose=False
    ):
        frame = result.orig_img.copy()
        stitch.gc(frame_idx)
        if W is None or H is None:
            H, W = frame.shape[:2]
            if cfg.save_overlay_video and writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(cfg.overlay_out, fourcc, fps, (W, H))
                print(f"[info] writing overlay → {cfg.overlay_out} ({W}x{H}@{fps:.1f})")
            print(f"[info] source ready: {cfg.source} | {W}x{H} @ ~{fps:.1f} fps")

        boxes = result.boxes
        kps = result.keypoints
        if boxes is None or kps is None:
            if writer:
                writer.write(frame)
            if cfg.show_window:
                disp = frame
                if cfg.display_max_side and max(H, W) > cfg.display_max_side:
                    scale = cfg.display_max_side / max(H, W)
                    disp = cv2.resize(frame, (int(W * scale), int(H * scale)))
                cv2.imshow(cfg.window_name, disp)
                if cv2.waitKey(1) & 0xff in (27, ord('q')):
                    print("[info] Çıkış: ESC/q")
                    break
            frame_idx += 1
            stitch.gc(frame_idx)
            continue

        kps_xyn = kps.xyn.cpu().numpy() if hasattr(kps, "xyn") else None
        kps_conf = kps.conf.cpu().numpy() if hasattr(kps, "conf") and kps.conf is not None else None
        xyxys = boxes.xyxy.cpu().numpy()
        if hasattr(boxes, "id") and boxes.id is not None:
            ids = boxes.id.cpu().numpy().astype(int)
        else:
            ids = np.array([-1] * xyxys.shape[0], dtype=int)

        source_base = os.path.splitext(os.path.basename(str(cfg.source)))[0]

        for i in range(xyxys.shape[0]):
            tid = int(ids[i])
            if tid < 0:
                continue

            x1, y1, x2, y2 = xyxys[i].astype(int)
            box_i = xyxys[i].astype(float)

            # --- KPs: stitch için her zaman bir matris ver (yoksa zeros) ---
            kp_3, kp_ok = _extract_kp3(i, kps_xyn, kps_conf)

            # --- TID → SID (re-ID) ---
            box_i = xyxys[i].astype(float)
            sid   = stitch.assign(frame_idx, tid, box_i, W, H, frame, kp_3)

            # state artık SID ile
            id2buf[sid].append(kp_3)

            # --- Hız buffer'ları SİD ile tut ---
            if cfg.speed_metric in ("box", "frame"):
                lb = last_boxes[sid]
                lb.append(box_i.copy())
                if len(lb) > cfg.speed_lag:
                    s = box_speed_norm(lb[0], lb[-1])
                    speed.append(sid, s)

            if cfg.speed_metric == "pose" and len(id2buf[sid]) >= 2:
                kp_prev = id2buf[sid][-2]; kp_cur = id2buf[sid][-1]
                s_pose = pose_speed_norm(kp_prev, kp_cur, cfg.min_kp_vis)
                speed.append(sid, s_pose)

            if kp_ok:
                id2buf[sid].append(kp_3)

            # --- Çizimler ---
            if cfg.draw_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            if kp_ok:
                # raw xyn lazım ise:
                draw_skeleton(cfg, frame, kps_xyn[i], kp_3[:,2])

            # --- Heur overlay (sadece overlay_source=heur ise) ---
            if cfg.overlay_source == "heur":
                avg_spd_now = speed.avg_speed(sid)
                heur_label_now = speed_to_label(cfg, avg_spd_now)
                heur_name_now = cfg.classes[heur_label_now]
                draw_label_tl(frame, x1, y1, f"ID {sid} | heur:{heur_name_now} (spd {avg_spd_now:.3f})")

            # --- Pencere dolduysa: klip + (opsiyonel) model ---
            overlay_drawn = False
            if len(id2buf[sid]) == cfg.T and (frame_idx % cfg.stride == 0):
                clip = np.stack(list(id2buf[sid]), axis=0)   # (T,17,3)
                keypoints = clip[None, ...]                  # (1,T,17,3)
                pred_id, pred_conf, prob = predict_pose_tcn(model_infer, keypoints, infer_device)

                # model overlay
                if cfg.overlay_source == "model" and pred_id is not None:
                    overlay_txt = None
                    if len(cfg.classes) == 2:
                        idx_stand = cfg.classes.index("standing")
                        p_stand = float(prob[idx_stand])
                        draw_id = idx_stand if p_stand >= cfg.decision_thr_standing else 1 - idx_stand
                        if cfg.smooth_window > 0:
                            id2votes[sid].append(draw_id)
                            voted_id = Counter(id2votes[sid]).most_common(1)[0][0]
                        else:
                            voted_id = draw_id
                        overlay_txt = f"ID {sid} | {cfg.classes[voted_id]} (p_stand {p_stand:.2f}, thr {cfg.decision_thr_standing:.2f})"
                        pred_id = voted_id
                    else:
                        pid = pred_id
                        if cfg.smooth_window > 0:
                            id2votes[sid].append(pid)
                            pid = Counter(id2votes[sid]).most_common(1)[0][0]
                        overlay_txt = f"ID {sid} | {cfg.classes[pid]} ({pred_conf:.2f})"
                        pred_id = pid

                    id2last_pred_text[sid] = overlay_txt
                    draw_label_tl(frame, x1, y1, overlay_txt)
                    overlay_drawn = True

                # dataset için heur label
                avg_spd = speed.avg_speed(sid)
                heur_label = speed_to_label(cfg, avg_spd)

                # NPZ: SID ile yaz (dosya adında SID görünsün)
                write_npz_clip(
                    cfg, source_base, sid, frame_idx, keypoints, avg_spd, heur_label,
                    model_pred=(pred_id if pred_id is not None else None),
                    model_conf=(pred_conf if pred_conf is not None else None)
                )

                if cfg.overlay_source == "heur" and not overlay_drawn:
                    draw_label_tl(frame, x1, y1, f"ID {sid} | {cfg.classes[heur_label]} (spd {avg_spd:.4f})")

            # Bu karede yeni pred yoksa: son metni göster
            if cfg.overlay_source == "model" and not overlay_drawn:
                txt = id2last_pred_text.get(sid, None)
                if txt:
                    draw_label_tl(frame, x1, y1, txt)


        # per-frame temizlik
        stitch.gc(frame_idx)

        # Yaz/Göster
        if writer:
            writer.write(frame)
        if cfg.show_window:
            disp = frame
            if cfg.display_max_side and max(H, W) > cfg.display_max_side:
                scale = cfg.display_max_side / max(H, W)
                disp = cv2.resize(frame, (int(W * scale), int(H * scale)))
            cv2.imshow(cfg.window_name, disp)
            if cv2.waitKey(1) & 0xff in (27, ord('q')):
                print("[info] Çıkış: ESC/q")
                break

        frame_idx += 1

    if writer:
        writer.release()
    cv2.destroyAllWindows()


# =========================
# 2) NPZ → MMAction2 .pkl yapıcı (T sabitleme destekli)
# =========================
def _fix_len_1tv3(arr_1tv3: np.ndarray, target_T: int, mode: str) -> np.ndarray:
    """(1,T,17,3) → T sabitle (center crop+pad veya uniform resample)."""
    assert arr_1tv3.ndim == 4 and arr_1tv3.shape[0] == 1 and arr_1tv3.shape[2] == 17 and arr_1tv3.shape[3] == 3
    M, T, V, C = arr_1tv3.shape
    if target_T <= 0 or T == target_T:
        return arr_1tv3
    # (1,T,V,3) → (51, T)
    x = arr_1tv3[0].transpose(2, 1, 0).reshape(C * V, T)
    if mode == "center":
        if T > target_T:
            start = (T - target_T) // 2
            x = x[:, start:start + target_T]
        else:
            pad = np.repeat(x[:, -1:], target_T - T, axis=1)
            x = np.concatenate([x, pad], axis=1)
    else:  # uniform resample
        idx = np.linspace(0, T - 1, num=target_T)
        i0 = np.floor(idx).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        a = (idx - i0)[None, :]
        x = (1 - a) * x[:, i0] + a * x[:, i1]
    # geri çevir (1,T,V,3)
    x = x.reshape(C, V, target_T).transpose(2, 1, 0)[None, ...]
    return x.astype(arr_1tv3.dtype)


def build_mmaction_pkl(npz_dir: str, pkl_dir: str, val_ratio: float = 0.2, seed: int = 42,
                       fix_T: int = 0, fix_mode: str = "center"):
    """
    MMAction2 skeleton dataset formatında iki pickle üretir:
      - train.pkl
      - val.pkl
    Her örnek: {
       'label': int,
       'keypoint': ndarray (M=1,T,V=17,C=3),
       'total_frames': int (T),
       'keypoint_score': ndarray (M,T,V)  # conf kanalı
    }
    fix_T>0 ise tüm klipler aynı T'ye sabitlenir.
    """
    os.makedirs(pkl_dir, exist_ok=True)
    npz_files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not npz_files:
        raise RuntimeError(f"NPZ bulunamadı: {npz_dir}")

    samples = []
    for f in npz_files:
        dat = np.load(f, allow_pickle=True)
        keypoints = dat["keypoints"]          # (1,T,17,3)
        label = int(dat["label"])
        if fix_T and keypoints.shape[1] != fix_T:
            keypoints = _fix_len_1tv3(keypoints, fix_T, fix_mode)
        kp_score = keypoints[..., 2]          # (1,T,17)
        samples.append({
            "label": label,
            "keypoint": keypoints.astype(np.float32),
            "total_frames": int(keypoints.shape[1]),
            "keypoint_score": kp_score.astype(np.float32)
        })

    random.seed(seed)
    random.shuffle(samples)
    n_total = len(samples)
    n_val = max(1, int(n_total * val_ratio))
    val_set = samples[:n_val]
    train_set = samples[n_val:]

    with open(os.path.join(pkl_dir, "train.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(pkl_dir, "val.pkl"), "wb") as f:
        pickle.dump(val_set, f)

    print(f"[pkl] wrote train/val to {pkl_dir} | total={n_total} train={len(train_set)} val={len(val_set)}"
          + ("" if not fix_T else f" | fixed T={fix_T} ({fix_mode})"))


# =========================
# 3) CLI
# =========================
def parse_args():
    p = argparse.ArgumentParser(
        description="Human-centric action pipeline (YOLO-pose → ST-GCN-ready clips)"
    )
    # Kaynak/IO
    p.add_argument("--source", type=str, default=None,
                   help="Video path / URL / webcam id (int). Örn: data/a.mp4 | https://... | 0")
    p.add_argument("--save-overlay-video", action="store_true",
                   help="Overlay'i MP4 olarak da kaydet")
    p.add_argument("--no-window", action="store_true",
                   help="Pencere göstermeden (headless) çalış")
    p.add_argument("--out-clip-dir", type=str, default=None,
                   help="NPZ kliplerin yazılacağı klasör (varsayılan: data/processed/clips)")
    p.add_argument("--overlay-out", type=str, default=None,
                   help="Overlay MP4 çıktı yolu (varsayılan: outputs/demos/overlay.mp4)")
    p.add_argument("--classes", type=str, default=None,
                   help="Virgülle sınıflar: standing,walking [veya] standing,walking,running")

    # Model/Tracker/İnferans
    p.add_argument("--tracker", type=str, default=None,
                   help="Tracker yaml: bytetrack.yaml | botsort.yaml")
    p.add_argument("--imgsz", type=int, default=None, help="YOLO input image size (default 640)")
    p.add_argument("--conf", type=float, default=None, help="YOLO conf threshold")
    p.add_argument("--iou", type=float, default=None, help="YOLO IoU threshold")
    p.add_argument("--device", type=int, default=None, help="GPU:0, CPU:-1")
    p.add_argument("--half", action="store_true", help="FP16 (GPU hız)")

    # Zaman penceresi / FPS
    p.add_argument("--T", type=int, default=None, help="Pencere uzunluğu (default 32)")
    p.add_argument("--stride", type=int, default=None, help="Kayan pencere adımı (default 8)")
    p.add_argument("--fps", type=float, default=None,
                   help="Overlay kaydı için fps override (URL/webcam'da bilinmiyorsa)")

    # Hız ölçümü ve eşikler (heur için)
    p.add_argument("--speed-metric", type=str, choices=["box", "pose", "frame"], default=None,
                   help="Hız ölçümü: box (önerilen), pose (eklem tabanlı), frame (eski)")
    p.add_argument("--thr-standing", type=float, default=None, help="Standing eşiği")
    p.add_argument("--thr-walking", type=float, default=None, help="Walking eşiği")
    p.add_argument("--speed-lag", type=int, default=None,
                   help="Hız ölçümünde kaç kare aralığı kullanılsın (default 1)")

    # PKL builder
    p.add_argument("--build-pkl", action="store_true",
                   help="NPZ → MMAction2 train/val .pkl üret ve çık")
    p.add_argument("--npz-dir", type=str, default="data/processed/clips",
                   help="NPZ kliplerin bulunduğu klasör")
    p.add_argument("--pkl-dir", type=str, default="data/processed/mmaction_skeleton/annotations",
                   help="train.pkl/val.pkl yazılacak klasör")
    p.add_argument("--val-ratio", type=float, default=0.2,
                   help="Validasyon oranı (default 0.2)")
    p.add_argument("--fix-T", type=int, default=0,
                   help=">0 ise tüm klipleri bu T uzunluğuna sabitleyerek pkl oluştur")
    p.add_argument("--fix-mode", type=str, choices=["center", "uniform"], default="center",
                   help="T düzeltme modu: center (crop+pad) veya uniform (yeniden örnekleme)")

    # Model overlay
    p.add_argument("--model-ckpt", type=str, default=None,
                   help="Eğitilmiş PoseTCN checkpoint (.pth)")
    p.add_argument("--overlay-source", type=str, choices=["heur", "model"], default="heur",
                   help="Overlay kaynağı: heur (hız) veya model")
    p.add_argument("--smooth-window", type=int, default=None,
                   help="ID başına çoğunluk oyu penceresi (0=kapalı)")
    p.add_argument("--decision-thr-standing", type=float, default=0.5,
                   help="Model overlay'de P(standing) ≥ τ ise standing, değilse walking (2 sınıfta)")

    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config()

    # Model overlay config
    if args.model_ckpt is not None:
        cfg.model_ckpt = args.model_ckpt
    if args.overlay_source is not None:
        cfg.overlay_source = args.overlay_source
    if args.smooth_window is not None:
        cfg.smooth_window = max(0, args.smooth_window)
    cfg.decision_thr_standing = args.decision_thr_standing

    # CLI override
    if args.source is not None:
        try:
            cfg.source = int(args.source)  # webcam için "0" → 0
        except ValueError:
            cfg.source = args.source

    if args.save_overlay_video:
        cfg.save_overlay_video = True
    if args.no_window:
        cfg.show_window = False
    if args.out_clip_dir is not None:
        cfg.out_clip_dir = args.out_clip_dir
    if args.overlay_out is not None:
        cfg.overlay_out = args.overlay_out

    # sınıfları (2 ya da 3) CLI'dan al
    if args.classes is not None:
        parsed = tuple(x.strip() for x in args.classes.split(",") if x.strip())
        allowed = {"standing", "walking", "running"}
        if not set(parsed).issubset(allowed):
            raise ValueError(f"--classes sadece {allowed} içerebilir.")
        cfg.classes = parsed

    if args.tracker is not None:
        cfg.tracker_yaml = args.tracker
    if args.imgsz is not None:
        cfg.imgsz = args.imgsz
    if args.conf is not None:
        cfg.conf = args.conf
    if args.iou is not None:
        cfg.iou = args.iou
    if args.device is not None:
        cfg.device = args.device
    if args.half:
        cfg.half = True

    if args.T is not None:
        cfg.T = args.T
    if args.stride is not None:
        cfg.stride = args.stride
    if args.fps is not None:
        cfg.fps_override = args.fps

    if args.speed_metric is not None:
        cfg.speed_metric = args.speed_metric
    if args.thr_standing is not None:
        cfg.thr_standing = args.thr_standing
    if args.thr_walking is not None:
        cfg.thr_walking = args.thr_walking
    if args.speed_lag is not None:
        cfg.speed_lag = max(1, args.speed_lag)

    # Sadece PKL üretilecekse:
    if args.build_pkl:
        ensure_dirs(cfg)
        build_mmaction_pkl(
            args.npz_dir, args.pkl_dir, args.val_ratio,
            fix_T=args.fix_T, fix_mode=args.fix_mode
        )
        return

    # Aksi halde stream çalıştır
    run_stream(cfg)


if __name__ == "__main__":
    main()
