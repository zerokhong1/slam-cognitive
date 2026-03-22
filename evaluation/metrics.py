#!/usr/bin/env python3
"""Map Evaluation: pixel accuracy, SSIM, IoU."""
import argparse, json, os, numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

def load_map(path, tf=230, to=30):
    img = np.array(Image.open(path).convert("L"))
    return img, img >= tf, img <= to

def ssim(a, b, ws=7):
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    a, b = a.astype(np.float64), b.astype(np.float64)
    k = np.ones((ws,ws))/(ws**2)
    def conv(x): return np.einsum("ijkl,kl->ij", sliding_window_view(np.pad(x,ws//2,mode="reflect"),(ws,ws)), k)
    m1, m2 = conv(a), conv(b)
    s1, s2, s12 = conv(a**2)-m1**2, conv(b**2)-m2**2, conv(a*b)-m1*m2
    return float(np.mean(((2*m1*m2+C1)*(2*s12+C2))/((m1**2+m2**2+C1)*(s1+s2+C2))))

def evaluate(gen_path, gt_path, algo="?", world="?"):
    gi, gf, go = load_map(gen_path); ti, tf, to_ = load_map(gt_path)
    h, w = min(gi.shape[0],ti.shape[0]), min(gi.shape[1],ti.shape[1])
    gi, ti, gf, tf, go, to_ = gi[:h,:w], ti[:h,:w], gf[:h,:w], tf[:h,:w], go[:h,:w], to_[:h,:w]
    known = tf | to_; total = h*w
    pa = float((np.sum(gf&tf)+np.sum(go&to_))/np.sum(known))*100 if np.sum(known) else 0
    s = ssim(gi, ti)
    iou_o = float(np.sum(go&to_)/np.sum(go|to_)) if np.sum(go|to_) else 0
    print(f"\n{'='*50}\n  {algo} on {world}\n{'='*50}")
    print(f"  Pixel Accuracy: {pa:.1f}%\n  SSIM: {s:.4f}\n  IoU(occupied): {iou_o:.4f}\n{'='*50}")
    return {"algo": algo, "world": world, "accuracy": round(pa,2), "ssim": round(s,4), "iou": round(iou_o,4)}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generated", required=True); p.add_argument("--ground_truth", required=True)
    p.add_argument("--algorithm", default="?"); p.add_argument("--world", default="?")
    p.add_argument("--output", default=None)
    a = p.parse_args(); r = evaluate(a.generated, a.ground_truth, a.algorithm, a.world)
    if a.output: os.makedirs(a.output, exist_ok=True); json.dump(r, open(f"{a.output}/eval_{a.algorithm}_{a.world}.json","w"), indent=2)
