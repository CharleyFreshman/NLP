"""概率 → Sinkhorn 先验校正 → 提交文件
用法: python prior_fix.py NAME out/xxx_test.npy
"""
import sys
import numpy as np
import pandas as pd

TRUE_PRIOR = np.array([0.546, 0.133, 0.110, 0.211])
IDS = pd.read_csv("test_dataset.csv")["ID"].values


def sinkhorn(probs, prior, iters=3000, tol=1e-6):
    p = probs.astype(np.float64).clip(1e-9)
    p /= p.sum(1, keepdims=True)
    for i in range(iters):
        cur = p.mean(0)
        p *= prior / cur
        p /= p.sum(1, keepdims=True)
        if np.abs(cur - prior).max() < tol:
            break
    return p, i


tag = sys.argv[1]
probs = np.load(sys.argv[2])
probs /= probs.sum(1, keepdims=True)
print(f"[{tag}] raw mean={probs.argmax(1).mean():.3f}")

for t in (0.8, 0.9, 1.0):
    prior = (1 - t) * 0.25 + t * TRUE_PRIOR
    p, it = sinkhorn(probs, prior)
    pred = p.argmax(1)
    out = f"submission_{tag}-t{t:.1f}-{pred.mean():.3f}.csv"
    pd.DataFrame({"ID": IDS, "pred_label": pred}).to_csv(out, index=False)
    print(f"  {out} iters={it} "
          f"dist={np.round(np.bincount(pred, minlength=4) / len(pred), 3)}")
