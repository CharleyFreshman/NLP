"""字符 n-gram 与 word 特征的对照实验（抗拼写攻击），含 word+char 融合
折分：训练集 = 干净数据 + 2/3 攻击行（label 1/2/3）；
      val = 全部 label-0 攻击行 + 1/3 的 label 1/2/3 攻击行
注：该 val 与训练文档同源，分数较线上偏高，仅用于同口径比较。
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

DATA_DIR = os.environ.get("DATA_DIR") or os.path.dirname(os.path.abspath(__file__))
TRUE_PRIOR = np.array([0.546, 0.133, 0.110, 0.211])
SEED = 42
os.makedirs("out", exist_ok=True)


def preprocess_text(text, max_words=512, keep_head=256, keep_tail=256):
    import re
    homoglyph_map = {'а': 'a', 'ɑ': 'a', 'е': 'e', 'і': 'i', 'ɪ': 'i', 'о': 'o', 'υ': 'u',
                     'μ': 'u', 'с': 'c', 'ѕ': 's', 'ʐ': 'z', 'п': 'n', 'м': 'm', 'ω': 'w',
                     'ӏ': 'l', 'I': 'l'}
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e]', '', str(text))
    for c, r in homoglyph_map.items():
        text = text.replace(c, r)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-()]', '', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    w = text.split()
    if len(w) > max_words:
        text = ' '.join((w[:keep_head] + w[-keep_tail:])[:max_words])
    return text


def split_into_folds(df, n=3, seed=SEED):
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    size = len(df) // n
    return [df.iloc[i * size:] if i == n - 1 else df.iloc[i * size:(i + 1) * size]
            for i in range(n)]


def load_data():
    tr = pd.read_csv(os.path.join(DATA_DIR, "train_dataset.csv"))
    at = pd.read_csv(os.path.join(DATA_DIR, "train_attack_data.csv"))
    te = pd.read_csv(os.path.join(DATA_DIR, "test_dataset.csv"))
    for d in (tr, at, te):
        d["text"] = d["text"].fillna("").astype(str).apply(preprocess_text)
    tr = tr[tr["text"] != ""].reset_index(drop=True)
    at = at[at["text"] != ""].reset_index(drop=True)

    groups = {k: at[at["label"] == k].reset_index(drop=True) for k in range(4)}
    folds = {k: split_into_folds(groups[k]) for k in (1, 2, 3)}
    val_folds, train_folds = [], []
    for i in range(3):
        val = pd.concat([groups[0]] + [folds[k][i] for k in (1, 2, 3)]).reset_index(drop=True)
        val_folds.append(val.sample(frac=1, random_state=SEED).reset_index(drop=True))
        extra = pd.concat([folds[k][j] for k in (1, 2, 3) for j in range(3) if j != i])
        train_folds.append(pd.concat([tr, extra]).reset_index(drop=True))
    return train_folds, val_folds, te


PARAMS = {
    'boosting_type': 'gbdt', 'objective': 'multiclass', 'num_class': 4,
    'max_depth': 8, 'num_leaves': 63, 'learning_rate': 0.02, 'n_estimators': 1500,
    'reg_alpha': 0.6, 'reg_lambda': 1.2, 'subsample': 0.6, 'colsample_bytree': 0.5,
    'min_child_samples': 50, 'min_child_weight': 0.015, 'bagging_freq': 3,
    'min_split_gain': 0.06, 'path_smooth': 0.6, 'metric': 'multi_logloss',
    'is_unbalance': True, 'random_state': 42, 'bagging_seed': 42,
    'feature_fraction_seed': 42, 'n_jobs': -1, 'verbose': -1,
}
# 测试集分布（用户标定 546/133/110/211）
test_dist = {0: 546, 1: 133, 2: 110, 3: 211}
train_dist = {0: 5100, 1: 1799, 2: 1431, 3: 1668}
RATIO_W = {k: (test_dist[k] / sum(test_dist.values())) / (train_dist[k] / sum(train_dist.values()))
           for k in range(4)}


def make_vec(kind):
    if kind == "word":
        return TfidfVectorizer(max_features=3000, ngram_range=(1, 1), min_df=1, max_df=0.9,
                               sublinear_tf=True, use_idf=True, analyzer='word', norm='l2')
    return TfidfVectorizer(max_features=20000, ngram_range=(2, 5), min_df=2, max_df=0.9,
                           sublinear_tf=True, use_idf=True, analyzer='char_wb', norm='l2')


def run(kind, train_folds, val_folds, test_data):
    val_probs = np.zeros((sum(len(v) for v in val_folds), 4))
    val_labels = np.concatenate([v["label"].values for v in val_folds])
    test_probs = np.zeros((len(test_data), 4))
    off = 0
    for fold in range(3):
        if kind == "union":
            vw, vc = make_vec("word"), make_vec("char")
            X_tr = hstack([vw.fit_transform(train_folds[fold]["text"]),
                           vc.fit_transform(train_folds[fold]["text"])]).tocsr()
            X_va = hstack([vw.transform(val_folds[fold]["text"]),
                           vc.transform(val_folds[fold]["text"])]).tocsr()
            X_te = hstack([vw.transform(test_data["text"]),
                           vc.transform(test_data["text"])]).tocsr()
        else:
            v = make_vec(kind)
            X_tr = v.fit_transform(train_folds[fold]["text"])
            X_va = v.transform(val_folds[fold]["text"])
            X_te = v.transform(test_data["text"])
        y_tr = train_folds[fold]["label"].values
        y_va = val_folds[fold]["label"].values
        w = np.array([RATIO_W[y] for y in y_tr])
        dtr = lgb.Dataset(X_tr, label=y_tr, weight=w)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
        model = lgb.train(PARAMS, dtr, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        pv = model.predict(X_va)
        val_probs[off:off + len(y_va)] = pv
        off += len(y_va)
        test_probs += model.predict(X_te)
        acc = accuracy_score(y_va, pv.argmax(1))
        wacc = float(np.average(y_va == pv.argmax(1), weights=TRUE_PRIOR[y_va]))
        print(f"[{kind}] fold{fold+1} acc={acc:.4f} prior_w={wacc:.4f} "
              f"f1={f1_score(y_va, pv.argmax(1), average='weighted'):.4f} iter={model.best_iteration}")
    test_probs /= 3
    ids = test_data["ID"].values
    for t in (0.8, 0.9, 1.0):
        prior = (1 - t) * 0.25 + t * TRUE_PRIOR
        pred = sinkhorn(test_probs, prior).argmax(1)
        pd.DataFrame({"ID": ids, "pred_label": pred}).to_csv(
            f"submission_gbdt{kind}-t{t:.1f}-{pred.mean():.3f}.csv", index=False)
    np.save(f"out/val_{kind}.npy", val_probs)
    np.save(f"out/test_{kind}.npy", test_probs)
    np.save("out/val_labels.npy", val_labels)
    wacc = float(np.average(val_labels == val_probs.argmax(1), weights=TRUE_PRIOR[val_labels]))
    print(f"[{kind}] 汇总 先验加权={wacc:.4f} f1={f1_score(val_labels, val_probs.argmax(1), average='weighted'):.4f}\n")
    return wacc


def sinkhorn(probs, prior, iters=200):
    p = probs.astype(np.float64).clip(1e-9)
    p /= p.sum(1, keepdims=True)
    for _ in range(iters):
        p *= prior / p.mean(0)
        p /= p.sum(1, keepdims=True)
    return p


if __name__ == "__main__":
    train_folds, val_folds, test_data = load_data()
    scores = {k: run(k, train_folds, val_folds, test_data) for k in ("word", "char", "union")}

    # 融合：只用验证集分数做权重选择
    best = max(scores, key=scores.get)
    print(f"最佳单模型: {best} ({scores[best]:.4f})")
    vw, vc = np.load("out/val_word.npy"), np.load("out/val_char.npy")
    y = np.load("out/val_labels.npy")
    best_w, best_s = 0.5, -1
    for a in np.arange(0, 1.01, 0.1):
        p = a * vw + (1 - a) * vc
        s = float(np.average(y == p.argmax(1), weights=TRUE_PRIOR[y]))
        print(f"  blend word={a:.1f} -> {s:.4f}")
        if s > best_s:
            best_s, best_w = s, a
    print(f"融合最优 word权重={best_w:.1f} 先验加权={best_s:.4f}")

    te_w, te_c = np.load("out/test_word.npy"), np.load("out/test_char.npy")
    cands = {"blend": best_w * te_w + (1 - best_w) * te_c, "word": te_w}
    if os.path.exists("out/test_union.npy"):
        cands["union"] = np.load("out/test_union.npy")
    ids = pd.read_csv(os.path.join(DATA_DIR, "test_dataset.csv"))["ID"].values
    for name, tp in cands.items():
        for t in (0.7, 1.0):
            prior = (1 - t) * 0.25 + t * TRUE_PRIOR
            pred = sinkhorn(tp, prior).argmax(1)
            out = f"submission_gbdt_{name}-p{t}-{pred.mean():.3f}.csv"
            pd.DataFrame({"ID": ids, "pred_label": pred}).to_csv(out, index=False)
            print(f"  {out} dist={np.round(np.bincount(pred, minlength=4) / len(pred), 3)}")
