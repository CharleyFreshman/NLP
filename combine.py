"""最终方案：字符级 LightGBM 与微调 DeBERTa 的概率融合 + 先验校正
树模型分支在此训练；DeBERTa 分支的概率由 3 种子微调产出（out/bert_test.npy）。
用法: python combine.py            # 训练树模型并融合出提交
      python combine.py --tree-only  # 只训练树模型，落盘概率
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

TRUE_PRIOR = np.array([0.546, 0.133, 0.110, 0.211])
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs("out", exist_ok=True)

PARAMS = {
    'boosting_type': 'gbdt', 'objective': 'multiclass', 'num_class': 4,
    'max_depth': 8, 'num_leaves': 63, 'learning_rate': 0.02, 'n_estimators': 1500,
    'reg_alpha': 0.6, 'reg_lambda': 1.2, 'subsample': 0.6, 'colsample_bytree': 0.5,
    'min_child_samples': 50, 'min_child_weight': 0.015, 'bagging_freq': 3,
    'min_split_gain': 0.06, 'path_smooth': 0.6, 'metric': 'multi_logloss',
    'is_unbalance': True, 'random_state': 42, 'bagging_seed': 42,
    'feature_fraction_seed': 42, 'n_jobs': -1, 'verbose': -1,
}
TEST_DIST = {0: 546, 1: 133, 2: 110, 3: 211}
TRAIN_DIST = {0: 5100, 1: 1799, 2: 1431, 3: 1668}
RATIO_W = {k: (TEST_DIST[k] / 1000) / (TRAIN_DIST[k] / 9998) for k in range(4)}
HOMOGLYPH_MAP = {'а': 'a', 'ɑ': 'a', 'е': 'e', 'і': 'i', 'ɪ': 'i', 'о': 'o', 'υ': 'u',
                 'μ': 'u', 'с': 'c', 'ѕ': 's', 'ʐ': 'z', 'п': 'n', 'м': 'm', 'ω': 'w', 'ӏ': 'l'}


def preprocess_text(text, max_words=512, keep_head=256, keep_tail=256):
    import re
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e]', '', str(text))
    for c, r in HOMOGLYPH_MAP.items():
        text = text.replace(c, r)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-()]', '', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    w = text.split()
    if len(w) > max_words:
        text = ' '.join((w[:keep_head] + w[-keep_tail:])[:max_words])
    return text


def make_vec(kind):
    if kind == "word":
        return TfidfVectorizer(max_features=3000, ngram_range=(1, 1), min_df=1, max_df=0.9,
                               sublinear_tf=True, use_idf=True, analyzer='word', norm='l2')
    return TfidfVectorizer(max_features=20000, ngram_range=(2, 5), min_df=2, max_df=0.9,
                           sublinear_tf=True, use_idf=True, analyzer='char_wb', norm='l2')


def sinkhorn(probs, prior, iters=3000, tol=1e-6):
    p = probs.astype(np.float64).clip(1e-9)
    p /= p.sum(1, keepdims=True)
    for _ in range(iters):
        cur = p.mean(0)
        p *= prior / cur
        p /= p.sum(1, keepdims=True)
        if np.abs(cur - prior).max() < tol:
            break
    return p


def load():
    tr = pd.read_csv(os.path.join(DATA_DIR, "train_dataset.csv"))
    at = pd.read_csv(os.path.join(DATA_DIR, "train_attack_data.csv"))
    te = pd.read_csv(os.path.join(DATA_DIR, "test_dataset.csv"))
    for d in (tr, at, te):
        d["text"] = d["text"].fillna("").astype(str).apply(preprocess_text)
    tr, at = tr[tr["text"] != ""].reset_index(drop=True), at[at["text"] != ""].reset_index(drop=True)
    val_idx = (tr.groupby("label", group_keys=False)
                 .apply(lambda g: g.sample(frac=0.1, random_state=42)).index)
    return (pd.concat([tr.drop(val_idx), at]).reset_index(drop=True),
            tr.loc[val_idx].reset_index(drop=True), te)


def main():
    train, val, test = load()
    vw, vc = make_vec("word"), make_vec("char")
    X_tr = hstack([vw.fit_transform(train["text"]), vc.fit_transform(train["text"])]).tocsr()
    X_va = hstack([vw.transform(val["text"]), vc.transform(val["text"])]).tocsr()
    X_te = hstack([vw.transform(test["text"]), vc.transform(test["text"])]).tocsr()

    y_tr, y_va = train["label"].values, val["label"].values
    dtr = lgb.Dataset(X_tr, label=y_tr, weight=np.array([RATIO_W[y] for y in y_tr]))
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    model = lgb.train(PARAMS, dtr, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    p_tree_val, p_tree_te = model.predict(X_va), model.predict(X_te)
    np.save("out/tree_val.npy", p_tree_val)
    np.save("out/tree_test.npy", p_tree_te)
    w = float(np.average(y_va == p_tree_val.argmax(1), weights=TRUE_PRIOR[y_va]))
    print(f"树模型 val={w:.4f} acc={accuracy_score(y_va, p_tree_val.argmax(1)):.4f}")

    bert_path = "out/bert_test.npy"
    if not os.path.exists(bert_path):
        print(f"缺少 {bert_path}，仅输出树模型提交")
        blended = p_tree_te
    else:
        p_bert_val, p_bert_te = np.load("out/bert_val.npy"), np.load(bert_path)
        best = (0.0, -1)
        for a in np.arange(0, 1.001, 0.05):
            s = float(np.average(y_va == (a * p_bert_val + (1 - a) * p_tree_val).argmax(1),
                                 weights=TRUE_PRIOR[y_va]))
            if s > best[1]:
                best = (a, s)
        print(f"DeBERTa 权重={best[0]:.2f} 融合 val={best[1]:.4f}")
        blended = best[0] * p_bert_te + (1 - best[0]) * p_tree_te

    ids = test["ID"].values
    for t in (0.8, 0.9, 1.0):
        pred = sinkhorn(blended, (1 - t) * 0.25 + t * TRUE_PRIOR).argmax(1)
        out = f"submission_t{t:.1f}-{pred.mean():.3f}.csv"
        pd.DataFrame({"ID": ids, "pred_label": pred}).to_csv(out, index=False)
        print(f"  {out} dist={np.round(np.bincount(pred, minlength=4) / len(pred), 3)}")


if __name__ == "__main__":
    main()
