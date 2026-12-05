"""最终方案：字符 + word TF-IDF LightGBM 与微调 DeBERTa 的概率融合 + 先验校正
    python combine.py              # 全流程（需 GPU，DeBERTa 3 种子微调）
    python combine.py --tree-only  # 只跑树模型分支
DeBERTa 概率缓存在 out/bert_*.npy，存在即复用。
"""
import os
import re
import sys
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

MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LEN, EPOCHS, LR, BS, ACCUM = 320, 3, 2e-5, 16, 2
SEEDS = [42, 7, 2024]
HOMOGLYPH_MAP = {'а': 'a', 'ɑ': 'a', 'е': 'e', 'і': 'i', 'ɪ': 'i', 'о': 'o', 'υ': 'u',
                 'μ': 'u', 'с': 'c', 'ѕ': 's', 'ʐ': 'z', 'п': 'n', 'м': 'm', 'ω': 'w', 'ӏ': 'l'}


def preprocess_text(text, max_words=512, keep_head=256, keep_tail=256):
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


def train_tree(train, val, test):
    vw, vc = make_vec("word"), make_vec("char")
    X_tr = hstack([vw.fit_transform(train["text"]), vc.fit_transform(train["text"])]).tocsr()
    X_va = hstack([vw.transform(val["text"]), vc.transform(val["text"])]).tocsr()
    X_te = hstack([vw.transform(test["text"]), vc.transform(test["text"])]).tocsr()
    y_tr = train["label"].values
    dtr = lgb.Dataset(X_tr, label=y_tr, weight=np.array([RATIO_W[y] for y in y_tr]))
    dva = lgb.Dataset(X_va, label=val["label"].values, reference=dtr)
    model = lgb.train(PARAMS, dtr, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    p_va, p_te = model.predict(X_va), model.predict(X_te)
    print(f"树模型 val={np.average(val['label'].values == p_va.argmax(1), weights=TRUE_PRIOR[val['label'].values]):.4f} "
          f"iter={model.best_iteration}")
    return p_va, p_te


def encode_texts(texts, tok, max_len):
    enc = tok(list(texts), add_special_tokens=False)
    budget = max_len - tok.num_special_tokens_to_add()
    head = budget // 2
    ids = [tok.build_inputs_with_special_tokens(
        seq[:head] + seq[-(budget - head):] if len(seq) > budget else seq)
        for seq in enc["input_ids"]]
    return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}


def make_dataset_cls():
    from torch.utils.data import Dataset

    class Enc(Dataset):
        def __init__(self, enc, labels=None):
            self.enc, self.labels = enc, labels

        def __len__(self):
            return len(self.enc["input_ids"])

        def __getitem__(self, i):
            item = {k: self.enc[k][i] for k in self.enc}
            if self.labels is not None:
                item["labels"] = int(self.labels[i])
            return item

    return Enc


def train_bert(train, val, test):
    import torch
    from transformers import (AutoTokenizer, AutoConfig, AutoModelForSequenceClassification,
                              Trainer, TrainingArguments, DataCollatorWithPadding, set_seed)
    Tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    Enc = make_dataset_cls()
    tr_enc = Enc(encode_texts(train["text"], Tok, MAX_LEN), train["label"].tolist())
    va_enc = Enc(encode_texts(val["text"], Tok, MAX_LEN), val["label"].tolist())
    te_enc = Enc(encode_texts(test["text"], Tok, MAX_LEN))
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    p_va = np.zeros((len(val), 4))
    p_te = np.zeros((len(test), 4))

    for si, seed in enumerate(SEEDS):
        set_seed(seed)
        cfg = AutoConfig.from_pretrained(MODEL_NAME, num_labels=4, hidden_dropout_prob=0.1,
                                         attention_probs_dropout=0.1, classifier_dropout=0.1)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, config=cfg)
        args = TrainingArguments(
            output_dir=f"./out/bf{si}", per_device_train_batch_size=BS,
            per_device_eval_batch_size=BS * 4, gradient_accumulation_steps=ACCUM,
            learning_rate=LR, num_train_epochs=EPOCHS, warmup_ratio=0.06, weight_decay=0.01,
            max_grad_norm=1.0, label_smoothing_factor=0.05, lr_scheduler_type="cosine",
            logging_steps=100, eval_strategy="epoch", save_strategy="no",
            fp16=torch.cuda.is_available() and not use_bf16, bf16=use_bf16,
            dataloader_num_workers=4, report_to="none", disable_tqdm=True, seed=seed)
        trainer = Trainer(model=model, args=args, train_dataset=tr_enc, eval_dataset=va_enc,
                          data_collator=DataCollatorWithPadding(Tok))
        trainer.train()
        out = trainer.predict(va_enc)
        p_va += torch.softmax(torch.tensor(out.predictions), -1).numpy()
        p_te += torch.softmax(torch.tensor(trainer.predict(te_enc).predictions), -1).numpy()
        print(f"  seed{seed} val acc={accuracy_score(out.label_ids, out.predictions.argmax(-1)):.4f}")
        del model, trainer
        torch.cuda.empty_cache()

    p_va, p_te = p_va / len(SEEDS), p_te / len(SEEDS)
    print(f"DeBERTa 集成 val={np.average(val['label'].values == p_va.argmax(1), weights=TRUE_PRIOR[val['label'].values]):.4f}")
    return p_va, p_te


def main():
    train, val, test = load()
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    t_va, t_te = train_tree(train, val, test)

    bert_va, bert_te = "out/bert_val.npy", "out/bert_test.npy"
    tree_only = "--tree-only" in sys.argv
    if tree_only:
        b_va, b_te = None, None
    elif os.path.exists(bert_va) and os.path.exists(bert_te):
        b_va, b_te = np.load(bert_va), np.load(bert_te)
    else:
        b_va, b_te = train_bert(train, val, test)
        np.save(bert_va, b_va)
        np.save(bert_te, b_te)

    if b_va is None:
        blended = t_te
    else:
        y_va = val["label"].values
        best = (0.0, -1)
        for a in np.arange(0, 1.001, 0.05):
            s = float(np.average(y_va == (a * b_va + (1 - a) * t_va).argmax(1),
                                 weights=TRUE_PRIOR[y_va]))
            if s > best[1]:
                best = (a, s)
        print(f"DeBERTa 权重={best[0]:.2f} 融合 val={best[1]:.4f}")
        blended = best[0] * b_te + (1 - best[0]) * t_te

    ids = test["ID"].values
    for t in (0.8, 0.9, 1.0):
        pred = sinkhorn(blended, (1 - t) * 0.25 + t * TRUE_PRIOR).argmax(1)
        out = f"submission_t{t:.1f}-{pred.mean():.3f}.csv"
        pd.DataFrame({"ID": ids, "pred_label": pred}).to_csv(out, index=False)
        print(f"  {out} dist={np.round(np.bincount(pred, minlength=4) / len(pred), 3)}")


if __name__ == "__main__":
    main()
