"""DeBERTa 微调 v2：训练集 = 干净数据 + 全部攻击行（4 类都含）
验证用干净训练集分层留出的 10%，无泄漏；3 个种子集成，输出概率供先验校正。
"""
import os
import re
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoConfig, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments, DataCollatorWithPadding, set_seed)
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

MODEL_NAME = os.environ.get("MODEL_NAME", "microsoft/deberta-v3-base")
MAX_LEN = int(os.environ.get("MAX_LEN", 320))
EPOCHS = float(os.environ.get("EPOCHS", 3))
LR = float(os.environ.get("LR", 2e-5))
BS = int(os.environ.get("BS", 16))
ACCUM = int(os.environ.get("ACCUM", 2))
SEEDS = [42, 7, 2024]
TRUE_PRIOR = np.array([0.546, 0.133, 0.110, 0.211])
DATA_DIR = os.environ.get("DATA_DIR") or os.path.dirname(os.path.abspath(__file__))
os.makedirs("out", exist_ok=True)


HOMOGLYPH_MAP = {'а': 'a', 'ɑ': 'a', 'е': 'e', 'і': 'i', 'ɪ': 'i', 'о': 'o', 'υ': 'u',
                 'μ': 'u', 'с': 'c', 'ѕ': 's', 'ʐ': 'z', 'п': 'n', 'м': 'm', 'ω': 'w', 'ӏ': 'l'}


def preprocess_text(text, max_words=512, keep_head=256, keep_tail=256):
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e]', '', str(text))
    for c, r in HOMOGLYPH_MAP.items():
        text = text.replace(c, r)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-()]', '', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    words = text.split()
    if len(words) > max_words:
        text = ' '.join((words[:keep_head] + words[-keep_tail:])[:max_words])
    return text


def encode_texts(texts, tok, max_len):
    """头尾各半截断：保留开头与结尾（结论句在结尾，判别性最高）"""
    enc = tok(list(texts), add_special_tokens=False)
    budget = max_len - tok.num_special_tokens_to_add()
    head = budget // 2
    ids = [tok.build_inputs_with_special_tokens(
        seq[:head] + seq[-(budget - head):] if len(seq) > budget else seq)
        for seq in enc["input_ids"]]
    return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}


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


def sinkhorn(probs, prior, iters=200):
    p = probs.astype(np.float64).clip(1e-9)
    p /= p.sum(1, keepdims=True)
    for _ in range(iters):
        p *= prior / p.mean(0)
        p /= p.sum(1, keepdims=True)
    return p


def load():
    tr = pd.read_csv(os.path.join(DATA_DIR, "train_dataset.csv"))
    at = pd.read_csv(os.path.join(DATA_DIR, "train_attack_data.csv"))
    te = pd.read_csv(os.path.join(DATA_DIR, "test_dataset.csv"))
    for d in (tr, at, te):
        d["text"] = d["text"].fillna("").astype(str).apply(preprocess_text)
    tr = tr[tr["text"] != ""].reset_index(drop=True)
    at = at[at["text"] != ""].reset_index(drop=True)
    val_idx = (tr.groupby("label", group_keys=False)
                 .apply(lambda g: g.sample(frac=0.1, random_state=42)).index)
    val = tr.loc[val_idx].reset_index(drop=True)
    tr = tr.drop(val_idx).reset_index(drop=True)
    train = pd.concat([tr, at]).reset_index(drop=True)
    return train, val, te


def main():
    t0 = time.time()
    train, val, test = load()
    print(f"train={len(train)} (干净{len(train) - 4999}+攻击4999) val={len(val)} test={len(test)}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tr_enc = Enc(encode_texts(train["text"], tok, MAX_LEN), train["label"].tolist())
    va_enc = Enc(encode_texts(val["text"], tok, MAX_LEN), val["label"].tolist())
    te_enc = Enc(encode_texts(test["text"], tok, MAX_LEN))

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    test_probs = np.zeros((len(test), 4))
    val_probs = np.zeros((len(val), 4))

    for si, seed in enumerate(SEEDS):
        set_seed(seed)
        cfg = AutoConfig.from_pretrained(MODEL_NAME, num_labels=4,
                                        hidden_dropout_prob=0.1, attention_probs_dropout=0.1,
                                        classifier_dropout=0.1)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, config=cfg)
        args = TrainingArguments(
            output_dir=f"./out/bf{si}", per_device_train_batch_size=BS,
            per_device_eval_batch_size=BS * 4, gradient_accumulation_steps=ACCUM,
            learning_rate=LR, num_train_epochs=EPOCHS, warmup_ratio=0.06, weight_decay=0.01,
            max_grad_norm=1.0, label_smoothing_factor=0.05, lr_scheduler_type="cosine",
            logging_steps=100, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="accuracy", greater_is_better=True,
            fp16=torch.cuda.is_available() and not use_bf16, bf16=use_bf16,
            dataloader_num_workers=4, report_to="none", disable_tqdm=True, seed=seed)

        def cm(pred):
            return {"accuracy": accuracy_score(pred.label_ids, pred.predictions.argmax(-1))}

        trainer = Trainer(model=model, args=args, train_dataset=tr_enc, eval_dataset=va_enc,
                          data_collator=DataCollatorWithPadding(tok), compute_metrics=cm)
        trainer.train()
        out = trainer.predict(va_enc)
        acc = accuracy_score(out.label_ids, out.predictions.argmax(-1))
        wacc = float(np.average(out.label_ids == out.predictions.argmax(-1),
                                weights=TRUE_PRIOR[out.label_ids]))
        dist = np.bincount(out.predictions.argmax(-1), minlength=4) / len(out.label_ids)
        print(f"seed{seed} 干净val acc={acc:.4f} 先验加权={wacc:.4f} "
              f"f1={f1_score(out.label_ids, out.predictions.argmax(-1), average='weighted'):.4f} "
              f"dist={np.round(dist, 3)}")
        test_probs += torch.softmax(torch.tensor(trainer.predict(te_enc).predictions), -1).numpy()
        val_probs += torch.softmax(torch.tensor(out.predictions), -1).numpy()
        torch.save(model.state_dict(), f"./out/bert_seed{seed}.pt")
        del model, trainer
        torch.cuda.empty_cache()

    test_probs /= len(SEEDS)
    val_probs /= len(SEEDS)
    np.save("out/bert_full_test.npy", test_probs)
    np.save("out/bert_val_probs.npy", val_probs)
    np.save("out/bert_val_labels.npy", val["label"].values)
    print(f"集成验证 acc={accuracy_score(val['label'].values, val_probs.argmax(1)):.4f}")
    print(f"集成原始 mean={test_probs.argmax(1).mean():.3f} "
          f"dist={np.round(np.bincount(test_probs.argmax(1), minlength=4) / len(test_probs), 3)}")

    ids = test["ID"].values
    for t in (0.8, 0.9, 1.0):
        prior = (1 - t) * 0.25 + t * TRUE_PRIOR
        pred = sinkhorn(test_probs, prior).argmax(1)
        out = f"submission_bertfull-t{t:.1f}-{pred.mean():.3f}.csv"
        pd.DataFrame({"ID": ids, "pred_label": pred}).to_csv(out, index=False)
        print(f"  {out} dist={np.round(np.bincount(pred, minlength=4) / len(pred), 3)}")
    print(f"总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
