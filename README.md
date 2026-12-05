# AI Generated Text Detection (SUFE NLP Course, Dec 2025)

Kaggle 课程竞赛：给定训练集和被"攻击"过的测试集，判断文本是人写还是三种 LLM（chatgpt / mistral / llama）生成的多分类任务。

- 评估指标：分类准确率（4 类），门槛 ≥ 0.60
- 最佳提交：字符 n-gram TF-IDF + LightGBM + Sinkhorn 先验校正，准确率 **0.752**（榜一 0.768，用的是复杂神经网络）
- 单次 CPU 训练 3 折约 25 分钟

## 提交记录

| 提交 | 预测均值 | LB | 说明 |
|---|---|---|---|
| `submission_gbdtchar-t0.9-0.960.csv` | 0.960 | **0.752** | 字符 n-gram(2-5) TF-IDF + LightGBM，t=0.9 先验校正 |
| `submission_blendwc-t0.90-0.968.csv` | 0.968 | 0.741 | word 0.3 + char 0.7 融合，验证 0.8827 反而不如纯 char 的 LB |
| `submission_gbdt_user-0.923.csv` | 0.923 | 0.728 | word TF-IDF(1-gram) + LightGBM，弱先验校正 |
| `submission_gbdt-0.977.csv` | 0.977 | 0.715 | 原始版本，干净数据训练，无先验校正 |
| `submission_hybrid_h-0.986.csv` | 0.986 | 0.689 | 冻结 DeBERTa CLS + TF-IDF + 统计特征 → MLP，压满先验 |
| `submission_hybrid_h-t0.85-1.049.csv` | 1.049 | 0.673 | 同上，t=0.85 |
| `submission_deberta_h-0.986.csv` | 0.986 | 0.630 | DeBERTa-v3 端到端微调 + 配额强制对齐 |

## 待提交候选（模型更强但校准受限）

`submission_bertfull-t1.00-1.128.csv`：DeBERTa-v3 微调 v2，训练集 = 干净数据 + **全部 5000 条攻击行（4 类都含）**，早停用干净训练集分层留出的 10%，**无泄漏验证准确率 0.9170 / 先验加权 0.9392**，3 种子集成。这是全项目最强的干净验证成绩，但测试集原始预测均值 1.482，概率高度饱和——Sinkhorn 的列均值对齐全不等于 argmax 计数对齐，压到 1.128 已是极限，再往下只能强制配额。是否提交待定。

## 四条结论（按被数据打脸的顺序）

1. **字符 n-gram 是最大的单点提升**。同一折同一参数，word 1-gram 0.8325 → 字符 2-5 gram 0.8737。拼写类攻击直接破坏 word 词表，字符级 n-gram 仍保留模式。三折汇总 0.8763 vs 0.8354。但 word+char 融合（验证 0.8827）的 LB 只有 0.741，比纯 char 低 0.011——**验证集上的融合增益不可迁移**，别在泄漏 val 上选权重。
2. **验证分数不可信，量级要打折**。官方折分的 val 全是攻击样本，且是训练集文档的扰动副本（label 0 的攻击行就是训练集 human 文本加了扰动），val 与 LB 稳定差 0.06~0.09：DeBERTa val 0.8685 / LB 0.630，hybrid val 0.7356 / LB 0.689，gbdt val 0.8240 / LB 0.728。**不要用这类 val 判断模型优劣**，只能用同口径相对比较。
3. **先验只做方向性纠偏，不做强制配额**。gbdt 弱校正（均值 0.923）0.728 优于不回校正的 0.715；但按配额把均值压到真实 0.986 会惩罚过度（DeBERTa 从 0.630 更差），Sinkhorn 保留概率排序，实测更稳。
4. **训练集要不要放攻击行，取决于模型而非直觉**。gbdt 放（0.728）比不放（0.715）好；但"只给 human 加攻击、把被攻击 LLM 排除"这套思路用在 transformer 上反而把攻击痕迹学成 LLM 特征，预测均值从 0.977 飙到 1.464，LB 掉到 0.630。攻击数据的 75% 是 LLM 样本，任何模型都会把"攻击痕迹"和"LLM 文风"混在一起。

## 先验校正

测试集真实标签分布由多次提交标定为 `[0.546, 0.133, 0.110, 0.211]`（546/133/110/211，均值 0.986），远低于训练集的 0.51 human、也低于攻击数据的 0.25。

做法是 **Sinkhorn 列缩放**：迭代 `p *= prior / p.mean(0)` 让预测边缘分布逼近目标先验，再取 argmax。强度用插值控制 `prior_t = (1-t)·0.25 + t·真值`，t=0.9 效果最好；t 与均值非单调，压满会强行翻转大量样本。

## Pipeline

```
原始文本 → 反向修复攻击扰动 → 字符 n-gram(2-5) TF-IDF 20000 维
       + word 1-gram TF-IDF 3000 维 → LightGBM(4 类, 3 折平均) → Sinkhorn 校正
```

- **预处理**：清除零宽空格、同形异义字归一（西里尔/希腊 → 拉丁）、仅保留字母数字与基本标点、小写、截断 512 词（头尾各 256 保留结论句）
- **类别不平衡**：按 `测试集密度 / 训练集密度` 算样本权重传入 LightGBM
- **折分**：官方把攻击样本按 label 拆 3 折，每折含全部 label 0 + 1/3 的 label 1/2/3；训练集为干净数据 + 其余 2/3 攻击行

## 失败路线（都试过，别再走）

| 路线 | val | LB | 失败原因 |
|---|---|---|---|
| DeBERTa-v3 端到端微调（3 折集成） | 0.8685 | 0.630 | 语义模型对隐藏的 paraphrase 类攻击失效，val 虚高最严重 |
| 冻结 DeBERTa CLS + TF-IDF + 统计特征 → MLP | 0.7356 | 0.689 | 冻结特征没被任务激活，判别力不如纯 TF-IDF |
| 只给 human 加攻击 + 攻击 LLM 排除训练 | 0.7356 | 0.673 | 模型没见过被攻击的 LLM 文本 |
| 配额强制对齐 546/133/110/211 | — | 0.630 | 强迫模型改判它没把握的样本 |

## 文件

- `gbdt_char.py` — **有效路线 1**：字符 n-gram(2-5) + word 双特征，3 折训练，t=0.8/0.9/1.0 三档提交（LB 0.752）
- `BERT_full.py` — **有效路线 2**：DeBERTa-v3 微调，训练集 = 干净 + 全部攻击行，干净留出集早停，无泄漏验证 0.9170
- `BERT_model.py` — 混合架构：冻结 DeBERTa CLS + TF-IDF + 统计特征 → MLP
- `advanced_model.py` — 最初提交版本，按官方折分训练，支持类别密度加权
- `train_dataset.csv` / `train_attack_data.csv` / `test_dataset.csv` — 训练、攻击训练、测试
- `submission_*.csv` — 提交产物，文件名末尾数字为预测均值

## 运行

```bash
python gbdt_char.py     # 训练 + 出提交（CPU，约 25 分钟）
python BERT_full.py     # 微调 + 集成 + 先验校正出提交（GPU，约 40 分钟）
```

依赖：`numpy`, `pandas`, `lightgbm`, `scikit-learn`, `scipy`；`torch` + `transformers` 仅 BERT 路线需要。

## 关键特征（Top 10 分裂增益）

`because` 24033 · `would` 11971 · `is` 10106 · `get` 7374 · `not` 6969 · `additionally` 6942 · `think` 5733 · `hey` 5508 · `conclusion` 5397 · `then` 5390

小词（虚词 / 衔接词）最能区分人写 vs LLM，`because` / `would` / `additionally` 这类在 LLM 输出里密度显著更高。
