# AI 生成文本检测（SUFE NLP 课程竞赛，2025.12）

4 分类判别文本来源：human / ChatGPT / Llama / Mistral。测试文本经过对抗扰动（同形异义字、零宽字符、拼写与同义替换等 11 种）。指标为 4 类准确率，门槛 0.60。

**结果：0.770，排行榜前 10%**。最优架构为微调 DeBERTa 与字符 n-gram LightGBM 的概率集成。

## 方法

1. **数据**：干净训练集 + 全部攻击样本一并训练，以覆盖扰动分布；验证用干净数据分层留出的 10%，避免与训练文档重复。
2. **树模型分支**：字符 2-5 gram TF-IDF 20000 维 + word 1-gram 3000 维，LightGBM 4 分类、3 折平均，样本权重取测试集类别密度与训练集密度之比。
3. **语义分支**：DeBERTa-v3-base 微调，3 个随机种子集成。
4. **集成与输出**：两分支概率按 0.45 : 0.55 加权（权重在留出集上搜索），再按类别先验做 Sinkhorn 缩放。

预处理：清除零宽字符、同形异义字归一（西里尔/希腊 → 拉丁）、标点归一、小写、头尾各保留 256 词截断至 512 词。

## 提交记录

| 提交 | 均值 | 准确率 |
|---|---|---|
| `submission_blendcb-t0.8-0.983.csv` | 0.983 | **0.770** |
| `submission_gbdtchar-t0.9-0.960.csv` | 0.960 | 0.752 |
| `submission_blendwc-t0.90-0.968.csv` | 0.968 | 0.741 |
| `submission_gbdt_user-0.923.csv` | 0.923 | 0.728 |
| `submission_gbdt-0.977.csv` | 0.977 | 0.715 |
| `submission_hybrid_h-0.986.csv` | 0.986 | 0.689 |
| `submission_deberta_h-0.986.csv` | 0.986 | 0.630 |

## 结论

- **字符级特征优于词级**。同一折同一参数，字符 2-5 gram 0.874 / word 1-gram 0.833（三折 0.8763 / 0.8354）；拼写类扰动会破坏词表，字符 n-gram 仍保留局部模式。
- **验证集需自建**。竞赛提供的攻击折与训练文档同源，分数较线上高 0.06~0.09；改用干净分层留出后与线上趋势一致。
- **先验校正宜弱纠偏**。Sinkhorn 保留概率排序，t=0.8~0.9 稳定正收益；强制配额改判为负收益。校正只约束列均值，argmax 计数不随之对齐，模型概率饱和时失效。
- **两分支错误互补**。留出集上字符分支 0.9639、DeBERTa 分支 0.9526、融合 0.9770。

## 文件

- `gbdt_char.py` — 字符 + word 双特征 LightGBM 主流程
- `BERT_full.py` — DeBERTa-v3 微调与 3 种子集成
- `prior_fix.py` — 概率 → 先验校正 → 提交
- `BERT_model.py` — 冻结 CLS + TF-IDF + 统计特征 → MLP（对照方案）
- `advanced_model.py` — 早期基线

## 运行

```bash
python gbdt_char.py            # CPU，3 折约 25 分钟
python BERT_full.py            # GPU，约 40 分钟
python prior_fix.py NAME out/xxx_test.npy
```

依赖：`numpy` `pandas` `lightgbm` `scikit-learn` `scipy`；`torch` `transformers` 仅语义分支需要。
