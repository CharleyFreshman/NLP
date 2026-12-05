# AI 生成文本检测（SUFE-NLP-25-Autumn-Project-1）

4 分类判别文本来源：human / ChatGPT / Llama / Mistral。测试文本经过对抗扰动（同形异义字、零宽字符、拼写与同义替换等 11 种）。指标为 4 类准确率，门槛 0.60。

**结果：0.774**。最终架构为微调 DeBERTa 与字符 n-gram LightGBM 的概率集成，输出经类别先验校正。

## 方法

1. **数据**：干净训练集 + 全部攻击样本一并训练，以覆盖扰动分布；验证用干净数据分层留出的 10%，避免与训练文档重复。
2. **树模型分支**：字符 2-5 gram TF-IDF 20000 维，LightGBM 4 分类，留出集早停，样本权重取测试集类别密度与训练集密度之比；word 1-gram 3000 维作对照与拼接实验。
3. **语义分支**：DeBERTa-v3-base 微调，3 个随机种子集成。
4. **集成与输出**：两分支概率按 0.45 : 0.55（DeBERTa : 树）加权，再按类别先验做 Sinkhorn 缩放，强度 t=0.9。

预处理：清除零宽字符、同形异义字归一（西里尔/希腊 → 拉丁）、标点归一、小写、头尾各保留 256 词截断至 512 词。

## 提交记录

| 提交                                   | 准确率       |
| ------------------------------------ | --------- |
| `submission_treechar-t0.9-0.940.csv` | **0.774** |
| `submission_blendcb-t0.8-0.983.csv`  | 0.770     |
| `submission_treechar-t0.8-0.977.csv` | 0.766     |
| `submission_gbdtchar-t0.9-0.960.csv` | 0.752     |
| `submission_gbdt_user-0.923.csv`     | 0.728     |
| `submission_gbdt-0.977.csv`          | **0.715** |
| `submission_gbdt-0.924.csv`          | 0.697     |
| `submission_s65-0.974.csv`           | 0.679     |
| `submission_atk-0.948.csv`           | **0.668** |

## 结论

- **字符级特征优于词级**。同一折同一参数，字符 2-5 gram 0.874 / word 1-gram 0.833（三折 0.8763 / 0.8354）；拼写类扰动会破坏词表，字符 n-gram 仍保留局部模式。
- **先验校正的强度比模型选择更敏感**。同一个 0.774 的模型，t=0.8 时 0.766、t=0.9 时 0.774；纯字符单模型与融合模型的最优 t 都落在 0.9。Sinkhorn 保留概率排序，弱纠偏有正收益，强制配额改判为负收益。
- **验证集需自建**。竞赛提供的攻击折与训练文档同源，分数普遍高于线上：字符版 0.8763 / 0.752，word 版 0.8354 / 0.728，DeBERTa 早期版本偏差超过 0.2。改用干净分层留出后与线上趋势一致。
- **两分支错误互补**。留出集上树模型 0.9639、DeBERTa 0.9526、融合 0.9770。

## 文件

- `advanced_model.py` — 基线：word TF-IDF + 统计特征 + LightGBM（0.715）
- `gbdt_char.py` — word / 字符 n-gram / 两者拼接三组特征对照，只用字符特征（三折平均）即 0.752
- `combine.py` — **最终方案**：树模型分支与微调 DeBERTa 概率融合 + 先验校正（0.774）
- `archive/` — 早期版本与历史副本，不参与运行
- `上传.bat` — 提交并推送本仓库

## 运行

```bash
python advanced_model.py       # 基线
python gbdt_char.py            # word / 字符 / 拼接三组对照，CPU 约 25 分钟
python combine.py              # 全流程：树模型 + DeBERTa 微调 + 融合（GPU）
python combine.py --tree-only  # 只跑树模型分支
```

依赖：`numpy` `pandas` `lightgbm` `scikit-learn` `scipy`；`torch` `transformers` 仅语义分支需要。
