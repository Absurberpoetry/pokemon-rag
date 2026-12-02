# ⚡ Pokémon Bilingual RAG (`pokemon-bge-m3`)

[![License](https://img.shields.io/badge/Code%20License-PolyForm--Noncommercial--1.0.0-orange.svg)](LICENSE)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%203.0-blue.svg)](DATA_LICENSE.md)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Absurbedpoetry%2Fpokemon--bge--m3-yellow.svg)](https://huggingface.co/Absurbedpoetry/pokemon-bge-m3)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Absurbedpoetry%2Fpokemon--bilingual--rag-green.svg)](https://huggingface.co/datasets/Absurbedpoetry/pokemon-bilingual-rag)

> **面向《宝可梦》（Pokémon，全世代 Gen 1–9 至 #1025 桃歹郎）的中英双语 RAG 知识库与领域微调向量检索模型**
>
> *Bilingual (Simplified Chinese + English + Japanese terms) Pokémon RAG knowledge base (2,866 docs) & domain-fine-tuned `BAAI/bge-m3` embedding model, deeply aligned with official localization, Chinese player nicknames, and VGC/OU battle slang.*

- **全世代精粹覆盖（2,866 篇结构化双语文档）**：
  - **1,025 只全图鉴宝可梦**（#0001 妙蛙种子 ~ #1025 桃歹郎，含种族值 BST、属性、特性/隐藏特性、进化链、Mega/地区/特殊形态、双语图鉴介绍）
  - **920 个主系列招式**（属性、物理/特殊/变化、威力/命中/PP/先制度、官方中文说明 + Pokémon Showdown 精准对战判定）
  - **314 个主系列特性**（官方中文说明 + Showdown 对战机制 + 代表宝可梦）
  - **569 个对战道具**（气势披带、生命宝珠、讲究三件套、吃剩的东西、突击背心、驱劲能量、进化奇石等）
  - **38 篇核心对战机制**（精确 18×18 属性相克表、25 种性格修正表、36 篇 52Poké 简中核心对战机制攻略）
- **地道中文玩家外号 & 对战黑话对齐**：深度标注 1,577 个高频实体与机制的社区外号/旧译/黑话（如 `地龙 → 烈咬陆鲨`、`老班 → 班基拉斯`、`草钢 → 坚果哑铃`、`宇宙第一虎 → 炽焰咆哮虎`、`肥大 → 快龙`、`气腰 → 气势披带`、`命玉 → 生命宝珠`、`围巾 → 讲究围巾`、`岩钉 → 隐形岩`、`UT → 急速折返` 等）。

---

## 📊 检索效果评测（留出 434 条未见中文外号/效果反查查询 / 2,866 篇全量库）

在 Google Colab **NVIDIA L4** 上仅用 **20 分钟**（`1202.5s`，3 Epoch，`bf16`，`batch_size=32`，`MultipleNegativesRankingLoss + NO_DUPLICATES`）完成微调，完整评测见 [eval_report.json](eval_report.json)：

| 指标 | 原生 `BAAI/bge-m3` (Baseline) | 微调后 `pokemon-bge-m3` | FP16 轻量版 (`1.07 GB`) | 净提升 |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1** | 45.62% | **81.34%** | **81.34%** | **+35.72%** |
| **Recall@3** | 68.43% | **95.62%** | **95.62%** | **+27.19%** |
| **Recall@5** | 73.73% | **98.16%** | **98.16%** | **+24.43%** |
| **Recall@10** | 80.88% | **99.77%** | **99.77%** | **+18.89%** |
| **MRR@10** | 58.18% | **88.85%** | **88.85%** | **+30.67%** |

### 中文外号 / 对战黑话实测对比示例
- **「地龙的种族值、属性和隐藏特性是什么」**
  - 微调前：完全漏检（前 3 为 `地鼠 / 龙头地鼠 / 土龙弟弟`）
  - 微调后：**`烈咬陆鲨 Garchomp (0.634)` 第 1**
- **「草钢是什么属性，四倍弱什么」**
  - 微调前：完全漏检（前 3 为 `草之誓约 / 草之毛皮 / 草之宝石`）
  - 微调后：**`坚果哑铃 Ferrothorn (0.626)` 断层第 1**（第 2 名仅 `0.419`）
- **「宇宙第一虎咆哮虎是什么属性，为什么双打这么强」**
  - 微调后：**`炽焰咆哮虎 Incineroar (0.667)` 断层第 1**（第 2 名仅 `0.310`）
- **「岩钉入场扣血机制怎么算」**
  - 微调后：**`隐形岩（机制）(0.590)` 第 1 + `隐形岩 Stealth Rock (0.466)` 第 2 + `撒菱 (0.427)` 第 3**

---

## 📁 目录结构

```text
pokemon-rag/
├── LICENSE                         # 代码 PolyForm Noncommercial 1.0.0（禁止直接商用）
├── NOTICE                          # 版权与禁止直接商用声明
├── DATA_LICENSE.md                 # 数据源归属与 CC BY-NC-SA 3.0 许可声明
├── requirements.txt                # Python 依赖清单
├── huggingface/
│   ├── MODEL_CARD.md               # Hugging Face 模型卡片
│   └── DATASET_CARD.md             # Hugging Face 数据集卡片
├── scripts/
│   ├── fetch_and_build_base_kb.py  # 合并 PokéAPI + Pokémon Showdown + 52Poké 构建底库
│   ├── prepare_slang_batches.py    # 切分高频实体供外号/对战黑话领域增强
│   ├── build_dataset.py            # 合并生成知识库与对比学习训练/评测集
│   ├── train_bge_m3_colab.py       # BAAI/bge-m3 对比学习微调、前后评测与 FP16 导出
│   └── publish_to_hf.py            # 一键发布模型与数据集到 Hugging Face Hub
└── data/
    ├── pokemon_kb.jsonl            # 2,866 篇结构化中英双语 RAG 知识库
    ├── pokemon_kb_bundle.md        # 单文件 Markdown 知识库（可直接导入聊天机器人）
    ├── train_pairs.jsonl           # 对比学习训练问答对
    ├── eval_pairs.jsonl            # 留出未见中文黑话评测集
    └── annotated_batches/          # 中文外号与对战黑话领域标注源文件
```

---

## 🚀 快速使用

```python
import json
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Absurbedpoetry/pokemon-bge-m3")
kb = [json.loads(line) for line in open("data/pokemon_kb.jsonl", encoding="utf-8")]

doc_embs = model.encode([d["text"] for d in kb], normalize_embeddings=True, batch_size=32)
q_emb = model.encode(["地龙的种族值和隐藏特性是什么？"], normalize_embeddings=True)[0]

top3 = np.argsort(-(doc_embs @ q_emb))[:3]
for idx in top3:
    print(kb[idx]["zh_name"], kb[idx]["title"], f"{float(doc_embs[idx] @ q_emb):.3f}")
```

---

## ⚖️ 开源与版权许可（禁止直接商用）

- **本项目全部代码、训练脚本与领域微调权重**：采用 **[PolyForm Noncommercial License 1.0.0](LICENSE)**（SPDX: `PolyForm-Noncommercial-1.0.0`，详见 [NOTICE](NOTICE)），允许个人学习、研究与非商业分享，**未经版权方书面授权禁止任何直接商业使用、收费部署或转售**。
- **知识库纯文本数据**：整合自 [神奇宝贝百科 52Poké](https://wiki.52poke.com)（`CC BY-NC-SA 3.0`）、[Pokémon Showdown](https://github.com/smogon/pokemon-showdown)（`MIT`）与 [PokéAPI](https://github.com/PokeAPI/pokeapi)（`BSD-3-Clause`），衍生纯文本库统一遵循 **[CC BY-NC-SA 3.0](DATA_LICENSE.md)**，**不包含任何官方游戏美术图片、精灵贴图或音频资产**。
