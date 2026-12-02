---
language:
- zh
- en
license: cc-by-nc-sa-3.0
task_categories:
- feature-extraction
- question-answering
- text-retrieval
size_categories:
- 1K<n<10K
tags:
- pokemon
- pokedex
- rag
- bilingual
- chinese
- gaming
- retrieval
configs:
- config_name: knowledge_base
  data_files:
  - split: train
    path: data/pokemon_kb.jsonl
- config_name: retrieval_pairs
  data_files:
  - split: train
    path: data/train_pairs.jsonl
  - split: test
    path: data/eval_pairs.jsonl
---

# ⚡ Pokémon Bilingual RAG Dataset (`pokemon-bilingual-rag`)

> **Comprehensive Gen 1–9 Bilingual (Simplified Chinese + English + Japanese terms) Pokémon RAG Knowledge Base & Contrastive Retrieval Dataset.**

## 📦 Dataset Summary

- **`knowledge_base` (`data/pokemon_kb.jsonl`) — 2,866 Structured Bilingual Documents**:
  - **1,025 Pokémon Species** (#0001 Bulbasaur ~ #1025 Pecharunt): 简中/繁中/日文/英文官译、社区外号/对战黑话、属性、特性与隐藏特性、六维种族值与总和 BST、进化链、主要形态/Mega/地区形态、中英双语图鉴介绍
  - **920 Main-Series Moves**: 属性、物理/特殊/变化、威力/命中/PP/先制度、官方中文说明、Showdown 对战判定与中文简称
  - **314 Main-Series Abilities**: 官方中文说明、Showdown 判定机制、代表宝可梦与中文对战简称
  - **569 Competitive Battle Items**: 官方中文说明、Showdown 对战效果与中文黑话（气腰、命玉、围巾、剩饭、背心等）
  - **38 Core Battle Mechanics**: 精确 18×18 属性相克表、25 种性格修正表及 36 篇 52Poké 核心对战机制攻略
- **`retrieval_pairs` (`data/train_pairs.jsonl` / `data/eval_pairs.jsonl`)**: Contrastive training & held-out unseen Chinese slang/natural evaluation pairs.
- **`data/pokemon_kb_bundle.md`**: Single Markdown bundle ready for direct import into RAG chatbots.

## 🚀 Quickstart

```python
from datasets import load_dataset

kb = load_dataset("Absurbedpoetry/pokemon-bilingual-rag", "knowledge_base", split="train")
pairs = load_dataset("Absurbedpoetry/pokemon-bilingual-rag", "retrieval_pairs")
print(len(kb), len(pairs["train"]), len(pairs["test"]))
```

## 🔗 Related Resources

- **Fine-Tuned Model**: [`Absurbedpoetry/pokemon-bge-m3`](https://huggingface.co/Absurbedpoetry/pokemon-bge-m3)
- **Code & Pipeline**: [https://github.com/Absurberpoetry/pokemon-rag](https://github.com/Absurberpoetry/pokemon-rag)

## ⚖️ License & Attribution (Non-Commercial Only / 禁止直接商用)

- **Plain-Text Data**: Combined from [52Poké Wiki](https://wiki.52poke.com) (`CC BY-NC-SA 3.0`), [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) (`MIT`), and [PokéAPI](https://github.com/PokeAPI/pokeapi) (`BSD-3-Clause`); derivative text released under **[CC BY-NC-SA 3.0](DATA_LICENSE.md)**. Zero official game artwork/sprites/audio included.
- **Code & Scripts**: Licensed under **[PolyForm Noncommercial License 1.0.0](LICENSE)**. Direct commercial use without prior written permission is prohibited.
