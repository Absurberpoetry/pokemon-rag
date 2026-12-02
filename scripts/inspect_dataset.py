#!/usr/bin/env python3
"""Spot-check Pokémon Bilingual RAG dataset quality, aliases, and eval samples."""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    kb = [json.loads(x) for x in (DATA_DIR / "pokemon_kb.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    train = [json.loads(x) for x in (DATA_DIR / "train_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ev = [json.loads(x) for x in (DATA_DIR / "eval_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    by_zh = {d["zh_name"]: d for d in kb}
    targets = [
        "烈咬陆鲨", "班基拉斯", "炽焰咆哮虎", "赛富豪", "振翼发", "坚果哑铃",
        "快龙", "气势披带", "生命宝珠", "讲究围巾", "隐形岩", "急速折返",
        "戏法空间", "黄金之躯", "威吓", "18属性相克表",
    ]
    print("=== Iconic Pokémon Slang Spot Check ===")
    for t in targets:
        d = by_zh.get(t)
        if d:
            print(f"  {t:10s} ({d['title']:18s}) | aliases={d['aliases']}")
        else:
            print(f"  {t:10s} => [MISSING]")

    print(f"\nTotal KB: {len(kb)} | Annotated with aliases: {sum(1 for d in kb if d.get('aliases'))}")
    print(f"Train pairs: {len(train)} | Eval pairs: {len(ev)}")
    print("\n=== Sample Eval Queries (first 10) ===")
    for row in ev[:10]:
        print(f"  [{row['entity_type']:9s}] {row['zh_name']} ({row['title']}) -> Q: {row['query']}")


if __name__ == "__main__":
    main()
