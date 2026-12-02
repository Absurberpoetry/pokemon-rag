#!/usr/bin/env python3
"""Merge base Pokémon KB (`data/pokemon_base_raw.json`, 2,866 docs) with Chinese nickname/battle-slang
annotations (`data/annotated_batches/annotated_batch_*.json`) into:
1. `data/pokemon_kb.jsonl` + `data/pokemon_kb_bundle.md`
2. `data/train_pairs.jsonl` (contrastive training pairs for BAAI/bge-m3)
3. `data/eval_pairs.jsonl` (stratified unseen Chinese/slang benchmark)
4. `data/pokemon_colab_bundle.json.gz` (compact gzipped transfer bundle)

Code License: PolyForm-Noncommercial-1.0.0
Data License: CC BY-NC-SA 3.0
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ANNOT_DIR = DATA_DIR / "annotated_batches"


def build_final_doc_text(raw: dict[str, Any], aliases: list[str]) -> str:
    base = (raw.get("base_text") or "").strip()
    lines = base.splitlines()
    if aliases and len(lines) >= 2:
        alias_line = f"- 社区外号/对战黑话: {'、'.join(aliases)}"
        # Insert right after title + 类别 line
        insert_pos = 2 if len(lines) >= 2 else 1
        if not any("社区外号" in ln for ln in lines[:6]):
            lines.insert(insert_pos, alias_line)
    lines.append("")
    lines.append(f"来源: {raw['source_url']} (CC BY-NC-SA 3.0 / PokéAPI BSD-3 / Showdown MIT)")
    return "\n".join(lines).strip()


def make_deterministic_queries(raw: dict[str, Any], aliases: list[str]) -> list[str]:
    et = raw["entity_type"]
    zh = raw["zh_name"]
    en = raw["title"]
    qs: list[str] = []

    if et == "Pokemon":
        qs.append(f"{zh}的种族值、属性和特性是什么？")
        if en and en != zh:
            qs.append(f"What are {en}'s base stats, types, and abilities in Pokemon?")
    elif et == "Move":
        qs.append(f"宝可梦招式「{zh}」的威力、属性和效果是什么？")
        if en and en != zh:
            qs.append(f"What does the Pokemon move {en} do?")
    elif et == "Ability":
        qs.append(f"宝可梦特性「{zh}」在对战中有什么效果？")
        if en and en != zh:
            qs.append(f"What does the Pokemon ability {en} do?")
    elif et == "Item":
        qs.append(f"宝可梦道具「{zh}」携带后有什么效果？")
        if en and en != zh:
            qs.append(f"What does the held item {en} do in Pokemon?")
    else:
        qs.append(f"宝可梦对战机制「{zh}」的详细规则是什么？")

    if aliases:
        first_alias = aliases[0]
        if first_alias != zh and first_alias.lower() != en.lower():
            qs.append(f"宝可梦里的「{first_alias}」指的是什么，有什么效果或特点？")

    # Deduplicate while preserving order
    dedup: list[str] = []
    for q in qs:
        q = q.strip()
        if q and q not in dedup:
            dedup.append(q)
    return dedup


def main() -> None:
    raw_docs: list[dict[str, Any]] = json.loads((DATA_DIR / "pokemon_base_raw.json").read_text(encoding="utf-8"))
    ann_map: dict[str, dict[str, Any]] = {}
    batch_files = sorted(ANNOT_DIR.glob("annotated_batch_*.json"))
    for bf in batch_files:
        arr = json.loads(bf.read_text(encoding="utf-8"))
        for item in arr:
            if isinstance(item, dict) and item.get("id"):
                ann_map[str(item["id"])] = item

    print(f"Loaded {len(raw_docs)} base docs, {len(ann_map)} slang-enriched annotations from {len(batch_files)} files")

    rng = random.Random(42)
    kb_records: list[dict[str, Any]] = []
    train_pairs: list[dict[str, Any]] = []
    eval_pairs: list[dict[str, Any]] = []

    for raw in raw_docs:
        ann = ann_map.get(raw["id"], {})
        aliases = [str(a).strip() for a in (ann.get("aliases") or []) if str(a).strip()]
        doc_text = build_final_doc_text(raw, aliases)

        kb_records.append(
            {
                "id": raw["id"],
                "entity_type": raw["entity_type"],
                "title": raw["title"],
                "zh_name": raw["zh_name"],
                "aliases": aliases,
                "text": doc_text,
                "source_url": raw["source_url"],
                "license": "CC BY-NC-SA 3.0",
            }
        )

        # Collect LLM natural/slang queries (highest eval value!) + deterministic bilingual queries
        llm_qs = [str(q).strip() for q in (ann.get("queries") or []) if str(q).strip()]
        det_qs = make_deterministic_queries(raw, aliases)

        doc_train_qs: list[str] = []
        doc_eval_q: str | None = None

        # Hold out 1 unseen LLM Chinese slang/natural query from ~28% of annotated entities (~420 eval queries)
        # while ensuring the card STILL has >= 2 training queries (including other LLM/alias queries)
        if len(llm_qs) >= 2 and rng.random() < 0.28:
            hold_idx = rng.randrange(len(llm_qs))
            doc_eval_q = llm_qs.pop(hold_idx)

        seen_q: set[str] = set()
        if doc_eval_q:
            seen_q.add(doc_eval_q)
            eval_pairs.append(
                {
                    "doc_id": raw["id"],
                    "entity_type": raw["entity_type"],
                    "title": raw["title"],
                    "zh_name": raw["zh_name"],
                    "query": doc_eval_q,
                    "positive": doc_text,
                }
            )

        for q in llm_qs + det_qs:
            if q and q not in seen_q:
                seen_q.add(q)
                doc_train_qs.append(q)

        # Keep up to 3 queries per doc for balanced epoch length (~6,500-7,500 pairs -> ~12 min on L4!)
        for q in doc_train_qs[:3]:
            train_pairs.append(
                {
                    "doc_id": raw["id"],
                    "entity_type": raw["entity_type"],
                    "title": raw["title"],
                    "zh_name": raw["zh_name"],
                    "query": q,
                    "positive": doc_text,
                }
            )

    rng.shuffle(train_pairs)
    rng.shuffle(eval_pairs)

    with (DATA_DIR / "pokemon_kb.jsonl").open("w", encoding="utf-8") as fh:
        for r in kb_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (DATA_DIR / "train_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for r in train_pairs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (DATA_DIR / "eval_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for r in eval_pairs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    (DATA_DIR / "pokemon_kb_bundle.md").write_text(
        "\n\n---\n\n".join(r["text"] for r in kb_records), encoding="utf-8"
    )

    # Compact Colab bundle (KB + query indices only -> ~1 MB gzip!)
    payload = {
        "kb": kb_records,
        "train_idx": [{"doc_id": r["doc_id"], "query": r["query"]} for r in train_pairs],
        "eval_idx": [{"doc_id": r["doc_id"], "query": r["query"]} for r in eval_pairs],
    }
    gz_bytes = gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), compresslevel=9)
    (DATA_DIR / "pokemon_colab_bundle.json.gz").write_bytes(gz_bytes)

    ev_by_type: dict[str, int] = {}
    for e in eval_pairs:
        ev_by_type[e["entity_type"]] = ev_by_type.get(e["entity_type"], 0) + 1

    print(f"Saved KB: {len(kb_records)} docs -> data/pokemon_kb.jsonl")
    print(f"Saved Train pairs: {len(train_pairs)} -> data/train_pairs.jsonl")
    print(f"Saved Eval pairs: {len(eval_pairs)} ({ev_by_type}) -> data/eval_pairs.jsonl")
    print(f"Saved Colab bundle: {len(gz_bytes)/1024:.1f} KB -> data/pokemon_colab_bundle.json.gz")


if __name__ == "__main__":
    main()
