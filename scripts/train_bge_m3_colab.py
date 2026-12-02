#!/usr/bin/env python3
"""Fine-tune BAAI/bge-m3 on the Pokémon Bilingual RAG dataset (Google Colab L4 / A100).

Evaluates Recall@1/3/5/10 and MRR@10 BEFORE and AFTER fine-tuning + FP16 export verification.
Code License: PolyForm-Noncommercial-1.0.0
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_retrieval(
    model: SentenceTransformer,
    kb_docs: list[dict[str, Any]],
    eval_pairs: list[dict[str, Any]],
    *,
    label: str = "",
) -> dict[str, Any]:
    doc_ids = [d["id"] for d in kb_docs]
    doc_texts = [d["text"] for d in kb_docs]
    queries = [e["query"] for e in eval_pairs]
    gold_ids = [e["doc_id"] for e in eval_pairs]

    doc_embs = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q_embs = model.encode(queries, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    scores = np.matmul(q_embs, doc_embs.T)

    r1 = r3 = r5 = r10 = 0
    mrr10 = 0.0
    n = len(eval_pairs)
    for i, gid in enumerate(gold_ids):
        ranked_idx = np.argsort(-scores[i])[:10]
        ranked_ids = [doc_ids[idx] for idx in ranked_idx]
        if gid in ranked_ids[:1]:
            r1 += 1
        if gid in ranked_ids[:3]:
            r3 += 1
        if gid in ranked_ids[:5]:
            r5 += 1
        if gid in ranked_ids[:10]:
            r10 += 1
            mrr10 += 1.0 / (ranked_ids.index(gid) + 1)

    metrics = {
        "recall@1": round(r1 / max(1, n), 4),
        "recall@3": round(r3 / max(1, n), 4),
        "recall@5": round(r5 / max(1, n), 4),
        "recall@10": round(r10 / max(1, n), 4),
        "mrr@10": round(mrr10 / max(1, n), 4),
        "num_eval_queries": n,
        "num_corpus_docs": len(kb_docs),
    }
    print(f"\n=== [{label}] Eval Metrics ({n} queries / {len(kb_docs)} docs) ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:10s}: {v * 100:.2f}%")
    return metrics


def run_demo_queries(model: SentenceTransformer, kb_docs: list[dict[str, Any]], label: str) -> None:
    demo_qs = [
        "地龙的种族值、属性和隐藏特性是什么",
        "宇宙第一虎咆哮虎是什么属性，为什么双打这么强",
        "满血被一击必杀能留1点血的对战道具叫什么",
        "草钢是什么属性，四倍弱什么",
        "赛富豪的特性为什么免疫所有变化招式",
        "岩钉入场扣血机制怎么算",
        "固执和爽朗性格分别加减哪项能力",
        "围巾和命玉分别有什么副作用",
    ]
    doc_embs = model.encode([d["text"] for d in kb_docs], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q_embs = model.encode(demo_qs, normalize_embeddings=True, show_progress_bar=False)
    scores = np.matmul(q_embs, doc_embs.T)
    print(f"\n=== [{label}] Chinese Pokémon Slang Spot Check ===")
    for i, q in enumerate(demo_qs):
        top3 = np.argsort(-scores[i])[:3]
        hits = [f"{kb_docs[j]['zh_name']}({kb_docs[j]['title']})={scores[i, j]:.3f}" for j in top3]
        print(f"  Q: {q}\n     -> {' | '.join(hits)}")


def main(
    data_dir: str = "./data",
    output_dir: str = "./output/pokemon-bge-m3",
    base_model: str = "BAAI/bge-m3",
    epochs: int = 3,
    lr: float = 2e-5,
) -> None:
    dpath = Path(data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    kb_docs = load_jsonl(dpath / "pokemon_kb.jsonl")
    train_rows = load_jsonl(dpath / "train_pairs.jsonl")
    eval_rows = load_jsonl(dpath / "eval_pairs.jsonl")
    print(f"Loaded KB={len(kb_docs)}, Train={len(train_rows)}, Eval={len(eval_rows)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        batch_size = 32 if vram_gb >= 20 else 16
        grad_accum = 1 if batch_size == 32 else 2
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | batch_size={batch_size} | bf16={use_bf16}")
    else:
        batch_size, grad_accum = 8, 4

    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = 512

    before_metrics = evaluate_retrieval(model, kb_docs, eval_rows, label="BEFORE Fine-tuning")
    run_demo_queries(model, kb_docs, label="BEFORE")

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_ds = Dataset.from_dict(
        {
            "anchor": [r["query"] for r in train_rows],
            "positive": [r["positive"] for r in train_rows],
        }
    )
    total_steps = max(1, (len(train_rows) // (batch_size * grad_accum)) * epochs)
    warmup_steps = max(10, int(total_steps * 0.1))

    loss = MultipleNegativesRankingLoss(model=model)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=warmup_steps,
        bf16=use_bf16,
        fp16=(device == "cuda" and not use_bf16),
        gradient_checkpointing=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
    )

    t0 = time.monotonic()
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, loss=loss)
    trainer.train()
    elapsed = time.monotonic() - t0
    print(f"\nTraining finished in {elapsed:.1f}s!")

    final_dir = out / "model"
    model.save_pretrained(str(final_dir))

    after_metrics = evaluate_retrieval(model, kb_docs, eval_rows, label="AFTER Fine-tuning")
    run_demo_queries(model, kb_docs, label="AFTER")

    # Export lossless FP16 lightweight weights (~1.07 GB)
    fp16_dir = out / "model-fp16"
    model.half()
    model.save_pretrained(str(fp16_dir))
    fp16_metrics = evaluate_retrieval(model, kb_docs, eval_rows, label="AFTER FP16")
    size_mb = round(sum(p.stat().st_size for p in fp16_dir.rglob("*") if p.is_file()) / (1024 * 1024), 1)

    report = {
        "base_model": base_model,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_seconds": round(elapsed, 1),
        "before": before_metrics,
        "after": after_metrics,
        "after_fp16": {**fp16_metrics, "size_mb": size_mb},
    }
    (out / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved eval_report.json ->", out / "eval_report.json")


if __name__ == "__main__":
    main()
