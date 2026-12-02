#!/usr/bin/env python3
"""Publish Pokémon Bilingual RAG Dataset and Fine-Tuned BGE-M3 FP16 Model to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent


def publish_dataset(api: HfApi, repo_id: str, namespace: str) -> None:
    print(f"=== Publishing Dataset -> https://huggingface.co/datasets/{repo_id} ===")
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

    with tempfile.TemporaryDirectory(prefix="pokemon_hf_ds_") as tmp:
        stage = Path(tmp)
        card = (ROOT / "huggingface" / "DATASET_CARD.md").read_text(encoding="utf-8")
        card = card.replace("Absurbedpoetry/", f"{namespace}/")
        (stage / "README.md").write_text(card, encoding="utf-8")

        for fname in ("LICENSE", "NOTICE", "DATA_LICENSE.md", "eval_report.json"):
            src = ROOT / fname
            if src.exists():
                shutil.copy2(src, stage / fname)

        data_dst = stage / "data"
        data_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("pokemon_kb.jsonl", "pokemon_kb_bundle.md", "train_pairs.jsonl", "eval_pairs.jsonl"):
            shutil.copy2(ROOT / "data" / fname, data_dst / fname)

        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Release Pokémon Bilingual RAG Dataset (2,866 docs, Gen 1-9 + battle slang)",
        )
    print(f"Dataset published: https://huggingface.co/datasets/{repo_id}")


def publish_model(api: HfApi, repo_id: str, namespace: str, model_dir: Path) -> None:
    if not (model_dir / "modules.json").exists():
        raise FileNotFoundError(f"Invalid SentenceTransformer model dir: {model_dir}")

    print(f"=== Publishing Model -> https://huggingface.co/{repo_id} ===")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    card = (ROOT / "huggingface" / "MODEL_CARD.md").read_text(encoding="utf-8")
    card = card.replace("Absurbedpoetry/", f"{namespace}/")

    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["README.md"],
        commit_message="Upload fine-tuned pokemon-bge-m3 FP16 weights",
    )
    with tempfile.TemporaryDirectory(prefix="pokemon_hf_meta_") as tmp:
        meta = Path(tmp)
        (meta / "README.md").write_text(card, encoding="utf-8")
        for fname in ("LICENSE", "NOTICE", "DATA_LICENSE.md", "eval_report.json"):
            src = ROOT / fname
            if src.exists():
                shutil.copy2(src, meta / fname)
        api.upload_folder(
            folder_path=str(meta),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add Model Card, PolyForm-Noncommercial-1.0.0 LICENSE, NOTICE, and eval_report.json",
        )
    print(f"Model published: https://huggingface.co/{repo_id}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="")
    parser.add_argument("--dataset-name", default="pokemon-bilingual-rag")
    parser.add_argument("--model-name", default="pokemon-bge-m3")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    who = api.whoami()
    ns = args.namespace.strip() or who["name"]
    print(f"Authenticated on Hugging Face as: {who['name']} (publishing under: {ns})")

    if not args.skip_dataset:
        publish_dataset(api, f"{ns}/{args.dataset_name}", ns)
    if not args.skip_model:
        if not args.model_dir:
            raise ValueError("Pass --model-dir pointing to pokemon-bge-m3-fp16 (or --skip-model)")
        publish_model(api, f"{ns}/{args.model_name}", ns, Path(args.model_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
