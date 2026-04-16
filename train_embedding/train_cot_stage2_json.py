#!/usr/bin/env python
"""
Train Qwen3-VL-Embedding (LoRA / contrastive) on stage2 JSON exports:
  query  <- stage2_generated_description (or override via --query_key)
  label  <- predicate (or override via --label_key)

JSON format: { "summary": {...}, "results": [ { "image_id", "predicate", "stage2_generated_description", ... }, ... ] }

Reuses train_cot.train_loop by replacing ContrastiveDataset with Stage2ContrastiveDataset.

Supports --lora_adapter_path to continue from a PEFT adapter saved by train_cot.py
(e.g. output_dir/best_model or checkpoint-step*/).

Default validation JSON is auto_base_val_3000_stage2_qwen3vl30b.json; each epoch logs val/loss
to wandb unless --no_wandb. Use --eval_steps N for additional val/loss during training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset

# Local train_cot (same directory)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import train_cot as tc  # noqa: E402

# Default checkpoint root for supervised / contrastive LoRA runs
DEFAULT_OUTPUT_DIR = (
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/model-supervised-tune-embedding-30b-3k-swift-pooling"
)

# Continue from this PEFT adapter unless --lora_adapter_path "" (empty) for fresh LoRA
DEFAULT_LORA_ADAPTER_PATH = (
    ""
)

DEFAULT_TRAIN_JSON_PATH = (
    "/public/home/wangby2025/plusLab/data/vg/stage3/stage2_data/qwen3vl-30B/auto_base_val_3000_stage2_qwen3vl30b.json"
)

DEFAULT_VAL_JSON_PATH = (
    "/public/home/wangby2025/plusLab/data/vg/stage3/stage2_data/qwen3vl-30B/auto_base_train_300_stage2_qwen3vl30b.json"
)


class Stage2ContrastiveDataset(Dataset):
    """
    Same batch layout as train_cot.ContrastiveDataset; reads keys from stage2 export JSON.
    """

    def __init__(
        self,
        json_path: str,
        use_image: bool = False,
        image_dir: Optional[str] = None,
        query_key: str = "stage2_generated_description",
        label_key: str = "predicate",
        results_key: str = "results",
    ):
        with open(json_path, "r") as f:
            data = json.load(f)

        raw_samples = data if isinstance(data, list) else data.get(results_key, [])

        self.samples: List[Dict[str, Any]] = []
        filtered_count = 0
        for sample in raw_samples:
            query = sample.get(query_key, "")
            label = sample.get(label_key, "")
            if isinstance(query, str):
                query = query.strip()
            else:
                query = str(query).strip() if query is not None else ""
            if isinstance(label, str):
                label = label.strip()
            else:
                label = str(label).strip() if label is not None else ""
            if query and label:
                self.samples.append(sample)
            else:
                filtered_count += 1

        self.use_image = use_image
        self.image_dir = image_dir
        self.query_key = query_key
        self.label_key = label_key

        print(f"Loaded {len(raw_samples)} rows from {json_path}")
        if filtered_count > 0:
            print(f"⚠️  Filtered out {filtered_count} samples with empty query or label")
        print(f"Using {len(self.samples)} valid samples (query={query_key!r}, label={label_key!r})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        q = sample.get(self.query_key, "")
        l = sample.get(self.label_key, "")
        if not q or not l:
            raise ValueError(f"Missing query or label for sample index {idx}")

        query = q.strip() if isinstance(q, str) else str(q).strip()
        label = l.strip() if isinstance(l, str) else str(l).strip()

        query_image = None
        label_image = None
        if self.use_image and self.image_dir:
            image_id = sample.get("image_id", "")
            if image_id != "":
                possible_extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
                for ext in possible_extensions:
                    image_path = os.path.join(self.image_dir, f"{image_id}{ext}")
                    if os.path.exists(image_path):
                        query_image = image_path
                        label_image = image_path
                        break

        return {
            "query_text": query,
            "label_text": label,
            "query_image": query_image,
            "label_image": label_image,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Contrastive LoRA training on stage2 JSON (description -> predicate)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B",
        help="Base Qwen3-VL-Embedding model directory",
    )
    parser.add_argument(
        "--train_json_path",
        type=str,
        default=DEFAULT_TRAIN_JSON_PATH,
        help="Training JSON (with results[] or top-level list)",
    )
    parser.add_argument(
        "--val_json_path",
        type=str,
        default=DEFAULT_VAL_JSON_PATH,
        help=(
            "Validation JSON (same schema as train). Pass '' to skip validation. "
            f"(default: {DEFAULT_VAL_JSON_PATH})"
        ),
    )
    parser.add_argument("--query_key", type=str, default="stage2_generated_description")
    parser.add_argument("--label_key", type=str, default="predicate")
    parser.add_argument("--results_key", type=str, default="results")
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--use_image", action="store_true", default=False)

    parser.add_argument(
        "--lora_adapter_path",
        type=str,
        default=DEFAULT_LORA_ADAPTER_PATH,
        help=(
            "PEFT adapter dir to load and continue training. "
            "Pass empty string '' to train a new LoRA from scratch. "
            f"(default: {DEFAULT_LORA_ADAPTER_PATH})"
        ),
    )
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--lora_target_modules", type=str, default=None)

    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Where to save best_model/, final/, etc. (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--pooling", type=str, default="swift", choices=["mean", "last", "swift"])
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=200)

    parser.add_argument(
        "--no_wandb",
        action="store_true",
        default=False,
        help="Disable Weights & Biases (wandb is on by default for this script).",
    )
    parser.add_argument("--wandb_project", type=str, default="qwen3vl_stage2_json_lora")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"])

    parser.add_argument("--use_ddp", action="store_true")
    parser.add_argument("--ddp_backend", type=str, default="nccl")
    parser.add_argument("--find_unused_parameters", action="store_true")
    parser.add_argument("--show_progress_bar", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Empty --lora_adapter_path means train fresh LoRA (same as train_cot's None)
    if args.lora_adapter_path is not None and not str(args.lora_adapter_path).strip():
        args.lora_adapter_path = None

    # Empty --val_json_path disables the validation loader
    if args.val_json_path is not None and not str(args.val_json_path).strip():
        args.val_json_path = None

    use_wandb = not args.no_wandb

    lora_target_modules = None
    if args.lora_target_modules:
        lora_target_modules = [m.strip() for m in args.lora_target_modules.split(",")]

    def make_dataset(json_path: str, use_image: bool, image_dir: Optional[str]):
        return Stage2ContrastiveDataset(
            json_path=json_path,
            use_image=use_image,
            image_dir=image_dir,
            query_key=args.query_key,
            label_key=args.label_key,
            results_key=args.results_key,
        )

    # Bind dataset factory so train_loop uses stage2 schema without editing train_cot further.
    original_contrastive = tc.ContrastiveDataset

    class _PatchedContrastiveDataset(Dataset):
        def __init__(self, json_path: str, use_image: bool = False, image_dir: Optional[str] = None):
            self._ds = make_dataset(json_path, use_image, image_dir)

        def __len__(self) -> int:
            return len(self._ds)

        def __getitem__(self, idx: int):
            return self._ds[idx]

    tc.ContrastiveDataset = _PatchedContrastiveDataset

    try:
        tc.train_loop(
            model_path=args.model_path,
            train_json_path=args.train_json_path,
            val_json_path=(args.val_json_path or ""),
            output_dir=args.output_dir,
            use_image=args.use_image,
            image_dir=args.image_dir,
            lora_adapter_path=args.lora_adapter_path,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_target_modules=lora_target_modules,
            temperature=args.temperature,
            pooling=args.pooling,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            use_wandb=use_wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            wandb_mode=args.wandb_mode,
            use_ddp=args.use_ddp,
            ddp_backend=args.ddp_backend,
            find_unused_parameters=args.find_unused_parameters,
            show_progress_bar=args.show_progress_bar,
            gradient_checkpointing=args.gradient_checkpointing,
        )
    finally:
        tc.ContrastiveDataset = original_contrastive


if __name__ == "__main__":
    main()
