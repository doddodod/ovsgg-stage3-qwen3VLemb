#!/usr/bin/env python
"""
Train Qwen3-VL-Embedding (LoRA / contrastive) on CoT0412-style JSON exports
with multi-positive InfoNCE.

Default query:
  query <- stage2_generated_description

Default positives:
  positives <- gt_predicates

Supported JSON format:
  {
    "summary": {...},
    "results": [
      {
        "image_id": ...,
        "stage2_generated_description": "...",
        "gt_predicates": ["on", "wearing", ...]
      },
      ...
    ]
  }

Behavior:
  - supports multiple positives per query
  - removes duplicated positives inside each sample
  - normalizes positive weights in multi-positive InfoNCE
  - deduplicates label texts across the batch before encoding
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Local train_cot (same directory)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import train_cot as tc  # noqa: E402


DEFAULT_OUTPUT_DIR = (
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/"
    "model-supervised-tune-embedding-30b-cot0412-multipos"
)

DEFAULT_LORA_ADAPTER_PATH = ""

DEFAULT_TRAIN_JSON_PATH = (
    "/public/home/wangby2025/plusLab/data/vg/predcls/cot0412/"
    "base_train_3k_gt_pairs_CoT0412.json"
)

DEFAULT_VAL_JSON_PATH = (
    "/public/home/wangby2025/plusLab/data/vg/predcls/cot0412/"
    "base_val_300_gt_pairs_CoT0412.json"
)

# Multi-positive contrastive training is usually a bit less stable than the
# single-positive setup, so the defaults below trade some speed for stability.
# Effective global train batch size with 4 GPUs is:
#   per_device_train_batch_size * gradient_accumulation_steps * world_size
# With the defaults below on 4xA40 this is 8 * 2 * 4 = 64.
DEFAULT_TEMPERATURE = 0.08
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 4
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 4
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 1
DEFAULT_NUM_TRAIN_EPOCHS = 3
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_EVAL_STEPS = 100
DEFAULT_SAVE_STEPS = 200


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _normalize_positive_labels(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, str):
        candidates: Sequence[Any] = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]

    normalized: List[str] = []
    seen = set()
    for candidate in candidates:
        text = _normalize_text(candidate)
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


class MultiPositiveInfoNCELoss(nn.Module):
    """
    Multi-positive InfoNCE with normalized positive weights.

    For each query i, all labels marked in positive_mask[i] are positives.
    The positive contribution is normalized by the number of positives so that
    samples with more ground-truth predicates do not dominate the loss.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query_embeddings: torch.Tensor,
        label_embeddings: torch.Tensor,
        positive_mask: torch.Tensor,
    ) -> torch.Tensor:
        if positive_mask.ndim != 2:
            raise ValueError(
                f"positive_mask must be 2D, got shape={tuple(positive_mask.shape)}"
            )

        query_embeddings = F.normalize(query_embeddings, p=2, dim=-1)
        label_embeddings = F.normalize(label_embeddings, p=2, dim=-1)

        similarity_matrix = torch.matmul(query_embeddings, label_embeddings.t()) / self.temperature
        log_probs = F.log_softmax(similarity_matrix, dim=1)

        positive_mask = positive_mask.float()
        positive_counts = positive_mask.sum(dim=1)
        if torch.any(positive_counts <= 0):
            raise ValueError("Each query must have at least one positive label")

        normalized_positive_mask = positive_mask / positive_counts.unsqueeze(1)
        loss = -(normalized_positive_mask * log_probs).sum(dim=1).mean()
        return loss


class CoT0412MultiPositiveDataset(Dataset):
    """
    Dataset for CoT0412-style JSON with one query and multiple GT predicates.
    """

    def __init__(
        self,
        json_path: str,
        use_image: bool = False,
        image_dir: Optional[str] = None,
        query_key: str = "stage2_generated_description",
        label_key: str = "gt_predicates",
        results_key: str = "results",
    ):
        with open(json_path, "r") as f:
            data = json.load(f)

        raw_samples = data if isinstance(data, list) else data.get(results_key, [])

        self.samples: List[Dict[str, Any]] = []
        filtered_count = 0
        duplicate_positive_count = 0
        total_positive_count = 0

        for sample in raw_samples:
            query = _normalize_text(sample.get(query_key, ""))
            raw_positive_value = sample.get(label_key, [])

            raw_positive_count = 0
            if isinstance(raw_positive_value, str):
                raw_positive_count = 1 if raw_positive_value.strip() else 0
            elif isinstance(raw_positive_value, (list, tuple, set)):
                raw_positive_count = sum(1 for item in raw_positive_value if _normalize_text(item))
            elif raw_positive_value is not None:
                raw_positive_count = 1

            positive_labels = _normalize_positive_labels(raw_positive_value)

            if query and positive_labels:
                sample_copy = dict(sample)
                sample_copy["_query_text"] = query
                sample_copy["_positive_labels"] = positive_labels
                self.samples.append(sample_copy)
                total_positive_count += len(positive_labels)
                duplicate_positive_count += max(raw_positive_count - len(positive_labels), 0)
            else:
                filtered_count += 1

        self.use_image = use_image
        self.image_dir = image_dir

        print(f"Loaded {len(raw_samples)} rows from {json_path}")
        if filtered_count > 0:
            print(f"Filtered out {filtered_count} samples with empty query or positives")
        if duplicate_positive_count > 0:
            print(f"Removed {duplicate_positive_count} duplicated positives inside samples")
        print(
            f"Using {len(self.samples)} valid samples; "
            f"avg unique positives/sample = "
            f"{(total_positive_count / len(self.samples)) if self.samples else 0.0:.2f}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, sample: Dict[str, Any]) -> Optional[str]:
        if not self.use_image or not self.image_dir:
            return None

        image_id = sample.get("image_id", "")
        if image_id == "":
            return None

        possible_extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
        for ext in possible_extensions:
            image_path = os.path.join(self.image_dir, f"{image_id}{ext}")
            if os.path.exists(image_path):
                return image_path
        return None

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        query_text = sample["_query_text"]
        positive_labels = sample["_positive_labels"]
        if not query_text or not positive_labels:
            raise ValueError(f"Missing query or positives for sample index {idx}")

        query_image = self._resolve_image_path(sample)
        return {
            "query_text": query_text,
            "label_text": list(positive_labels),
            "query_image": query_image,
            # Label side stays text-only so repeated predicates can be shared across the batch.
            "label_image": None,
        }


def multi_positive_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "query_text": [item["query_text"] for item in batch],
        "label_text": [item["label_text"] for item in batch],
        "query_image": [item["query_image"] for item in batch],
        "label_image": [item["label_image"] for item in batch],
    }


class MultiPositiveQwen3VLEmbeddingModelWithLoRA(tc.Qwen3VLEmbeddingModelWithLoRA):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = MultiPositiveInfoNCELoss(temperature=self.temperature)

    def forward(
        self,
        query_texts: List[str],
        label_texts: List[List[str]],
        query_images: Optional[List[Optional[str]]] = None,
        label_images: Optional[List[Any]] = None,
    ) -> Dict[str, torch.Tensor]:
        del label_images

        if len(query_texts) != len(label_texts):
            raise ValueError(
                f"Mismatched batch sizes: len(query_texts)={len(query_texts)} "
                f"vs len(label_texts)={len(label_texts)}"
            )

        query_embeddings = self.encode_text(query_texts, query_images)

        unique_label_texts: List[str] = []
        label_to_idx: Dict[str, int] = {}
        positive_rows: List[List[int]] = []

        for positives in label_texts:
            deduped = _normalize_positive_labels(positives)
            if not deduped:
                raise ValueError("Encountered a batch item with no positive labels")

            row_indices: List[int] = []
            for label in deduped:
                label_idx = label_to_idx.get(label)
                if label_idx is None:
                    label_idx = len(unique_label_texts)
                    label_to_idx[label] = label_idx
                    unique_label_texts.append(label)
                row_indices.append(label_idx)
            positive_rows.append(row_indices)

        label_embeddings = self.encode_text(unique_label_texts, images=None)

        positive_mask = torch.zeros(
            (len(query_texts), len(unique_label_texts)),
            dtype=label_embeddings.dtype,
            device=label_embeddings.device,
        )
        for row_idx, label_indices in enumerate(positive_rows):
            positive_mask[row_idx, label_indices] = 1.0

        loss = self.loss_fn(query_embeddings, label_embeddings, positive_mask)
        return {
            "loss": loss,
            "query_emb": query_embeddings,
            "label_emb": label_embeddings,
            "positive_mask": positive_mask,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Contrastive LoRA training on CoT0412 JSON with multi-positive InfoNCE"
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
    parser.add_argument("--label_key", type=str, default="gt_predicates")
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
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--pooling", type=str, default="swift", choices=["mean", "last", "swift"])
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE,
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE,
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    )
    parser.add_argument("--num_train_epochs", type=int, default=DEFAULT_NUM_TRAIN_EPOCHS)
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--warmup_ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--max_grad_norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_steps", type=int, default=DEFAULT_EVAL_STEPS)
    parser.add_argument("--save_steps", type=int, default=DEFAULT_SAVE_STEPS)

    parser.add_argument(
        "--no_wandb",
        action="store_true",
        default=False,
        help="Disable Weights & Biases (wandb is on by default for this script).",
    )
    parser.add_argument("--wandb_project", type=str, default="qwen3vl_cot0412_multipos_lora")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default="offline",
        choices=["online", "offline", "disabled"],
    )

    parser.add_argument("--use_ddp", action="store_true")
    parser.add_argument("--ddp_backend", type=str, default="nccl")
    parser.add_argument("--find_unused_parameters", action="store_true")
    parser.add_argument("--show_progress_bar", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.lora_adapter_path is not None and not str(args.lora_adapter_path).strip():
        args.lora_adapter_path = None

    if args.val_json_path is not None and not str(args.val_json_path).strip():
        args.val_json_path = None

    use_wandb = not args.no_wandb
    lora_target_modules = None
    if args.lora_target_modules:
        lora_target_modules = [m.strip() for m in args.lora_target_modules.split(",")]

    def make_dataset(json_path: str, use_image: bool, image_dir: Optional[str]):
        return CoT0412MultiPositiveDataset(
            json_path=json_path,
            use_image=use_image,
            image_dir=image_dir,
            query_key=args.query_key,
            label_key=args.label_key,
            results_key=args.results_key,
        )

    original_dataset = tc.ContrastiveDataset
    original_collate_fn = tc.collate_fn
    original_model_cls = tc.Qwen3VLEmbeddingModelWithLoRA

    class _PatchedContrastiveDataset(Dataset):
        def __init__(self, json_path: str, use_image: bool = False, image_dir: Optional[str] = None):
            self._ds = make_dataset(json_path, use_image, image_dir)

        def __len__(self) -> int:
            return len(self._ds)

        def __getitem__(self, idx: int):
            return self._ds[idx]

    tc.ContrastiveDataset = _PatchedContrastiveDataset
    tc.collate_fn = multi_positive_collate_fn
    tc.Qwen3VLEmbeddingModelWithLoRA = MultiPositiveQwen3VLEmbeddingModelWithLoRA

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
        tc.ContrastiveDataset = original_dataset
        tc.collate_fn = original_collate_fn
        tc.Qwen3VLEmbeddingModelWithLoRA = original_model_cls


if __name__ == "__main__":
    main()
