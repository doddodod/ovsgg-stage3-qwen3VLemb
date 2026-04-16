#!/usr/bin/env python
"""
对 ACC 配对 JSON 逐条推理谓词：用 stage2_generated_description 与 50 个谓词模板做嵌入相似度，
取余弦相似度最高者作为 predicted_predicate。模型与流程对齐 eval_stage3_qwen3vl_emb_lora.py。

用法示例：
    python predict_predicate_acc_pairs.py
    python predict_predicate_acc_pairs.py --use_image --batch_size 4
    python predict_predicate_acc_pairs.py --no_lora --output_file /path/to/out.json

空描述统计：读入后会打印「空描述条数/总条数」，结束后打印摘要，并写入与输出同名的
``<output_file>.stats.json``（含 empty_stage2_generated_description_count）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

# 与 eval_stage3_qwen3vl_emb_lora.py 共用模型、谓词列表与预计算逻辑
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_stage3_qwen3vl_emb_lora import (
    PREDICATES,
    Qwen3VLEmbeddingModelWithLoRA,
    precompute_predicate_vectors,
    resolve_image_path,
)

DEFAULT_INPUT = (
    "/public/home/wangby2025/plusLab/ACC/ovsgg_data/acc_pred_pairs/"
    "test2000_matched_pairs_sgdet_with_stage2_gt.json"
)
DEFAULT_OUTPUT = (
    "/public/home/wangby2025/plusLab/ACC/ovsgg_data/acc_pred_pairs/"
    "test2000_matched_pairs_sgdet_with_stage2_gt_with_predicted_predicate_lora_supervised_tune.json"
)
DEFAULT_MODEL_PATH = (
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B"
)
DEFAULT_LORA = (
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/model-supervised-tune/best_model_eval"
)


def _is_empty_stage2_description(item: Dict[str, Any]) -> bool:
    """缺失、None、纯空白视为空。"""
    return not (str(item.get("stage2_generated_description") or "").strip())


def _build_query_images(batch: List[Dict[str, Any]], use_image: bool, image_dir: Optional[str]) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    for item in batch:
        if not use_image:
            out.append(None)
            continue
        p = item.get("image_path")
        resolved = resolve_image_path(p, image_dir) if p else None
        if resolved and os.path.exists(resolved):
            out.append(resolved)
        else:
            out.append(None)
    return out


def predict_batch(
    model: Qwen3VLEmbeddingModelWithLoRA,
    batch_items: List[Dict[str, Any]],
    predicate_vectors: torch.Tensor,
    device: torch.device,
    use_image: bool,
    image_dir: Optional[str],
) -> List[Optional[str]]:
    """对一批 item 返回 predicted_predicate 字符串列表；无描述时为 None。"""
    texts: List[str] = []
    valid_mask: List[bool] = []
    for item in batch_items:
        desc = str(item.get("stage2_generated_description") or "").strip()
        if desc:
            texts.append(desc)
            valid_mask.append(True)
        else:
            texts.append("NULL")
            valid_mask.append(False)

    images = _build_query_images(batch_items, use_image, image_dir)
    with torch.no_grad():
        q = model.encode_text(texts, images)
        q = q.to(device)
        qn = F.normalize(q, p=2, dim=-1)
        pn = F.normalize(predicate_vectors, p=2, dim=-1)
        sims = torch.mm(qn, pn.t())

    preds: List[Optional[str]] = []
    for i, ok in enumerate(valid_mask):
        if not ok:
            preds.append(None)
        else:
            j = int(sims[i].argmax().item())
            preds.append(PREDICATES[j])
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ACC pairs JSON：用 Qwen3-VL-Embedding(+LoRA) 对 stage2 描述匹配 50 谓词"
    )
    parser.add_argument("--input_file", type=str, default=DEFAULT_INPUT)
    parser.add_argument("--output_file", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--lora_checkpoint", type=str, default=DEFAULT_LORA)
    parser.add_argument("--no_lora", action="store_true", default=False)
    parser.add_argument("--use_image", action="store_true", default=False)
    parser.add_argument(
        "--image_dir",
        type=str,
        default="/public/home/wangby2025/plusLab/data/vg/VG150",
    )
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "last"])
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    lora = None if args.no_lora else args.lora_checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("警告: 未检测到 CUDA，推理会很慢。")

    print(f"加载模型: {args.model_path} (pooling={args.pooling}, use_image={args.use_image})")
    model = Qwen3VLEmbeddingModelWithLoRA(
        model_path=args.model_path,
        lora_checkpoint=lora,
        use_image=args.use_image,
        gpu_id=None,
        pooling_type=args.pooling,
    )
    model = model.to(device)
    model.eval()

    print("预计算 50 个谓词向量…")
    predicate_vectors = precompute_predicate_vectors(model, PREDICATES, device=str(device))
    predicate_vectors = predicate_vectors.to(device)

    print(f"读取: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)
    if not isinstance(data, list):
        raise ValueError("输入 JSON 应为对象数组")

    empty_desc_count = sum(1 for item in data if _is_empty_stage2_description(item))
    print(
        f"stage2_generated_description 为空（缺失/空串/仅空白）的条数: "
        f"{empty_desc_count} / {len(data)}"
    )

    out_rows: List[Dict[str, Any]] = []
    bs = max(1, args.batch_size)
    for start in tqdm(range(0, len(data), bs), desc="batches"):
        chunk = data[start : start + bs]
        predicted = predict_batch(
            model,
            chunk,
            predicate_vectors,
            device,
            args.use_image,
            args.image_dir if args.use_image else None,
        )
        for item, pred in zip(chunk, predicted):
            row = dict(item)
            row["predicted_predicate"] = pred
            out_rows.append(row)

    out_dir = os.path.dirname(args.output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    print(f"写入: {args.output_file} ({len(out_rows)} 条)")
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out_rows, f, ensure_ascii=False, indent=2)
    stats_path = args.output_file + ".stats.json"
    stats = {
        "total_items": len(out_rows),
        "empty_stage2_generated_description_count": empty_desc_count,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("完成。")
    print(
        f"摘要: 共 {len(out_rows)} 条；其中 stage2_generated_description 为空、"
        f"predicted_predicate 为 null 的条数 = {empty_desc_count}"
    )
    print(f"统计已写入: {stats_path}")


if __name__ == "__main__":
    main()
