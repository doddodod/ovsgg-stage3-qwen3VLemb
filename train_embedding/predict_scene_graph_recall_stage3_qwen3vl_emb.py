#!/usr/bin/env python
"""
Stage3 场景图关系预测：数据与流程对齐 predict_scene_graph_recall_stage3.py（PredCls / SGCLS），
嵌入推理使用 eval_stage0_pairs_argmax_rank_by_similarity_lora.py 中的 Qwen3VLEmbedder + Peft LoRA，
pooling 为 last_hidden_state 上的 mean（与该类默认一致）。不使用 ms-swift / TransformersEngine。

默认路径与 predict_scene_graph_recall_stage3.py 顶部 172–180 行一致（可用 OV_SGG_QWEN_EMBEDDING_MODEL 覆盖基座）。

未实现：--sgdet、--query_fusion dual_ve_fs（与 swift 版相比的次要路径）。

用法示例：
  python predict_scene_graph_recall_stage3_qwen3vl_emb.py --num_gpus 2
  python predict_scene_graph_recall_stage3_qwen3vl_emb.py --no_lora --infer_batch_size 16
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from multiprocessing import Manager, Process
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

# 必须先保证本目录在 path 最前：否则与 sgg_swift/.../ov_sgg 下同名的
# eval_stage0_pairs_argmax_rank_by_similarity_lora 会遮蔽本仓库脚本，并错误导入另一套 qwen3_vl_embedding。
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from eval_stage0_pairs_argmax_rank_by_similarity_lora import (  # noqa: E402
    Qwen3VLEmbeddingModelWithLoRA,
)

# evaluate_stage3_ovsgg（collapse 等）；用 append 保持本目录仍在 sys.path 最前
_OV_SGG_DIR = "/public/home/wangby2025/plusLab/sgg_swift/examples/infer/ov_sgg"
if _OV_SGG_DIR not in sys.path:
    sys.path.append(_OV_SGG_DIR)
import evaluate_stage3_ovsgg as ev_ovsgg  # noqa: E402

# ---------------------------------------------------------------------------
# 与 predict_scene_graph_recall_stage3.py 172–180 行一致的默认配置
# ---------------------------------------------------------------------------
STAGE2_OUTPUT_FILE = "/public/home/wangby2025/plusLab/sgg_swift/data/qwen3emb_5000_alltop1_v2.json"
INPUT_FILE = "/public/home/wangby2025/plusLab/sgg_swift/data/test_5000_images.json"
OUTPUT_FILE = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/train_embedding/adapt_to_swift/stage3_qwen3vl_emb_predcls_sampled_cot0412_multipos_step2600.json"
DEFAULT_QWEN_EMBEDDING_MODEL = os.environ.get(
    "OV_SGG_QWEN_EMBEDDING_MODEL",
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B",
).strip()

_OV_SGG_DATA_ROOT = "/public/home/wangby2025/plusLab/data"
DEFAULT_SO_PRIOR_JSON = "/public/home/wangby2025/plusLab/sgg_swift/data/so_pair_prior_v3.json"
DEFAULT_PREDICATE_TEMPLATES_JSON = (
    "/public/home/wangby2025/plusLab/sgg_swift/examples/infer/ov_sgg/predicate_probe_templates_v13.json"
)
DEFAULT_OBJECT_PRED_JSON = os.path.join(
    _OV_SGG_DATA_ROOT, "sgcls_results", "stage0_5000_acc_object_class_results.json"
)

# 与 eval_stage0_pairs_argmax_rank_by_similarity_lora.py 默认 LoRA 一致（Peft 目录）
DEFAULT_LORA_CHECKPOINT = (
    "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/"
    "model-supervised-tune-embedding-3k-predcls-sampled-cot0412-multipos/best_model_eval"
)

PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with",
]

QUERY_SEGMENT_CHOICES = ("full", "visual_evidence", "ve_summary", "final_summary")

_COT_RE = {
    "ve": re.compile(r"<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>", re.DOTALL | re.IGNORECASE),
    "fs": re.compile(r"<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)", re.DOTALL | re.IGNORECASE),
}

_first_inference_printed = False


def extract_query_segment(full_query: str, segment: str) -> str:
    if segment == "full":
        return full_query.strip()
    parts: List[str] = []
    if segment in ("visual_evidence", "ve_summary"):
        m = _COT_RE["ve"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    if segment in ("ve_summary", "final_summary"):
        m = _COT_RE["fs"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    return "\n".join(parts) if parts else full_query.strip()


def format_bbox_as_special_token(bbox, normalize=True, original_width=1024, original_height=1024):
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        if normalize:
            x1_norm = int((x1 / original_width) * 1000)
            y1_norm = int((y1 / original_height) * 1000)
            x2_norm = int((x2 / original_width) * 1000)
            y2_norm = int((y2 / original_height) * 1000)
            x1_norm = max(0, min(x1_norm, 999))
            y1_norm = max(0, min(y1_norm, 999))
            x2_norm = max(0, min(x2_norm, 999))
            y2_norm = max(0, min(y2_norm, 999))
            x1_norm, x2_norm = min(x1_norm, x2_norm), max(x1_norm, x2_norm)
            y1_norm, y2_norm = min(y1_norm, y2_norm), max(y1_norm, y2_norm)
            if x1_norm == x2_norm:
                x2_norm = min(x1_norm + 1, 999)
            if y1_norm == y2_norm:
                y2_norm = min(y1_norm + 1, 999)
            return f"<|box_start|>({x1_norm}, {y1_norm}), ({x2_norm}, {y2_norm})<|box_end|>"
    return ""


def format_object_with_ref(object_label: str) -> str:
    return f"<|object_ref_start|>{object_label}<|object_ref_end|>"


def build_pair_query_text(
    subject_obj: Dict[str, Any],
    object_obj: Dict[str, Any],
    cot_description: str,
    original_width: int,
    original_height: int,
    use_original_query: bool,
    query_segment: str = "full",
) -> str:
    query_text = extract_query_segment(cot_description, query_segment)
    if not use_original_query:
        return query_text
    subj_ref = format_object_with_ref(subject_obj["class_name"])
    obj_ref = format_object_with_ref(object_obj["class_name"])
    subj_bbox_token = format_bbox_as_special_token(
        subject_obj["bbox"], True, original_width, original_height
    )
    obj_bbox_token = format_bbox_as_special_token(
        object_obj["bbox"], True, original_width, original_height
    )
    coordinate_prefix = (
        f"In the given image, the subject {subj_ref} is located at {subj_bbox_token},"
        f"the object{obj_ref} is located at {obj_bbox_token}."
    )
    return f"{coordinate_prefix}{query_text}"


def load_object_pred_map_stage0(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        root = json.load(f)
    preds = root.get("predictions")
    if not isinstance(preds, list):
        raise ValueError(f"object_pred_json 需含列表字段 predictions: {path!r}")
    out: Dict[str, str] = {}
    for row in preds:
        if not isinstance(row, dict):
            continue
        iid = row.get("image_id")
        pid = row.get("pred_class")
        oid_raw = row.get("obj_id")
        if iid is None or pid is None or oid_raw is None:
            continue
        s = str(oid_raw)
        if "_" not in s:
            continue
        _, tail = s.rsplit("_", 1)
        try:
            oid = int(tail)
        except ValueError:
            continue
        out[f"{int(iid)}_{oid}"] = str(pid).strip()
    if not out:
        raise ValueError(f"object_pred_json 未解析到任何预测: {path!r}")
    return out


def make_sgcls_object_view(
    obj: Dict[str, Any],
    image_id: Any,
    pred_map: Dict[str, str],
) -> Dict[str, Any]:
    key = f"{int(image_id)}_{obj['id']}"
    pc = pred_map.get(key)
    if pc is None or not str(pc).strip():
        pc = str(obj.get("class_name", "")).strip()
    view = dict(obj)
    view["class_name"] = str(pc).strip()
    return view


def load_stage2_cot_data(stage2_file: str) -> Dict[Any, Any]:
    print(f"📖 正在加载Stage2 CoT数据: {stage2_file}")
    with open(stage2_file, "r", encoding="utf-8") as f:
        stage2_data = json.load(f)
    cot_map: Dict[Any, Any] = {}
    results = stage2_data.get("results", [])
    skipped_empty_cot = 0
    for result in results:
        image_id = result["image_id"]
        subject_id = result.get("subject_id", None)
        object_id = result.get("object_id", None)
        subject = result["subject"].strip()
        object_name = result["object"].strip()
        cot_description = result.get("stage2_generated_description", "").strip()
        if not cot_description:
            skipped_empty_cot += 1
            continue
        if subject_id is not None and object_id is not None:
            key_formats = [
                (str(image_id), subject_id, object_id),
                (image_id, subject_id, object_id),
            ]
            if isinstance(image_id, str) and image_id.isdigit():
                key_formats.append((int(image_id), subject_id, object_id))
            for key_format in key_formats:
                cot_map[key_format] = cot_description
        else:
            key_formats = [
                (str(image_id), subject, object_name),
                (image_id, subject, object_name),
            ]
            if isinstance(image_id, str) and image_id.isdigit():
                key_formats.append((int(image_id), subject, object_name))
            for key_format in key_formats:
                cot_map[key_format] = cot_description
    unique_entries = len(results)
    valid_entries = unique_entries - skipped_empty_cot
    total_keys = len(cot_map)
    print(f"   ✓ 加载了 {valid_entries} 个有效CoT描述（共 {total_keys} 个key格式）")
    if skipped_empty_cot > 0:
        print(f"   ⚠️  跳过了 {skipped_empty_cot} 个空CoT描述")
    return cot_map


def lookup_cot_description(
    cot_map: Dict[Any, Any],
    image_id: Any,
    subject_id: Any,
    object_id: Any,
    subject_name: str,
    object_name: str,
) -> Optional[str]:
    key_formats: List[Tuple[Any, ...]] = [
        (str(image_id), subject_id, object_id),
        (image_id, subject_id, object_id),
    ]
    if isinstance(image_id, str) and image_id.isdigit():
        key_formats.append((int(image_id), subject_id, object_id))
    key_formats.extend(
        [
            (str(image_id), subject_name, object_name),
            (image_id, subject_name, object_name),
        ]
    )
    if isinstance(image_id, str) and image_id.isdigit():
        key_formats.append((int(image_id), subject_name, object_name))
    for key_format in key_formats:
        if key_format and key_format in cot_map:
            return cot_map[key_format]
    return None


def load_predicate_template_lists(
    json_path: str,
    predicates: List[str],
    use_predicate_level_families: bool = True,
) -> List[List[str]]:
    default_single = ["The subject is {predicate} the object"]
    if not json_path or not os.path.isfile(json_path):
        return [[t.format(predicate=p) for t in default_single] for p in predicates]
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    defaults = cfg.get("default_templates") or default_single
    per = cfg.get("templates") or {}
    pred_to_family: Dict[str, str] = {}
    if use_predicate_level_families:
        for fam, plist in (cfg.get("relation_families") or {}).items():
            if not isinstance(plist, list):
                continue
            for pred in plist:
                pred_to_family[str(pred).strip()] = str(fam).strip()
    family_templates = (cfg.get("family_templates") or {}) if use_predicate_level_families else {}
    out: List[List[str]] = []
    for p in predicates:
        lines: List[str] = []
        if p in per and isinstance(per[p], list) and len(per[p]) > 0:
            for raw in per[p]:
                s = str(raw).strip()
                if "{predicate}" in s:
                    s = s.replace("{predicate}", p)
                lines.append(s)
        else:
            lines = [t.format(predicate=p) for t in defaults]
        fam = pred_to_family.get(p)
        if fam and fam in family_templates and isinstance(family_templates[fam], list):
            for raw in family_templates[fam]:
                s = str(raw).strip()
                if "{predicate}" in s:
                    s = s.replace("{predicate}", p)
                lines.append(s)
        seen = set()
        uniq: List[str] = []
        for s in lines:
            if s and s not in seen:
                seen.add(s)
                uniq.append(s)
        out.append(uniq if uniq else [f"The subject is {p} the object"])
    return out


def precompute_predicate_vectors_qwen3vl(
    model: Qwen3VLEmbeddingModelWithLoRA,
    predicates: List[str],
    template_lists: List[List[str]],
    progress_queue,
    gpu_id: int,
    infer_chunk_size: int,
) -> Dict[str, Any]:
    """多模板：与 swift 版结构一致 emb [P,T_max,D], mask [P,T_max]；编码为文本-only。"""
    worker_tag = f"GPU{gpu_id}"
    progress_queue.put((worker_tag, f"{worker_tag}: 预计算谓词向量（Qwen3VL mean pooling）..."))
    index_map: List[Tuple[int, int]] = []
    all_texts: List[str] = []
    for pi, texts in enumerate(template_lists):
        for ti, predicate_text in enumerate(texts):
            all_texts.append(predicate_text)
            index_map.append((pi, ti))

    all_embs: List[torch.Tensor] = []
    for start in range(0, len(all_texts), max(1, infer_chunk_size)):
        chunk = all_texts[start : start + infer_chunk_size]
        with torch.no_grad():
            e = model.encode_text(chunk, [None] * len(chunk))
        all_embs.append(e.detach().cpu())
    stacked_chunks = torch.cat(all_embs, dim=0)

    num_p = len(predicates)
    counts = [len(t) for t in template_lists]
    t_max = max(counts) if counts else 1
    dim = stacked_chunks.shape[-1]
    emb = torch.zeros(num_p, t_max, dim, dtype=torch.float32)
    mask = torch.zeros(num_p, t_max, dtype=torch.float32)
    for row, (pi, ti) in zip(stacked_chunks, index_map):
        emb[pi, ti] = row
        mask[pi, ti] = 1.0

    progress_queue.put(
        (worker_tag, f"{worker_tag}: 谓词向量完成 shape={tuple(emb.shape)} T_max={t_max}")
    )
    return {
        "mode": "multi_template",
        "emb": emb,
        "mask": mask,
        "num_templates_per_predicate": counts,
    }


def _apply_zscore(best_sim: torch.Tensor) -> torch.Tensor:
    mu = best_sim.mean(dim=-1, keepdim=True)
    std = best_sim.std(dim=-1, keepdim=True).clamp(min=1e-6)
    return (best_sim - mu) / std


class SOPairPrior:
    def __init__(self, pair_logp: Dict[str, List[float]]):
        self.pair_logp = pair_logp

    def batch_log_boost(
        self,
        batch_metas: List[Dict[str, Any]],
        beta: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if beta <= 0:
            return None
        B = len(batch_metas)
        P = len(PREDICATES)
        out = torch.zeros(B, P, device=device, dtype=dtype)
        for b, m in enumerate(batch_metas):
            s = str(m["subject_obj"].get("class_name", "")).strip()
            o = str(m["object_obj"].get("class_name", "")).strip()
            key = f"{s}\t{o}"
            vec = self.pair_logp.get(key)
            if vec is not None and len(vec) == P:
                out[b] = torch.tensor(vec, device=device, dtype=dtype) * float(beta)
        return out


def load_so_pair_prior_json(path: str) -> SOPairPrior:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    jp: List[str] = list(data.get("predicates") or [])
    raw_pairs = data.get("pair_logp") or {}
    if jp == list(PREDICATES):
        pair_logp = {str(k): [float(x) for x in v] for k, v in raw_pairs.items()}
    else:
        if set(jp) != set(PREDICATES):
            raise ValueError("so_prior JSON 中 predicates 与脚本 PREDICATES 不一致")
        col_idx = [jp.index(p) for p in PREDICATES]
        pair_logp = {}
        for k, vec in raw_pairs.items():
            if len(vec) != len(jp):
                continue
            pair_logp[str(k)] = [float(vec[j]) for j in col_idx]
    return SOPairPrior(pair_logp)


def _predicate_vectors_to_device(predicate_vectors: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if predicate_vectors is None:
        return None
    out = dict(predicate_vectors)
    out["emb"] = predicate_vectors["emb"].to(device=device, dtype=dtype)
    out["mask"] = predicate_vectors["mask"].to(device=device, dtype=dtype)
    return out


def batched_predicate_scores_from_embeddings(
    q: torch.Tensor,
    pv_dev: Any,
    score_calibration: str = "raw",
    prior_log_boost: Optional[torch.Tensor] = None,
) -> List[List[Dict[str, Any]]]:
    """与 eval_stage0 一致：余弦相似度（L2 normalize 后点积）。"""
    emb = pv_dev["emb"]
    mask = pv_dev["mask"]
    qn = F.normalize(q, p=2, dim=-1)
    embn = F.normalize(emb, p=2, dim=-1)
    dots = torch.einsum("ptd,bd->bpt", embn, qn)
    dots = dots.masked_fill(mask < 0.5, float("-inf"))
    best_sim, _ = dots.max(dim=-1)

    if prior_log_boost is not None:
        best_sim = best_sim + prior_log_boost.to(device=best_sim.device, dtype=best_sim.dtype)

    if score_calibration == "zscore":
        best_sim = _apply_zscore(best_sim)

    B = q.shape[0]
    out: List[List[Dict[str, Any]]] = []
    for b in range(B):
        out.append(
            [
                {"predicate": PREDICATES[i], "similarity": best_sim[b, i].item()}
                for i in range(len(PREDICATES))
            ]
        )
    return out


def collapse_to_pair_top1_minimal(
    candidates: List[Dict[str, Any]],
    exclude_no_relation: bool = True,
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        groups[ev_ovsgg._pair_key(c)].append(c)
    collapsed: List[Dict[str, Any]] = []
    for rows in groups.values():
        pool = rows
        if exclude_no_relation:
            pool = [r for r in rows if r.get("predicted_predicate") != "no relation"]
        if not pool:
            continue
        best = max(pool, key=lambda x: float(x.get("similarity", 0.0)))
        collapsed.append(
            {
                "subject_id": best.get("subject_id"),
                "object_id": best.get("object_id"),
                "subject": best.get("subject", ""),
                "object": best.get("object", ""),
                "predicted_predicate": best.get("predicted_predicate"),
                "similarity": float(best.get("similarity", 0.0)),
            }
        )
    return collapsed


def calculate_recall_at_k_per_image(image_candidate_predictions: List[Dict[str, Any]], k: int = 50) -> Dict[str, Any]:
    gt_relations = set()
    for pred in image_candidate_predictions:
        if pred["has_gt"] and pred["relation_idx"] >= 0:
            gt_relations.add(pred["relation_idx"])
    non_bg_candidates = [p for p in image_candidate_predictions if p.get("predicted_predicate") != "no relation"]
    predictions_sorted = sorted(non_bg_candidates, key=lambda x: x["similarity"], reverse=True)
    actual_k = min(k, len(predictions_sorted))
    top_k_predictions = predictions_sorted[:actual_k]
    recalled_relations = set()
    for pred in top_k_predictions:
        if pred["relation_idx"] in gt_relations and pred["is_correct"]:
            recalled_relations.add(pred["relation_idx"])
    total_gt_relations = len(gt_relations)
    recall = len(recalled_relations) / total_gt_relations if total_gt_relations > 0 else 0.0
    total_pairs = len(set((pred["subject"], pred["object"]) for pred in image_candidate_predictions))
    gt_pairs = len(
        set((pred["subject"], pred["object"]) for pred in image_candidate_predictions if pred["has_gt"])
    )
    return {
        "recall@k": recall,
        "k": k,
        "actual_k": actual_k,
        "recalled_relations": len(recalled_relations),
        "total_gt_relations": total_gt_relations,
        "total_candidates": len(image_candidate_predictions),
        "top_k_candidates": len(top_k_predictions),
        "total_pairs": total_pairs,
        "gt_pairs": gt_pairs,
        "non_gt_pairs": total_pairs - gt_pairs,
    }


def calculate_mean_recall_per_predicate(per_image_candidates: Dict[Any, Any], predicates: List[str], k: int = 50):
    predicate_stats = {pred: {"hit": 0, "total": 0} for pred in predicates}
    for _image_id, candidates in per_image_candidates.items():
        gt_relations = set()
        for cand in candidates:
            if cand["relation_idx"] >= 0:
                gt_relations.add(cand["relation_idx"])
        non_bg_candidates = [c for c in candidates if c.get("predicted_predicate") != "no relation"]
        predictions_sorted = sorted(non_bg_candidates, key=lambda x: x["similarity"], reverse=True)
        actual_k = min(k, len(predictions_sorted))
        top_k_predictions = predictions_sorted[:actual_k]
        gt_predicates_in_image: Dict[int, str] = {}
        recalled_predicates_in_image: Dict[int, str] = {}
        for cand in candidates:
            if not cand["has_gt"] or cand["relation_idx"] == -1:
                continue
            gt_pred = cand["gt_predicate"]
            relation_idx = cand["relation_idx"]
            if relation_idx not in gt_predicates_in_image:
                gt_predicates_in_image[relation_idx] = gt_pred
                predicate_stats[gt_pred]["total"] += 1
        for cand in top_k_predictions:
            if cand["relation_idx"] in gt_relations and cand["is_correct"]:
                relation_idx = cand["relation_idx"]
                gt_pred = cand["gt_predicate"]
                if relation_idx not in recalled_predicates_in_image:
                    recalled_predicates_in_image[relation_idx] = gt_pred
                    predicate_stats[gt_pred]["hit"] += 1
    per_predicate_recall = {}
    valid_predicates: List[float] = []
    for pred in predicates:
        total = predicate_stats[pred]["total"]
        hit = predicate_stats[pred]["hit"]
        if total > 0:
            recall = hit / total
            per_predicate_recall[pred] = {"recall": recall, "hit": hit, "total": total}
            valid_predicates.append(recall)
        else:
            per_predicate_recall[pred] = {"recall": 0.0, "hit": 0, "total": 0}
    mean_recall = sum(valid_predicates) / len(valid_predicates) if valid_predicates else 0.0
    return {
        "mean_recall@k": mean_recall,
        "k": k,
        "per_predicate_recall": per_predicate_recall,
        "num_valid_predicates": len(valid_predicates),
        "total_predicates": len(predicates),
    }


def calculate_average_recall_at_k(per_image_candidates: Dict[Any, Any], k: int = 50):
    per_image_results = []
    total_recall = 0.0
    valid_images = 0
    for image_id, candidates in per_image_candidates.items():
        img_result = calculate_recall_at_k_per_image(candidates, k)
        img_result["image_id"] = image_id
        per_image_results.append(img_result)
        total_recall += img_result["recall@k"]
        valid_images += 1
    avg_recall = total_recall / valid_images if valid_images > 0 else 0.0
    total_gt_relations = sum(r["total_gt_relations"] for r in per_image_results)
    total_recalled_relations = sum(r["recalled_relations"] for r in per_image_results)
    images_with_insufficient_candidates = sum(1 for r in per_image_results if r["actual_k"] < k)
    return {
        "avg_recall@k": avg_recall,
        "k": k,
        "total_images": valid_images,
        "total_gt_relations": total_gt_relations,
        "total_recalled_relations": total_recalled_relations,
        "images_with_insufficient_candidates": images_with_insufficient_candidates,
        "per_image_results": per_image_results,
    }


def process_data_shard(
    gpu_id: int,
    worker_id: int,
    data_shard: List[Dict[str, Any]],
    model_path: str,
    lora_checkpoint: Optional[str],
    cot_map: Dict[Any, Any],
    predicate_vectors_dict: Any,
    gpu_predicate_locks: List[Any],
    result_queue: Any,
    progress_queue: Any,
    use_original_query: bool,
    use_image: bool,
    predicate_templates_json: Optional[str],
    predicate_infer_chunk_size: int,
    use_predicate_level_families: bool,
    infer_batch_size: int,
    query_segment: str,
    score_calibration: str,
    so_prior_path: str,
    so_prior_beta: float,
    sgcls: bool,
    object_pred_map: Optional[Dict[str, str]],
    pooling: str,
):
    global _first_inference_printed
    worker_tag = f"{gpu_id}:{worker_id}"
    torch_device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(gpu_id)

    try:
        progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: 加载 Qwen3VL 嵌入模型..."))
        ib = max(1, int(infer_batch_size))

        with gpu_predicate_locks[gpu_id]:
            if gpu_id not in predicate_vectors_dict:
                model_pre = Qwen3VLEmbeddingModelWithLoRA(
                    model_path=model_path,
                    lora_checkpoint=lora_checkpoint,
                    use_image=False,
                    gpu_id=gpu_id,
                    pooling_type=pooling,
                )
                model_pre = model_pre.to(torch_device)
                model_pre.eval()
                use_file = bool(predicate_templates_json) and os.path.isfile(predicate_templates_json)
                template_lists = load_predicate_template_lists(
                    predicate_templates_json if use_file else "",
                    PREDICATES,
                    use_predicate_level_families=use_predicate_level_families,
                )
                pack = precompute_predicate_vectors_qwen3vl(
                    model_pre,
                    PREDICATES,
                    template_lists,
                    progress_queue,
                    gpu_id,
                    predicate_infer_chunk_size,
                )
                del model_pre
                torch.cuda.empty_cache()
                predicate_vectors_dict[gpu_id] = {k: v.cpu() if torch.is_tensor(v) else v for k, v in pack.items()}
            else:
                progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: 使用本卡已预计算的谓词向量"))

        model = Qwen3VLEmbeddingModelWithLoRA(
            model_path=model_path,
            lora_checkpoint=lora_checkpoint,
            use_image=use_image,
            gpu_id=gpu_id,
            pooling_type=pooling,
        )
        model = model.to(torch_device)
        model.eval()

        predicate_vectors = predicate_vectors_dict[gpu_id]
        pv_dev = _predicate_vectors_to_device(predicate_vectors, torch_device, torch.float32)

        so_prior_obj: Optional[SOPairPrior] = None
        _sp = (so_prior_path or "").strip()
        if _sp and so_prior_beta > 0 and os.path.isfile(os.path.abspath(os.path.expanduser(_sp))):
            try:
                so_prior_obj = load_so_pair_prior_json(os.path.abspath(os.path.expanduser(_sp)))
                progress_queue.put((worker_tag, f"GPU{gpu_id}: 已加载 so_prior beta={so_prior_beta}"))
            except Exception as e:
                progress_queue.put((worker_tag, f"⚠️ 加载 so_prior 失败: {e}"))

        per_image_candidates: Dict[Any, List[Dict[str, Any]]] = {}
        all_relations_info: List[Dict[str, Any]] = []
        missing_cot_count = 0
        total_pairs_checked = 0
        processed_images = 0
        total_images = len(data_shard)

        progress_queue.put((worker_tag, f"GPU{gpu_id} worker{worker_id}: 开始处理 {total_images} 张图 batch={ib}"))

        for img_data in data_shard:
            image_id = img_data["image_id"]
            image_path = img_data["image_path"]
            objects = img_data["objects"]
            relations = img_data["relations"]

            if not os.path.exists(image_path):
                progress_queue.put((worker_tag, f"⚠️ 图像不存在 {image_path}"))
                continue

            need_image_meta = use_original_query or use_image
            original_width, original_height = 1024, 1024
            if need_image_meta:
                try:
                    with Image.open(image_path) as img:
                        original_width, original_height = img.size
                except Exception as e:
                    progress_queue.put((worker_tag, f"⚠️ 无法读图 {image_path}: {e}"))
                    continue

            obj_dict_gt = {obj["id"]: obj for obj in objects}
            gt_relations_map_raw: Dict[Tuple[Any, Any], List[str]] = {}
            for relation in relations:
                sid = relation["subject_id"]
                oid = relation["object_id"]
                gt_predicate = relation["predicate"]
                if (sid, oid) not in gt_relations_map_raw:
                    gt_relations_map_raw[(sid, oid)] = []
                gt_relations_map_raw[(sid, oid)].append(gt_predicate)

            if sgcls and object_pred_map is not None:
                obj_dict = {
                    oid: make_sgcls_object_view(o, image_id, object_pred_map)
                    for oid, o in obj_dict_gt.items()
                }
                gt_relations_map = gt_relations_map_raw
            else:
                obj_dict = obj_dict_gt
                gt_relations_map = gt_relations_map_raw

            image_candidates: List[Dict[str, Any]] = []
            image_relation_idx = 0

            def append_pair_results(
                subject_id: Any,
                object_id: Any,
                subject_obj: Dict[str, Any],
                object_obj: Dict[str, Any],
                predicate_scores: List[Dict[str, Any]],
                gt_relations_map_: Dict[Tuple[Any, Any], List[str]],
                image_id_: Any,
                image_candidates_: List[Dict[str, Any]],
            ) -> None:
                nonlocal image_relation_idx
                has_gt = (subject_id, object_id) in gt_relations_map_
                gt_predicates = gt_relations_map_.get((subject_id, object_id), [])
                if has_gt:
                    for gt_predicate in gt_predicates:
                        all_relations_info.append(
                            {
                                "relation_idx": -1,
                                "image_id": image_id_,
                                "image_relation_idx": image_relation_idx,
                                "subject_id": subject_id,
                                "object_id": object_id,
                                "subject": subject_obj["class_name"],
                                "object": object_obj["class_name"],
                                "gt_predicate": gt_predicate,
                            }
                        )
                        image_relation_idx += 1
                relation_idx_start = image_relation_idx - len(gt_predicates) if has_gt else -1
                for pred_score in predicate_scores:
                    is_correct = bool(has_gt and pred_score["predicate"] in gt_predicates)
                    relation_idx = -1
                    if is_correct and has_gt:
                        for idx, gt_pred in enumerate(gt_predicates):
                            if gt_pred == pred_score["predicate"]:
                                relation_idx = relation_idx_start + idx
                                break
                    image_candidates_.append(
                        {
                            "relation_idx": relation_idx,
                            "global_relation_idx": -1,
                            "image_id": image_id_,
                            "subject_id": subject_id,
                            "object_id": object_id,
                            "subject": subject_obj["class_name"],
                            "object": object_obj["class_name"],
                            "gt_predicate": gt_predicates[0] if gt_predicates else None,
                            "gt_predicates": gt_predicates,
                            "predicted_predicate": pred_score["predicate"],
                            "similarity": pred_score["similarity"],
                            "is_correct": is_correct,
                            "has_gt": has_gt,
                        }
                    )

            object_ids = list(obj_dict.keys())
            loop_pairs = [(si, sj) for ii, si in enumerate(object_ids) for sj in object_ids if si != sj]

            pending_metas: List[Dict[str, Any]] = []

            def flush_pending() -> None:
                nonlocal missing_cot_count, pending_metas
                global _first_inference_printed
                if not pending_metas:
                    return
                batch_metas = pending_metas
                pending_metas = []
                texts = [m["query_text"] for m in batch_metas]
                img_list = []
                for m in batch_metas:
                    pth = m.get("image_path")
                    if use_image and pth and os.path.exists(pth):
                        img_list.append(pth)
                    else:
                        img_list.append(None)
                try:
                    with torch.no_grad():
                        q_stack = model.encode_text(texts, img_list)
                    q_stack = q_stack.to(torch_device, dtype=torch.float32)
                    plb = None
                    if so_prior_obj is not None and so_prior_beta > 0:
                        plb = so_prior_obj.batch_log_boost(
                            batch_metas, so_prior_beta, torch_device, torch.float32
                        )
                    scores_list = batched_predicate_scores_from_embeddings(
                        q_stack,
                        pv_dev,
                        score_calibration=score_calibration,
                        prior_log_boost=plb,
                    )
                    if not _first_inference_printed and batch_metas:
                        m0 = batch_metas[0]
                        print("\n" + "=" * 80)
                        print("第一条推理（Qwen3VL emb，批内第 1 条）")
                        print("=" * 80)
                        print(f"  image_path: {m0['image_path']}")
                        print(f"  query 前 400 字: {m0['query_text'][:400]}...")
                        print(f"  q shape: {tuple(q_stack[0].shape)}")
                        top10 = sorted(scores_list[0], key=lambda x: x["similarity"], reverse=True)[:10]
                        for i, s in enumerate(top10, 1):
                            print(f"  {i:2d}. {s['predicate']:20s}: {s['similarity']:.6f}")
                        print("=" * 80 + "\n")
                        _first_inference_printed = True
                    for meta, scores in zip(batch_metas, scores_list):
                        append_pair_results(
                            meta["subject_id"],
                            meta["object_id"],
                            meta["subject_obj"],
                            meta["object_obj"],
                            scores,
                            gt_relations_map,
                            image_id,
                            image_candidates,
                        )
                except Exception as e:
                    progress_queue.put((worker_tag, f"⚠️ 批量编码失败，改逐条: {e}"))
                    for meta in batch_metas:
                        try:
                            one_img = [meta["image_path"]] if use_image and meta.get("image_path") and os.path.exists(meta["image_path"]) else [None]
                            with torch.no_grad():
                                q = model.encode_text([meta["query_text"]], one_img)
                            q = q.to(torch_device, dtype=torch.float32)
                            plb = None
                            if so_prior_obj is not None and so_prior_beta > 0:
                                plb = so_prior_obj.batch_log_boost(
                                    [meta], so_prior_beta, torch_device, torch.float32
                                )
                            sl = batched_predicate_scores_from_embeddings(
                                q, pv_dev, score_calibration=score_calibration, prior_log_boost=plb
                            )
                            append_pair_results(
                                meta["subject_id"],
                                meta["object_id"],
                                meta["subject_obj"],
                                meta["object_obj"],
                                sl[0],
                                gt_relations_map,
                                image_id,
                                image_candidates,
                            )
                        except Exception as e2:
                            missing_cot_count += 1
                            progress_queue.put((worker_tag, f"⚠️ 单条失败: {e2}"))

            for subject_id, object_id in loop_pairs:
                if subject_id not in obj_dict or object_id not in obj_dict:
                    continue
                subject_obj = obj_dict[subject_id]
                object_obj = obj_dict[object_id]
                subject_name_gt = str(obj_dict_gt[subject_id]["class_name"]).strip()
                object_name_gt = str(obj_dict_gt[object_id]["class_name"]).strip()
                total_pairs_checked += 1
                cot_description = lookup_cot_description(
                    cot_map, image_id, subject_id, object_id, subject_name_gt, object_name_gt
                )
                if not cot_description or not cot_description.strip():
                    missing_cot_count += 1
                    continue
                query_text = build_pair_query_text(
                    subject_obj,
                    object_obj,
                    cot_description,
                    original_width,
                    original_height,
                    use_original_query,
                    query_segment=query_segment,
                )
                pending_metas.append(
                    {
                        "subject_id": subject_id,
                        "object_id": object_id,
                        "subject_obj": subject_obj,
                        "object_obj": object_obj,
                        "cot_description": cot_description,
                        "query_text": query_text,
                        "image_path": image_path,
                        "original_width": original_width,
                        "original_height": original_height,
                    }
                )
                if len(pending_metas) >= ib:
                    flush_pending()
            flush_pending()

            per_image_candidates[image_id] = image_candidates
            processed_images += 1
            if processed_images % 5 == 0 or processed_images == total_images:
                pct = processed_images * 100 // total_images if total_images else 100
                progress_queue.put(
                    (worker_tag, f"GPU{gpu_id} worker{worker_id}: 已处理 {processed_images}/{total_images} ({pct}%)")
                )

        result_queue.put(
            {
                "gpu_id": gpu_id,
                "worker_id": worker_id,
                "per_image_candidates": per_image_candidates,
                "all_relations_info": all_relations_info,
                "missing_cot_count": missing_cot_count,
                "total_pairs_checked": total_pairs_checked,
            }
        )
        progress_queue.put((worker_tag, f"✅ GPU{gpu_id} worker{worker_id}: 完成"))
    except Exception as e:
        result_queue.put(
            {
                "gpu_id": gpu_id,
                "worker_id": worker_id,
                "error": f"{e}\n{traceback.format_exc()}",
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage3 Qwen3-VL-Embedding（mean pooling），无 ms-swift")
    parser.add_argument("--num_gpus", type=int, default=None)
    parser.add_argument("--input_file", type=str, default=None)
    parser.add_argument("--stage2_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=DEFAULT_QWEN_EMBEDDING_MODEL)
    parser.add_argument("--lora_checkpoint", type=str, default=DEFAULT_LORA_CHECKPOINT)
    parser.add_argument("--no_lora", action="store_true", help="仅基座，不加载 Peft LoRA")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "last", "swift"])
    parser.add_argument("--use_original_query", action="store_true", default=False)
    parser.add_argument("--use_image", action="store_true", default=False)
    parser.add_argument("--predicate_templates_json", type=str, default=DEFAULT_PREDICATE_TEMPLATES_JSON)
    parser.add_argument("--no_predicate_templates_json", action="store_true")
    parser.add_argument("--predicate_infer_chunk_size", type=int, default=128)
    parser.add_argument("--no_predicate_level_families", action="store_true", default=False)
    parser.add_argument("--infer_batch_size", type=int, default=32)
    parser.add_argument(
        "--query_segment",
        choices=QUERY_SEGMENT_CHOICES,
        default="full",
    )
    parser.add_argument("--score_calibration", choices=("raw", "zscore"), default="zscore")
    parser.add_argument("--so_prior_json", type=str, default=DEFAULT_SO_PRIOR_JSON)
    parser.add_argument("--so_prior_beta", type=float, default=0.05)
    parser.add_argument("--sgcls", action="store_true", default=False)
    parser.add_argument("--object_pred_json", type=str, default=DEFAULT_OBJECT_PRED_JSON)
    parser.add_argument("--full_output", action="store_true", default=False)
    args = parser.parse_args()

    input_file = args.input_file or INPUT_FILE
    stage2_file = args.stage2_file or STAGE2_OUTPUT_FILE
    output_file = args.output_file or OUTPUT_FILE
    model_path = args.model_path
    lora_checkpoint = None if args.no_lora else args.lora_checkpoint
    if lora_checkpoint:
        cfg = os.path.join(lora_checkpoint, "config.json")
        if os.path.exists(cfg):
            try:
                with open(cfg, "r", encoding="utf-8") as f:
                    c = json.load(f)
                if c.get("model_path"):
                    model_path = c["model_path"]
                    print(f"📂 从 checkpoint config 读取 model_path: {model_path}")
            except Exception as e:
                print(f"⚠️ 读取 checkpoint config 失败: {e}")

    tmpl_path = None if args.no_predicate_templates_json else args.predicate_templates_json

    if args.sgcls:
        opj = os.path.abspath(os.path.expanduser(args.object_pred_json))
        if not os.path.isfile(opj):
            print(f"❌ --sgcls 需要有效 object_pred_json: {opj}")
            return
        object_pred_map = load_object_pred_map_stage0(opj)
        print(f"📖 SGCLS 已加载物体预测: {len(object_pred_map)} 条")
    else:
        object_pred_map = None

    if not torch.cuda.is_available():
        print("❌ 需要 CUDA")
        return
    total_gpus = torch.cuda.device_count()
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        env = os.environ.get("NUM_GPUS")
        num_gpus_to_use = int(env) if env else total_gpus
    num_gpus = min(num_gpus_to_use, total_gpus)
    if num_gpus <= 0:
        print("❌ 无可用 GPU")
        return

    print("=" * 80)
    print("Stage3 — Qwen3-VL-Embedding（eval_stage0 推理栈，mean pooling 默认）")
    print("=" * 80)
    print(f"  input_file: {input_file}")
    print(f"  stage2_file: {stage2_file}")
    print(f"  output_file: {output_file}")
    print(f"  model_path: {model_path}")
    print(f"  lora: {lora_checkpoint or '无'}")
    print(f"  pooling: {args.pooling}")
    print(f"  predicate_templates: {'单句' if tmpl_path is None else tmpl_path}")
    print(f"  infer_batch_size: {args.infer_batch_size}")
    print("=" * 80)

    cot_map = load_stage2_cot_data(stage2_file)
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    total_images = len(data)
    if total_images == 0:
        print("❌ 输入为空")
        return
    print(f"📖 加载 {total_images} 张图")

    images_per_gpu = math.ceil(total_images / num_gpus)
    data_jobs: List[Tuple[int, int, List[Dict[str, Any]]]] = []
    for g in range(num_gpus):
        g_start = g * images_per_gpu
        g_end = min((g + 1) * images_per_gpu, total_images)
        chunk = data[g_start:g_end]
        if chunk:
            data_jobs.append((g, 0, chunk))

    manager = Manager()
    predicate_vectors_dict = manager.dict()
    shared_cot = manager.dict(cot_map)
    gpu_predicate_locks = [manager.Lock() for _ in range(num_gpus)]
    result_queue = manager.Queue()
    progress_queue = manager.Queue()
    processes: List[Process] = []

    for gpu_id, worker_id, shard in data_jobs:
        p = Process(
            target=process_data_shard,
            args=(
                gpu_id,
                worker_id,
                shard,
                model_path,
                lora_checkpoint,
                shared_cot,
                predicate_vectors_dict,
                gpu_predicate_locks,
                result_queue,
                progress_queue,
                args.use_original_query,
                args.use_image,
                tmpl_path,
                args.predicate_infer_chunk_size,
                not args.no_predicate_level_families,
                args.infer_batch_size,
                args.query_segment,
                args.score_calibration,
                args.so_prior_json,
                args.so_prior_beta,
                args.sgcls,
                object_pred_map,
                args.pooling,
            ),
        )
        p.start()
        processes.append(p)

    all_results: Dict[Tuple[int, int], Dict[str, Any]] = {}
    completed: Set[Tuple[int, int]] = set()
    while len(completed) < len(processes):
        while not progress_queue.empty():
            try:
                _k, msg = progress_queue.get_nowait()
                print(f"   {msg}", flush=True)
            except Exception:
                break
        try:
            result = result_queue.get(timeout=0.5)
            if "error" in result:
                print(result["error"])
                for p in processes:
                    p.terminate()
                manager.shutdown()
                return
            wkey = (result["gpu_id"], result["worker_id"])
            all_results[wkey] = result
            completed.add(wkey)
        except Exception:
            pass

    for p in processes:
        p.join(timeout=10)
        p.terminate()

    per_image_candidates: Dict[Any, List[Dict[str, Any]]] = {}
    all_relations_info: List[Dict[str, Any]] = []
    total_missing_cot = 0
    total_pairs_checked = 0
    for wkey in sorted(all_results.keys()):
        r = all_results[wkey]
        if "error" in r:
            continue
        for image_id, candidates in r["per_image_candidates"].items():
            per_image_candidates[image_id] = candidates
        all_relations_info.extend(r["all_relations_info"])
        total_missing_cot += r.get("missing_cot_count", 0)
        total_pairs_checked += r.get("total_pairs_checked", 0)

    print("   重新分配关系索引...")
    global_relation_idx = 0
    for image_id in sorted(per_image_candidates.keys()):
        candidates = per_image_candidates[image_id]
        image_relation_idx = 0
        gt_relations_set: Set[Tuple[Any, ...]] = set()
        gt_relations_list: List[Dict[str, Any]] = []
        for cand in candidates:
            if cand["has_gt"] and cand.get("gt_predicate"):
                subject_id = cand.get("subject_id")
                object_id = cand.get("object_id")
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand["gt_predicate"])
                else:
                    key = (cand["subject"], cand["object"], cand["gt_predicate"])
                if key not in gt_relations_set:
                    gt_relations_set.add(key)
                    gt_relations_list.append(
                        {
                            "subject_id": subject_id,
                            "object_id": object_id,
                            "subject": cand["subject"],
                            "object": cand["object"],
                            "gt_predicate": cand["gt_predicate"],
                        }
                    )
        image_relation_idx_map: Dict[Tuple[Any, ...], int] = {}
        for rel_info in gt_relations_list:
            if rel_info["subject_id"] is not None and rel_info["object_id"] is not None:
                key = (rel_info["subject_id"], rel_info["object_id"], rel_info["gt_predicate"])
            else:
                key = (rel_info["subject"], rel_info["object"], rel_info["gt_predicate"])
            image_relation_idx_map[key] = global_relation_idx
            all_relations_info.append(
                {
                    "relation_idx": global_relation_idx,
                    "image_id": image_id,
                    "image_relation_idx": image_relation_idx,
                    "subject_id": rel_info["subject_id"],
                    "object_id": rel_info["object_id"],
                    "subject": rel_info["subject"],
                    "object": rel_info["object"],
                    "gt_predicate": rel_info["gt_predicate"],
                }
            )
            global_relation_idx += 1
            image_relation_idx += 1
        for cand in candidates:
            if cand["has_gt"] and cand.get("gt_predicate"):
                subject_id = cand.get("subject_id")
                object_id = cand.get("object_id")
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand["gt_predicate"])
                else:
                    key = (cand["subject"], cand["object"], cand["gt_predicate"])
                if key in image_relation_idx_map:
                    rel_idx = image_relation_idx_map[key]
                    cand["relation_idx"] = rel_idx
                    cand["global_relation_idx"] = rel_idx
                else:
                    cand["relation_idx"] = -1
                    cand["global_relation_idx"] = -1
            else:
                cand["relation_idx"] = -1
                cand["global_relation_idx"] = -1

    recall_results = calculate_average_recall_at_k(per_image_candidates, k=50)
    mean_recall_results = calculate_mean_recall_per_predicate(per_image_candidates, PREDICATES, k=50)

    if args.full_output:
        per_image_top100_candidates = {}
        for image_id, candidates in per_image_candidates.items():
            sorted_candidates = sorted(candidates, key=lambda x: x["similarity"], reverse=True)
            per_image_top100_candidates[image_id] = sorted_candidates[: min(100, len(sorted_candidates))]
        per_image_all_candidates = {
            image_id: sorted(candidates, key=lambda x: x["similarity"], reverse=True)
            for image_id, candidates in per_image_candidates.items()
        }
    else:
        per_image_top100_candidates = {}
        per_image_all_candidates = {}
        for image_id, candidates in per_image_candidates.items():
            per_image_all_candidates[image_id] = collapse_to_pair_top1_minimal(candidates, exclude_no_relation=True)

    total_candidates = sum(len(c) for c in per_image_candidates.values())
    summary: Dict[str, Any] = {
        "evaluation_method": "stage3-with-cot-qwen3vl-emb",
        "framework": "Qwen3VLEmbedder+Peft (no ms-swift)",
        "embedding_infer": "Qwen3VLEmbeddingModelWithLoRA.encode_text; pooling from --pooling (default mean)",
        "model_path": model_path,
        "lora_checkpoint": lora_checkpoint,
        "stage2_file": stage2_file,
        "input_file": input_file,
        "output_file": output_file,
        "use_original_query": args.use_original_query,
        "use_image": args.use_image,
        "predicate_templates_json": tmpl_path,
        "query_segment": args.query_segment,
        "score_calibration": args.score_calibration,
        "so_prior_json": (args.so_prior_json or "").strip() or None,
        "so_prior_beta": float(args.so_prior_beta),
        "pooling": args.pooling,
        "infer_batch_size": args.infer_batch_size,
        "total_images": len(per_image_candidates),
        "total_gt_relations": len(all_relations_info),
        "total_candidates": total_candidates,
        "avg_recall@50": recall_results["avg_recall@k"],
        "mean_recall@50": mean_recall_results["mean_recall@k"],
        "missing_cot_count": total_missing_cot,
        "total_pairs_checked": total_pairs_checked,
    }

    if args.full_output:
        output_data = {
            "summary": summary,
            "per_image_results": recall_results["per_image_results"],
            "mean_recall_per_predicate": mean_recall_results["per_predicate_recall"],
            "all_relations": all_relations_info,
            "per_image_top100_candidates": per_image_top100_candidates,
            "per_image_all_candidates": per_image_all_candidates,
        }
    else:
        output_data = {
            "summary": summary,
            "per_image_all_candidates": per_image_all_candidates,
        }

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"✅ 已写入 {output_file}")
    manager.shutdown()


if __name__ == "__main__":
    try:
        import multiprocessing as mp

        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
