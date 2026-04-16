#!/usr/bin/env python
"""
eval_stage0_pairs_argmax_rank_by_similarity_lora.py 的推理路径（Qwen3VL + 可选 LoRA + mean/last/swift 池化），
并合并 predict_scene_graph_recall_stage3.py 中的 Stage3 选项：

- 谓词：外置 predicate_templates_json 多模板 + 可选 level families；或关闭外置 JSON 退回单句探针
- Query：extract_query_segment（full / visual_evidence / ve_summary / final_summary）；可选 --use_original_query
- 打分：与谓词向量相似度；可选 pair 内 z-score；可选 (s_cls,o_cls) log 先验（so_prior_json + so_prior_beta）
- 可选 dual_ve_fs：VE 与 FS 分别 embedding 后按 fusion_alpha 融合

仍按 image_id 内 predicted_similarity 降序排名，不计算 GT 指标。

用法示例：
    python eval_stage0_pairs_argmax_rank_by_similarity_lora_stage3opts.py
    python eval_stage0_pairs_argmax_rank_by_similarity_lora_stage3opts.py --num_gpus 4 \\
        --predicate_templates_json /path/to/predicate_probe_templates_v13.json \\
        --query_segment visual_evidence --score_calibration zscore --so_prior_json /path/to/so_pair_prior.json \\
        --so_prior_beta 0.05
    python eval_stage0_pairs_argmax_rank_by_similarity_lora_stage3opts.py --query_fusion dual_ve_fs --fusion_alpha 0.5
"""
import os
import sys
import json
import math
import argparse
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from multiprocessing import Process, Queue

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Qwen3-VL-Embedding-2B", "scripts"))

_patched_func = None
try:
    from qwen_vl_utils.vision_process import process_vision_info as _original_process_vision_info
    import qwen_vl_utils.vision_process

    def _patched_process_vision_info(*args, **kwargs):
        kwargs.pop("image_patch_size", None)
        kwargs.pop("return_video_metadata", None)
        kwargs.pop("return_video_kwargs", None)
        result = _original_process_vision_info(*args, **kwargs)
        if isinstance(result, tuple):
            if len(result) == 2:
                images, video_inputs = result
                video_kwargs = {"do_sample_frames": False}
                return images, video_inputs, video_kwargs
            if len(result) == 3:
                return result
            return (
                result[0] if len(result) > 0 else None,
                result[1] if len(result) > 1 else None,
                {"do_sample_frames": False},
            )
        return result, None, {"do_sample_frames": False}

    qwen_vl_utils.vision_process.process_vision_info = _patched_process_vision_info
    _patched_func = _patched_process_vision_info
except ImportError:
    pass

import qwen3_vl_embedding

if _patched_func is not None:
    qwen3_vl_embedding.process_vision_info = _patched_func

from qwen3_vl_embedding import Qwen3VLEmbedder


class Qwen3VLEmbeddingModelWithLoRA(nn.Module):
    """与 eval_stage0_pairs_argmax_rank_by_similarity_lora.py 一致（可选 LoRA）。"""

    def __init__(
        self,
        model_path: str,
        lora_checkpoint: Optional[str] = None,
        use_image: bool = True,
        gpu_id: Optional[int] = None,
        pooling_type: str = "mean",
    ):
        super().__init__()
        self.use_image = use_image
        self.pooling_type = pooling_type.lower()
        if self.pooling_type not in ("mean", "last", "swift"):
            raise ValueError(f"pooling_type must be 'mean', 'last' or 'swift', got: {pooling_type}")

        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""

        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
            **{},
        )

        use_lora = lora_checkpoint and str(lora_checkpoint).strip()
        if use_lora:
            print(f"{gpu_prefix}📂 Loading LoRA checkpoint from: {lora_checkpoint}")
            if not os.path.exists(lora_checkpoint):
                raise ValueError(f"LoRA checkpoint not found: {lora_checkpoint}")
            adapter_config_path = os.path.join(lora_checkpoint, "adapter_config.json")
            if not os.path.exists(adapter_config_path):
                raise ValueError(f"adapter_config.json not found in checkpoint: {lora_checkpoint}")
            self.embedder.model = PeftModel.from_pretrained(
                self.embedder.model,
                lora_checkpoint,
                is_trainable=False,
            )
            print(f"{gpu_prefix}✅ LoRA checkpoint loaded successfully")
        else:
            print(f"{gpu_prefix}📂 No LoRA: using base model only from {model_path}")

        self.embedder.model.eval()
        for param in self.embedder.model.parameters():
            param.requires_grad = False

    @staticmethod
    def _pooling_mean(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masked_hidden = hidden_state * attention_mask.unsqueeze(-1).float()
        sum_hidden = masked_hidden.sum(dim=1)
        sum_mask = attention_mask.sum(dim=1, keepdim=True).float()
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        return sum_hidden / sum_mask

    @staticmethod
    def _pooling_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_lengths = attention_mask.sum(dim=1)
        last_indices = (seq_lengths - 1).clamp(min=0).long()
        batch_size = hidden_state.size(0)
        return hidden_state[torch.arange(batch_size, device=hidden_state.device), last_indices, :]

    @staticmethod
    def _pooling_swift(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embeddings = Qwen3VLEmbeddingModelWithLoRA._pooling_last_token(hidden_state, attention_mask)
        return F.normalize(embeddings, p=2, dim=-1)

    def encode_text(self, texts: List[str], images: Optional[List[Optional[str]]] = None) -> torch.Tensor:
        if not texts:
            raise ValueError("encode_text received empty texts list")
        batch_inputs = []
        for i, text in enumerate(texts):
            text_value = text.strip() if text and text.strip() else "NULL"
            image_path = images[i] if images is not None else None
            if self.use_image and image_path and os.path.exists(image_path):
                batch_inputs.append({"text": text_value, "image": image_path})
            else:
                batch_inputs.append({"text": text_value, "image": None})

        self.embedder.model.eval()
        conversations = []
        for ele in batch_inputs:
            conv = self.embedder.format_model_input(
                text=ele.get("text"),
                image=ele.get("image"),
                video=ele.get("video"),
                instruction=ele.get("instruction"),
                fps=ele.get("fps"),
                max_frames=ele.get("max_frames"),
            )
            conversations.append(conv)

        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.embedder.model.device) for k, v in processed_inputs.items()}

        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            mask = processed_inputs.get("attention_mask")
            if self.pooling_type == "swift":
                embeddings = self._pooling_swift(outputs.last_hidden_state, mask)
            elif self.pooling_type == "last":
                embeddings = self._pooling_last_token(outputs.last_hidden_state, mask)
            else:
                embeddings = self._pooling_mean(outputs.last_hidden_state, mask)
        return embeddings


PREDICATES = [
    "above",
    "across",
    "against",
    "along",
    "and",
    "at",
    "attached to",
    "behind",
    "belonging to",
    "between",
    "carrying",
    "covered in",
    "covering",
    "eating",
    "flying in",
    "for",
    "from",
    "growing on",
    "hanging from",
    "has",
    "holding",
    "in",
    "in front of",
    "laying on",
    "looking at",
    "lying on",
    "made of",
    "mounted on",
    "near",
    "of",
    "on",
    "on back of",
    "over",
    "painted on",
    "parked on",
    "part of",
    "playing",
    "riding",
    "says",
    "sitting on",
    "standing on",
    "to",
    "under",
    "using",
    "walking in",
    "walking on",
    "watching",
    "wearing",
    "wears",
    "with",
]

QUERY_SEGMENT_CHOICES = ("full", "visual_evidence", "ve_summary", "final_summary")

_COT_RE = {
    "ve": re.compile(r"<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>", re.DOTALL | re.IGNORECASE),
    "fs": re.compile(r"<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)", re.DOTALL | re.IGNORECASE),
}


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


def format_bbox_as_special_token(
    bbox: Any, normalize: bool = True, original_width: int = 1024, original_height: int = 1024
) -> str:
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
    subj_ref = format_object_with_ref(str(subject_obj["class_name"]))
    obj_ref = format_object_with_ref(str(object_obj["class_name"]))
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


def precompute_predicate_vectors_qwen(
    model: Qwen3VLEmbeddingModelWithLoRA,
    predicates: List[str],
    device: torch.device,
    templates_json_path: Optional[str],
    use_predicate_level_families: bool,
    infer_chunk_size: int,
) -> Dict[str, Any]:
    use_file = bool(templates_json_path) and os.path.isfile(templates_json_path)
    template_lists = load_predicate_template_lists(
        templates_json_path if use_file else "",
        predicates,
        use_predicate_level_families=use_predicate_level_families,
    )
    all_texts: List[str] = []
    index_map: List[Tuple[int, int]] = []
    for pi, texts in enumerate(template_lists):
        for ti, t in enumerate(texts):
            all_texts.append(t)
            index_map.append((pi, ti))
    if not all_texts:
        raise RuntimeError("predicate template list empty")
    chunks: List[torch.Tensor] = []
    for start in range(0, len(all_texts), infer_chunk_size):
        chunk = all_texts[start : start + infer_chunk_size]
        emb = model.encode_text(chunk, [None] * len(chunk))
        chunks.append(emb)
    all_emb = torch.cat(chunks, dim=0)
    counts = [len(t) for t in template_lists]
    t_max = max(counts)
    p = len(predicates)
    dim = all_emb.shape[-1]
    emb = torch.zeros(p, t_max, dim, dtype=all_emb.dtype, device=device)
    mask = torch.zeros(p, t_max, dtype=torch.float32, device=device)
    for row_idx, (pi, ti) in enumerate(index_map):
        emb[pi, ti] = all_emb[row_idx].to(device)
        mask[pi, ti] = 1.0
    return {
        "mode": "multi_template" if (use_file or max(counts) > 1) else "single_template",
        "emb": emb,
        "mask": mask,
        "templates_json_path": os.path.abspath(templates_json_path) if use_file else None,
        "num_templates_per_predicate": counts,
        "use_predicate_level_families": bool(use_predicate_level_families),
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
        bsz = len(batch_metas)
        p = len(PREDICATES)
        out = torch.zeros(bsz, p, device=device, dtype=dtype)
        for b, m in enumerate(batch_metas):
            s = str(m["subject_obj"].get("class_name", "")).strip()
            o = str(m["object_obj"].get("class_name", "")).strip()
            key = f"{s}\t{o}"
            vec = self.pair_logp.get(key)
            if vec is not None and len(vec) == p:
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
            raise ValueError("so_prior JSON predicates 与脚本 PREDICATES 不一致")
        col_idx = [jp.index(x) for x in PREDICATES]
        pair_logp = {}
        for k, vec in raw_pairs.items():
            if len(vec) != len(jp):
                continue
            pair_logp[str(k)] = [float(vec[j]) for j in col_idx]
    return SOPairPrior(pair_logp)


def batched_predicate_scores_from_embeddings(
    q: torch.Tensor,
    pv_dev: Dict[str, Any],
    score_calibration: str = "raw",
    prior_log_boost: Optional[torch.Tensor] = None,
) -> List[List[Dict[str, Any]]]:
    """q: [B, D]；与 eval_stage0 单条 cosine 一致，对 q 与谓词向量做 L2 归一化后点积。"""
    q = F.normalize(q, p=2, dim=-1)
    emb = pv_dev["emb"]
    mask = pv_dev["mask"]
    emb = F.normalize(emb, p=2, dim=-1)
    dots = torch.einsum("ptd,bd->bpt", emb, q)
    dots = dots.masked_fill(mask < 0.5, float("-inf"))
    best_sim, _ = dots.max(dim=-1)
    if prior_log_boost is not None:
        if prior_log_boost.shape != best_sim.shape:
            raise ValueError("prior_log_boost shape mismatch")
        best_sim = best_sim + prior_log_boost.to(device=best_sim.device, dtype=best_sim.dtype)
    if score_calibration == "zscore":
        best_sim = _apply_zscore(best_sim)
    out: List[List[Dict[str, Any]]] = []
    for b in range(q.shape[0]):
        out.append(
            [{"predicate": PREDICATES[i], "similarity": best_sim[b, i].item()} for i in range(len(PREDICATES))]
        )
    return out


DEFAULT_INPUT = "/public/home/wangby2025/plusLab/data/vg/ovsgg/stage0_test2000_cot0412_all.json"
DEFAULT_OUTPUT = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/supervised_exp/stage0_eval_stage3opts_out.json"
MODEL_PATH = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B"
LORA_CHECKPOINT = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/model-supervised-tune-embedding-3k-predcls-sampled-cot0412-multipos/best_model_eval"
DEFAULT_PREDICATE_TEMPLATES_JSON = (
    "/public/home/wangby2025/plusLab/sgg_swift/examples/infer/ov_sgg/predicate_probe_templates_v13.json"
)
DEFAULT_SO_PRIOR_JSON = "/public/home/wangby2025/plusLab/sgg_swift/data/so_pair_prior_v3.json"


def extract_two_paragraphs(cot_description: str) -> Tuple[Optional[str], bool]:
    if not cot_description or not cot_description.strip():
        return None, False
    visual_evidence_pattern = r"<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>"
    reasoning_thinking_pattern = r"<REASONING_THINKING>(.*?)</REASONING_THINKING>"
    vm = re.search(visual_evidence_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    rm = re.search(reasoning_thinking_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    if not vm or not rm:
        return None, False
    v, r = vm.group(1).strip(), rm.group(1).strip()
    if not v or not r:
        return None, False
    extracted = f"<VISUAL_EVIDENCE>{v}</VISUAL_EVIDENCE>\n<REASONING_THINKING>{r}</REASONING_THINKING>"
    return extracted, True


def prepare_cot_linear_base(result: Dict[str, Any], cot_paragraph: str) -> Tuple[Optional[str], Optional[str]]:
    raw = (result.get("stage2_generated_description") or "").strip()
    if not raw:
        return None, "empty_cot"
    if cot_paragraph == "twoParagraph":
        ext, ok = extract_two_paragraphs(raw)
        if not ok:
            return None, "twoParagraph_invalid"
        return ext, None
    return raw, None


def _bbox_from_result(result: Dict[str, Any], role: str) -> Any:
    if role == "subject":
        for k in ("subject_bbox", "bbox_subject", "subj_bbox"):
            if k in result and result[k] is not None:
                return result[k]
    else:
        for k in ("object_bbox", "bbox_object", "obj_bbox"):
            if k in result and result[k] is not None:
                return result[k]
    return [0, 0, 1, 1]


def build_result_item(
    result: Dict[str, Any],
    predicted_predicate: Optional[str],
    predicted_similarity: Optional[float],
    skip_reason: Optional[str],
) -> Dict[str, Any]:
    sub_s = result.get("subject_score")
    obj_s = result.get("Object_score")
    ranking_score: Optional[float] = None
    if predicted_similarity is not None and sub_s is not None and obj_s is not None:
        ranking_score = float(sub_s) * float(obj_s) * float(predicted_similarity)
    return {
        "image_id": result.get("image_id"),
        "subject_id": result.get("subject_id"),
        "object_id": result.get("object_id"),
        "subject": result.get("subject"),
        "object": result.get("object"),
        "subject_score": sub_s,
        "Object_score": obj_s,
        "predicted_similarity": predicted_similarity,
        "ranking_score": ranking_score,
        "predicted_predicate": predicted_predicate,
        "skip_reason": skip_reason,
    }


def resolve_image_for_pair(image_id: Any, image_dir: Optional[str]) -> Optional[str]:
    if not image_dir:
        return None
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = os.path.join(image_dir, f"{image_id}{ext}")
        if os.path.exists(p):
            return p
    return None


def _get_image_size(path: Optional[str], cache: Dict[str, Tuple[int, int]], default: Tuple[int, int]) -> Tuple[int, int]:
    if not path or not os.path.isfile(path):
        return default
    if path in cache:
        return cache[path]
    try:
        from PIL import Image

        with Image.open(path) as im:
            cache[path] = im.size
            return cache[path]
    except Exception:
        return default


_first_batch_debug = False


def _flush_batch_qwen(
    model: Qwen3VLEmbeddingModelWithLoRA,
    batch_rows: List[Dict[str, Any]],
    pv_dev: Dict[str, Any],
    device: torch.device,
    use_image: bool,
    score_calibration: str,
    query_fusion: str,
    fusion_alpha: float,
    so_prior: Optional[SOPairPrior],
    so_prior_beta: float,
) -> List[Tuple[Dict[str, Any], Optional[str], Optional[float], Optional[str]]]:
    """返回 (result, pred, sim, skip) 列表，与 batch_rows 顺序一致。"""
    global _first_batch_debug
    out: List[Tuple[Dict[str, Any], Optional[str], Optional[float], Optional[str]]] = []
    if not batch_rows:
        return out

    metas = [r["_meta"] for r in batch_rows]

    if query_fusion == "dual_ve_fs":
        ve_texts: List[str] = []
        fs_texts: List[str] = []
        imgs_ve: List[Optional[str]] = []
        imgs_fs: List[Optional[str]] = []
        for m in metas:
            cot = m["cot_dual"]
            ve = extract_query_segment(cot, "visual_evidence")
            fs = extract_query_segment(cot, "final_summary")
            if not ve.strip() or not fs.strip():
                ve = fs = extract_query_segment(cot, "full")
            ve_texts.append(ve)
            fs_texts.append(fs)
            ip = m["image_path"] if use_image else None
            imgs_ve.append(ip)
            imgs_fs.append(ip)
        ve_emb = model.encode_text(ve_texts, imgs_ve)
        fs_emb = model.encode_text(fs_texts, imgs_fs)
        q = fusion_alpha * F.normalize(ve_emb, dim=-1) + (1.0 - fusion_alpha) * F.normalize(fs_emb, dim=-1)
        q = F.normalize(q, dim=-1)
    else:
        texts = [m["query_text"] for m in metas]
        images = [m["image_path"] if use_image else None for m in metas]
        q = model.encode_text(texts, images)

    q = q.to(device=device, dtype=pv_dev["emb"].dtype)
    plb = None
    if so_prior is not None and so_prior_beta > 0:
        plb = so_prior.batch_log_boost(metas, so_prior_beta, device, q.dtype)
    scores_list = batched_predicate_scores_from_embeddings(
        q, pv_dev, score_calibration=score_calibration, prior_log_boost=plb
    )

    if not _first_batch_debug and batch_rows:
        _first_batch_debug = True
        m0 = metas[0]
        print("\n" + "=" * 80)
        print("[eval_stage0_stage3opts] 批内第 1 条样例")
        print("=" * 80)
        print(f"  query_fusion={query_fusion}  score_calibration={score_calibration}")
        print(f"  subject={m0.get('subject_obj', {}).get('class_name')}  object={m0.get('object_obj', {}).get('class_name')}")
        if query_fusion != "dual_ve_fs":
            qt = m0.get("query_text", "")
            print(f"  query_text (前 400 字符): {qt[:400]}...")
        top10 = sorted(scores_list[0], key=lambda x: x["similarity"], reverse=True)[:10]
        for i, s in enumerate(top10, 1):
            print(f"  {i:2d}. {s['predicate']:20s}  {s['similarity']:.6f}")
        print("=" * 80 + "\n")

    for i, row in enumerate(batch_rows):
        scores = scores_list[i]
        best = max(scores, key=lambda x: x["similarity"])
        out.append((row["result"], best["predicate"], float(best["similarity"]), None))
    return out


def process_shard(
    gpu_id: int,
    items: List[Dict[str, Any]],
    model_path: str,
    lora_checkpoint: Optional[str],
    use_image: bool,
    image_dir: Optional[str],
    cot_paragraph: str,
    pooling: str,
    predicate_templates_json: Optional[str],
    no_predicate_templates_json: bool,
    use_predicate_level_families: bool,
    predicate_infer_chunk_size: int,
    infer_batch_size: int,
    use_original_query: bool,
    query_segment: str,
    score_calibration: str,
    query_fusion: str,
    fusion_alpha: float,
    so_prior_path: str,
    so_prior_beta: float,
    result_queue: Queue,
    progress_queue: Queue,
) -> None:
    device_s = f"cuda:{gpu_id}"
    device = torch.device(device_s)
    torch.cuda.set_device(gpu_id)
    try:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 加载模型..."))
        model = Qwen3VLEmbeddingModelWithLoRA(
            model_path=model_path,
            lora_checkpoint=lora_checkpoint,
            use_image=use_image,
            gpu_id=gpu_id,
            pooling_type=pooling,
        )
        model = model.to(device_s)
        model.eval()

        tmpl_path = None if no_predicate_templates_json else predicate_templates_json
        pv = precompute_predicate_vectors_qwen(
            model,
            PREDICATES,
            device,
            tmpl_path,
            use_predicate_level_families,
            predicate_infer_chunk_size,
        )
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 谓词向量 shape={tuple(pv['emb'].shape)}"))

        so_prior: Optional[SOPairPrior] = None
        sp = (so_prior_path or "").strip()
        if sp and so_prior_beta > 0 and os.path.isfile(sp):
            try:
                so_prior = load_so_pair_prior_json(os.path.abspath(sp))
                progress_queue.put((gpu_id, f"GPU{gpu_id}: 已加载 so_prior {sp}"))
            except Exception as e:
                progress_queue.put((gpu_id, f"GPU{gpu_id}: so_prior 加载失败，忽略: {e}"))

        image_size_cache: Dict[str, Tuple[int, int]] = {}
        default_wh = (1024, 1024)

        done = 0
        total = len(items)
        rows_out: List[Dict[str, Any]] = []
        batch: List[Dict[str, Any]] = []
        ib = max(1, int(infer_batch_size))

        def flush() -> None:
            nonlocal batch, rows_out
            if not batch:
                return
            chunk = _flush_batch_qwen(
                model,
                batch,
                pv,
                device,
                use_image,
                score_calibration,
                query_fusion,
                fusion_alpha,
                so_prior,
                so_prior_beta,
            )
            for (res, pred, sim, sk) in chunk:
                rows_out.append(build_result_item(res, pred, sim, sk))
            batch = []

        for result in items:
            cot_linear, skip_reason = prepare_cot_linear_base(result, cot_paragraph)
            raw_full = (result.get("stage2_generated_description") or "").strip()

            if cot_linear is None:
                rows_out.append(build_result_item(result, None, None, skip_reason))
                done += 1
                continue

            image_path = resolve_image_for_pair(result.get("image_id"), image_dir) if use_image or use_original_query else None
            ow, oh = default_wh
            if use_original_query and image_path:
                ow, oh = _get_image_size(image_path, image_size_cache, default_wh)

            subject_obj = {
                "class_name": str(result.get("subject", "")).strip(),
                "bbox": _bbox_from_result(result, "subject"),
            }
            object_obj = {
                "class_name": str(result.get("object", "")).strip(),
                "bbox": _bbox_from_result(result, "object"),
            }

            if query_fusion == "dual_ve_fs":
                query_text = ""
            else:
                query_text = build_pair_query_text(
                    subject_obj,
                    object_obj,
                    cot_linear,
                    ow,
                    oh,
                    use_original_query,
                    query_segment=query_segment,
                )

            meta = {
                "subject_obj": subject_obj,
                "object_obj": object_obj,
                "query_text": query_text,
                "cot_dual": raw_full,
                "image_path": image_path,
            }

            batch.append({"result": result, "_meta": meta})
            if len(batch) >= ib:
                flush()
            done += 1
            if done % 500 == 0 or done == total:
                progress_queue.put((gpu_id, f"GPU{gpu_id}: {done}/{total}"))

        flush()

        result_queue.put({"gpu_id": gpu_id, "rows": rows_out})
    except Exception as e:
        import traceback

        result_queue.put({"gpu_id": gpu_id, "error": f"{e}\n{traceback.format_exc()}"})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage0 pair argmax + Stage3 风格谓词模板 / zscore / so_prior / dual_ve_fs（Qwen3VL LoRA）"
    )
    parser.add_argument("--input_file", type=str, default=DEFAULT_INPUT)
    parser.add_argument("--output_file", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--lora_checkpoint", type=str, default=None)
    parser.add_argument("--no_lora", action="store_true", default=False)
    parser.add_argument("--num_gpus", type=int, default=None)
    parser.add_argument("--use_image", action="store_true", default=False)
    parser.add_argument("--image_dir", type=str, default="/public/home/wangby2025/plusLab/data/vg/VG150")
    parser.add_argument("--cot_paragraph", type=str, default="full", choices=["full", "twoParagraph"])
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "last", "swift"])

    parser.add_argument(
        "--predicate_templates_json",
        type=str,
        default=DEFAULT_PREDICATE_TEMPLATES_JSON,
        help="外置谓词多模板 JSON；与 --no_predicate_templates_json 互斥",
    )
    parser.add_argument("--no_predicate_templates_json", action="store_true", help="单句 The subject is <p> the object")
    parser.add_argument(
        "--no_predicate_level_families",
        action="store_true",
        help="关闭 JSON 内 relation_families + family_templates",
    )
    parser.add_argument("--predicate_infer_chunk_size", type=int, default=128, help="预计算谓词时分批 encode 大小")

    parser.add_argument("--use_original_query", action="store_true", default=False)
    parser.add_argument(
        "--query_segment",
        type=str,
        default="full",
        choices=QUERY_SEGMENT_CHOICES,
        help="CoT 段落（single 模式；dual_ve_fs 下 VE/FS 仍从完整原始 CoT 抽取）",
    )
    parser.add_argument("--infer_batch_size", type=int, default=32, help="每批 encode 的 pair 数")
    parser.add_argument(
        "--score_calibration",
        type=str,
        default="raw",
        choices=("raw", "zscore"),
    )
    parser.add_argument("--query_fusion", type=str, default="single", choices=("single", "dual_ve_fs"))
    parser.add_argument("--fusion_alpha", type=float, default=0.5, help="dual_ve_fs: alpha*VE + (1-alpha)*FS")

    parser.add_argument("--so_prior_json", type=str, default="")
    parser.add_argument("--so_prior_beta", type=float, default=0.0)

    args = parser.parse_args()

    model_path = args.model_path or MODEL_PATH
    if args.no_lora:
        lora_checkpoint = None
    else:
        lora_checkpoint = args.lora_checkpoint or LORA_CHECKPOINT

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

    if not torch.cuda.is_available():
        print("❌ 需要 CUDA")
        return

    total_gpus = torch.cuda.device_count()
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        env = os.environ.get("NUM_GPUS")
        num_gpus_to_use = int(env) if env else total_gpus
    num_gpus = min(num_gpus_to_use, total_gpus)

    print(f"加载输入: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: List[Dict[str, Any]] = data.get("results", [])
    if not results:
        print("❌ results 为空")
        return

    n = len(results)
    print(f"共 {n} 条 pair")
    if num_gpus <= 0:
        print("❌ 无可用 GPU")
        return

    per = math.ceil(n / num_gpus)
    shards: List[List[Dict[str, Any]]] = []
    for g in range(num_gpus):
        s = g * per
        e = min((g + 1) * per, n)
        if s < e:
            shards.append(results[s:e])

    tmpl = None if args.no_predicate_templates_json else args.predicate_templates_json
    use_lvl = not args.no_predicate_level_families

    result_queue: Queue = Queue()
    progress_queue: Queue = Queue()
    processes = []
    for shard_id, shard in enumerate(shards):
        gpu_id = shard_id
        p = Process(
            target=process_shard,
            args=(
                gpu_id,
                shard,
                model_path,
                lora_checkpoint,
                args.use_image,
                args.image_dir if (args.use_image or args.use_original_query) else None,
                args.cot_paragraph,
                args.pooling,
                tmpl,
                args.no_predicate_templates_json,
                use_lvl,
                args.predicate_infer_chunk_size,
                args.infer_batch_size,
                args.use_original_query,
                args.query_segment,
                args.score_calibration,
                args.query_fusion,
                args.fusion_alpha,
                args.so_prior_json,
                args.so_prior_beta,
                result_queue,
                progress_queue,
            ),
        )
        p.start()
        processes.append(p)

    collected = {}
    need = len(shards)
    start_t = time.time()
    while len(collected) < need:
        try:
            msg = result_queue.get(timeout=2.0)
            if "error" in msg:
                print(f"❌ GPU{msg['gpu_id']} 失败:\n{msg['error']}")
                for pr in processes:
                    pr.terminate()
                return
            collected[msg["gpu_id"]] = msg["rows"]
        except Exception:
            pass
        while not progress_queue.empty():
            try:
                gid, m = progress_queue.get_nowait()
                print(f"   {m}", flush=True)
            except Exception:
                break

    for pr in processes:
        pr.join(timeout=5)
        pr.terminate()

    merged: List[Dict[str, Any]] = []
    for gid in sorted(collected.keys()):
        merged.extend(collected[gid])

    def _pair_tiebreak(r: Dict[str, Any]) -> tuple:
        return (
            str(r.get("subject_id", "")),
            str(r.get("object_id", "")),
            str(r.get("subject", "")),
            str(r.get("object", "")),
        )

    def _similarity_sort_key(r: Dict[str, Any]) -> tuple:
        sim = r.get("predicted_similarity")
        return (
            sim is None,
            -(float(sim) if sim is not None else 0.0),
            *_pair_tiebreak(r),
        )

    by_image: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in merged:
        by_image[r.get("image_id")].append(r)

    def _image_key_order(k: Any) -> tuple:
        if k is None:
            return (1, "")
        return (0, str(k))

    def _image_id_json_key(img_id: Any) -> str:
        if img_id is None:
            return "null"
        return str(img_id)

    merged_ordered: List[Dict[str, Any]] = []
    image_pair_counts: Dict[str, int] = {}
    for img_id in sorted(by_image.keys(), key=_image_key_order):
        group = by_image[img_id]
        group.sort(key=_similarity_sort_key)
        n_pairs = len(group)
        image_pair_counts[_image_id_json_key(img_id)] = n_pairs
        for rank, r in enumerate(group, start=1):
            r["rank_in_image"] = rank
            r["num_pairs_in_image"] = n_pairs
        merged_ordered.extend(group)
    merged = merged_ordered

    input_summary = data.get("summary")
    no_sim = sum(1 for x in merged if x.get("predicted_similarity") is None)
    out_doc: Dict[str, Any] = {
        "summary": {
            "method": "stage0_pairs_argmax_per_image_rank_lora_stage3opts",
            "input_file": os.path.abspath(args.input_file),
            "output_file": os.path.abspath(args.output_file),
            "model_path": model_path,
            "lora_checkpoint": lora_checkpoint,
            "predicate_templates_json": tmpl,
            "use_predicate_level_families": use_lvl,
            "use_image": args.use_image,
            "use_original_query": args.use_original_query,
            "image_dir": args.image_dir if (args.use_image or args.use_original_query) else None,
            "cot_paragraph": args.cot_paragraph,
            "pooling": args.pooling,
            "query_segment": args.query_segment,
            "infer_batch_size": args.infer_batch_size,
            "score_calibration": args.score_calibration,
            "query_fusion": args.query_fusion,
            "fusion_alpha": args.fusion_alpha,
            "so_prior_json": args.so_prior_json or None,
            "so_prior_beta": args.so_prior_beta,
            "num_gpus_used": len(shards),
            "total_rows_output": len(merged),
            "skipped_or_no_similarity": no_sim,
            "elapsed_seconds": round(time.time() - start_t, 2),
        },
        "input_summary": input_summary,
        "results": merged,
    }

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2, ensure_ascii=False)

    print(f"✅ 已写入: {args.output_file}")
    print(f"   行数: {len(merged)}，无 predicted_similarity: {no_sim}")


if __name__ == "__main__":
    try:
        import multiprocessing

        if multiprocessing.get_start_method(allow_none=True) != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
