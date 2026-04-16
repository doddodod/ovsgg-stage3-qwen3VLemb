#!/usr/bin/env python
"""
与 eval_stage2_pairs_argmax_rank_lora.py 相同推理：每条 result 用 CoT 与 50 个谓词算相似度，argmax 为谓词预测。

区别：同一 image_id 内仅按 predicted_similarity 降序得到 rank_in_image（无相似度的条目排在该图最后；同分按 subject_id/object_id 等稳定次序）。
不计算任何依赖 GT 的指标。适配含 results + stage2_generated_description 的 stage0 JSON（可无 subject_score / Object_score）。

用法示例：
    python eval_stage0_pairs_argmax_rank_by_similarity_lora.py
    python eval_stage0_pairs_argmax_rank_by_similarity_lora.py --num_gpus 4 --cot_paragraph twoParagraph
    python eval_stage0_pairs_argmax_rank_by_similarity_lora.py --no_lora
"""
import os
import sys
import json
import math
import argparse
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from multiprocessing import Process, Queue
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Qwen3-VL-Embedding-2B', 'scripts'))

_patched_func = None
try:
    from qwen_vl_utils.vision_process import process_vision_info as _original_process_vision_info
    import qwen_vl_utils.vision_process

    def _patched_process_vision_info(*args, **kwargs):
        kwargs.pop('image_patch_size', None)
        kwargs.pop('return_video_metadata', None)
        kwargs.pop('return_video_kwargs', None)
        result = _original_process_vision_info(*args, **kwargs)
        if isinstance(result, tuple):
            if len(result) == 2:
                images, video_inputs = result
                video_kwargs = {'do_sample_frames': False}
                return images, video_inputs, video_kwargs
            elif len(result) == 3:
                return result
            else:
                return result[0] if len(result) > 0 else None, result[1] if len(result) > 1 else None, {'do_sample_frames': False}
        else:
            return result, None, {'do_sample_frames': False}

    qwen_vl_utils.vision_process.process_vision_info = _patched_process_vision_info
    _patched_func = _patched_process_vision_info
except ImportError:
    pass

import qwen3_vl_embedding
if _patched_func is not None:
    qwen3_vl_embedding.process_vision_info = _patched_func

from qwen3_vl_embedding import Qwen3VLEmbedder


class Qwen3VLEmbeddingModelWithLoRA(nn.Module):
    """与 eval_stage3_qwen3vl_emb_lora.py 一致的封装（可选 LoRA）。"""

    def __init__(
        self,
        model_path: str,
        lora_checkpoint: Optional[str] = None,
        use_image: bool = True,
        gpu_id: Optional[int] = None,
        pooling_type: str = 'mean',
    ):
        super().__init__()
        self.use_image = use_image
        self.pooling_type = pooling_type.lower()
        if self.pooling_type not in ('mean', 'last', 'swift'):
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
                batch_inputs.append({'text': text_value, 'image': image_path})
            else:
                batch_inputs.append({'text': text_value, 'image': None})

        self.embedder.model.eval()
        conversations = []
        for ele in batch_inputs:
            conv = self.embedder.format_model_input(
                text=ele.get('text'),
                image=ele.get('image'),
                video=ele.get('video'),
                instruction=ele.get('instruction'),
                fps=ele.get('fps'),
                max_frames=ele.get('max_frames'),
            )
            conversations.append(conv)

        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.embedder.model.device) for k, v in processed_inputs.items()}

        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            mask = processed_inputs.get('attention_mask')
            if self.pooling_type == 'swift':
                embeddings = self._pooling_swift(outputs.last_hidden_state, mask)
            elif self.pooling_type == 'last':
                embeddings = self._pooling_last_token(outputs.last_hidden_state, mask)
            else:
                embeddings = self._pooling_mean(outputs.last_hidden_state, mask)
        return embeddings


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

DEFAULT_INPUT = "/public/home/wangby2025/plusLab/data/vg/ovsgg/stage0_test2000_cot0412_all.json"
DEFAULT_OUTPUT = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/supervised_exp/stage0_2000_qwen3vl4b_CoT_argmax_rank_by_similarity_emb_supervised_3k_predcls_sampled_cot0412_multipos_eval0412.json"
MODEL_PATH = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B"
LORA_CHECKPOINT = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/model-supervised-tune-embedding-3k-predcls-sampled-cot0412-multipos/best_model_eval"

def extract_two_paragraphs(cot_description: str) -> Tuple[Optional[str], bool]:
    if not cot_description or not cot_description.strip():
        return None, False
    visual_evidence_pattern = r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>'
    reasoning_thinking_pattern = r'<REASONING_THINKING>(.*?)</REASONING_THINKING>'
    vm = re.search(visual_evidence_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    rm = re.search(reasoning_thinking_pattern, cot_description, re.DOTALL | re.IGNORECASE)
    if not vm or not rm:
        return None, False
    v, r = vm.group(1).strip(), rm.group(1).strip()
    if not v or not r:
        return None, False
    extracted = (
        f"<VISUAL_EVIDENCE>{v}</VISUAL_EVIDENCE>\n"
        f"<REASONING_THINKING>{r}</REASONING_THINKING>"
    )
    return extracted, True


def prepare_cot(result: Dict[str, Any], cot_paragraph: str) -> Tuple[Optional[str], Optional[str]]:
    raw = (result.get('stage2_generated_description') or '').strip()
    if not raw:
        return None, 'empty_cot'
    if cot_paragraph == 'twoParagraph':
        ext, ok = extract_two_paragraphs(raw)
        if not ok:
            return None, 'twoParagraph_invalid'
        return ext, None
    return raw, None


def build_result_item(
    result: Dict[str, Any],
    predicted_predicate: Optional[str],
    predicted_similarity: Optional[float],
    skip_reason: Optional[str],
) -> Dict[str, Any]:
    """输出 results 中单条（不含 rank_in_image / num_pairs_in_image，排序后由 main 写入）。"""
    sub_s = result.get('subject_score')
    obj_s = result.get('Object_score')
    ranking_score: Optional[float] = None
    if predicted_similarity is not None and sub_s is not None and obj_s is not None:
        ranking_score = float(sub_s) * float(obj_s) * float(predicted_similarity)

    return {
        'image_id': result.get('image_id'),
        'subject_id': result.get('subject_id'),
        'object_id': result.get('object_id'),
        'subject': result.get('subject'),
        'object': result.get('object'),
        'subject_score': sub_s,
        'Object_score': obj_s,
        'predicted_similarity': predicted_similarity,
        'ranking_score': ranking_score,
        'predicted_predicate': predicted_predicate,
        'skip_reason': skip_reason,
    }


def compute_similarity(query_emb: torch.Tensor, predicate_emb: torch.Tensor) -> float:
    if query_emb.dim() == 1:
        query_emb = query_emb.unsqueeze(0)
    if predicate_emb.dim() == 1:
        predicate_emb = predicate_emb.unsqueeze(0)
    q = F.normalize(query_emb, p=2, dim=-1)
    p = F.normalize(predicate_emb, p=2, dim=-1)
    return torch.sum(q * p, dim=-1).item()


def precompute_predicate_vectors(model: Qwen3VLEmbeddingModelWithLoRA, predicates: List[str], device: str) -> torch.Tensor:
    vecs = []
    for pred in predicates:
        text = f"The subject is {pred} the object."
        emb = model.encode_text([text], [None])
        vecs.append(emb)
    return torch.cat(vecs, dim=0)


def resolve_image_for_pair(image_id: Any, image_dir: Optional[str]) -> Optional[str]:
    if not image_dir:
        return None
    for ext in ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'):
        p = os.path.join(image_dir, f"{image_id}{ext}")
        if os.path.exists(p):
            return p
    return None


def score_predicates_for_cot(
    model: Qwen3VLEmbeddingModelWithLoRA,
    cot_text: str,
    predicate_vectors: torch.Tensor,
    device: str,
    use_image: bool,
    image_path: Optional[str],
) -> List[Dict[str, Any]]:
    query_text = cot_text.strip()
    query_image = None
    if use_image and image_path and os.path.exists(image_path):
        query_image = image_path
    query_embeddings = model.encode_text([query_text], [query_image])
    out = []
    with torch.no_grad():
        for i, predicate in enumerate(PREDICATES):
            pred_vec = predicate_vectors[i : i + 1]
            sim = compute_similarity(query_embeddings, pred_vec)
            out.append({'predicate': predicate, 'similarity': sim})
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
    result_queue: Queue,
    progress_queue: Queue,
) -> None:
    device = f'cuda:{gpu_id}'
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
        model = model.to(device)
        model.eval()

        predicate_vectors = precompute_predicate_vectors(model, PREDICATES, device).to(device)

        done = 0
        total = len(items)
        rows_out = []

        for result in items:
            cot, skip_reason = prepare_cot(result, cot_paragraph)
            if cot is None:
                rows_out.append(
                    build_result_item(result, None, None, skip_reason)
                )
                done += 1
                continue

            image_path = None
            if use_image:
                image_path = resolve_image_for_pair(result.get('image_id'), image_dir)

            scores = score_predicates_for_cot(
                model, cot, predicate_vectors, device, use_image, image_path
            )
            best = max(scores, key=lambda x: x['similarity'])
            rows_out.append(
                build_result_item(result, best['predicate'], best['similarity'], None)
            )

            done += 1
            if done % 500 == 0 or done == total:
                progress_queue.put((gpu_id, f"GPU{gpu_id}: {done}/{total}"))

        result_queue.put({'gpu_id': gpu_id, 'rows': rows_out})
    except Exception as e:
        import traceback
        result_queue.put({'gpu_id': gpu_id, 'error': f"{e}\n{traceback.format_exc()}"})


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Argmax predicate by CoT–predicate similarity; per-image rank by predicted_similarity descending only (no GT metrics).'
    )
    parser.add_argument('--input_file', type=str, default=DEFAULT_INPUT, help='JSON 含 results 列表（如 stage0_2000_qwen3vl4b_CoT.json）')
    parser.add_argument('--output_file', type=str, default=DEFAULT_OUTPUT, help='输出 JSON 路径')
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--lora_checkpoint', type=str, default=None)
    parser.add_argument('--no_lora', action='store_true', default=False)
    parser.add_argument('--num_gpus', type=int, default=None)
    parser.add_argument('--use_image', action='store_true', default=False)
    parser.add_argument('--image_dir', type=str, default='/public/home/wangby2025/plusLab/data/vg/VG150')
    parser.add_argument('--cot_paragraph', type=str, default='full', choices=['full', 'twoParagraph'])
    parser.add_argument('--pooling', type=str, default='mean', choices=['mean', 'last', 'swift'])
    args = parser.parse_args()

    input_file = args.input_file
    output_file = args.output_file
    model_path = args.model_path or MODEL_PATH
    if args.no_lora:
        lora_checkpoint = None
    else:
        lora_checkpoint = args.lora_checkpoint or LORA_CHECKPOINT

    if lora_checkpoint:
        cfg = os.path.join(lora_checkpoint, 'config.json')
        if os.path.exists(cfg):
            try:
                with open(cfg, 'r', encoding='utf-8') as f:
                    c = json.load(f)
                if c.get('model_path'):
                    model_path = c['model_path']
                    print(f"📂 从 checkpoint config 读取 model_path: {model_path}")
            except Exception as e:
                print(f"⚠️ 读取 checkpoint config 失败: {e}")

    if not torch.cuda.is_available():
        print('❌ 需要 CUDA')
        return

    total_gpus = torch.cuda.device_count()
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        env = os.environ.get('NUM_GPUS')
        num_gpus_to_use = int(env) if env else total_gpus
    num_gpus = min(num_gpus_to_use, total_gpus)

    print(f'加载输入: {input_file}')
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results: List[Dict[str, Any]] = data.get('results', [])
    if not results:
        print('❌ results 为空')
        return

    n = len(results)
    print(f'共 {n} 条 pair')

    if num_gpus <= 0:
        print('❌ 无可用 GPU')
        return

    per = math.ceil(n / num_gpus)
    shards: List[List[Dict[str, Any]]] = []
    for g in range(num_gpus):
        s = g * per
        e = min((g + 1) * per, n)
        if s < e:
            shards.append(results[s:e])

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
                args.image_dir if args.use_image else None,
                args.cot_paragraph,
                args.pooling,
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
            if 'error' in msg:
                print(f"❌ GPU{msg['gpu_id']} 失败:\n{msg['error']}")
                for p in processes:
                    p.terminate()
                return
            collected[msg['gpu_id']] = msg['rows']
        except Exception:
            pass
        while not progress_queue.empty():
            try:
                gid, m = progress_queue.get_nowait()
                print(f'   {m}', flush=True)
            except Exception:
                break

    for p in processes:
        p.join(timeout=5)
        p.terminate()

    merged: List[Dict[str, Any]] = []
    for gid in sorted(collected.keys()):
        merged.extend(collected[gid])

    def _pair_tiebreak(r: Dict[str, Any]) -> tuple:
        return (
            str(r.get('subject_id', '')),
            str(r.get('object_id', '')),
            str(r.get('subject', '')),
            str(r.get('object', '')),
        )

    def _similarity_sort_key(r: Dict[str, Any]) -> tuple:
        sim = r.get('predicted_similarity')
        return (
            sim is None,
            -(float(sim) if sim is not None else 0.0),
            *_pair_tiebreak(r),
        )

    by_image: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in merged:
        by_image[r.get('image_id')].append(r)

    def _image_key_order(k: Any) -> tuple:
        if k is None:
            return (1, '')
        return (0, str(k))

    def _image_id_json_key(img_id: Any) -> str:
        if img_id is None:
            return 'null'
        return str(img_id)

    merged_ordered: List[Dict[str, Any]] = []
    image_pair_counts: Dict[str, int] = {}
    for img_id in sorted(by_image.keys(), key=_image_key_order):
        group = by_image[img_id]
        group.sort(key=_similarity_sort_key)
        n_pairs = len(group)
        image_pair_counts[_image_id_json_key(img_id)] = n_pairs
        for rank, r in enumerate(group, start=1):
            r['rank_in_image'] = rank
            r['num_pairs_in_image'] = n_pairs
        merged_ordered.extend(group)
    merged = merged_ordered

    input_summary = data.get('summary')
    no_sim = sum(1 for x in merged if x.get('predicted_similarity') is None)
    out_doc: Dict[str, Any] = {
        'summary': {
            'method': 'stage0_pairs_argmax_per_image_rank_lora_by_predicted_similarity_only',
            'ranking_rule': 'rank_in_image per image_id: sort by predicted_similarity descending; rows with null predicted_similarity last; ties broken by subject_id, object_id, subject, object',
            'input_file': os.path.abspath(input_file),
            'output_file': os.path.abspath(output_file),
            'total_results_in_file': len(results),
            'num_images': len(by_image),
            'image_pair_counts': image_pair_counts,
            'total_rows_output': len(merged),
            'skipped_or_no_similarity': no_sim,
            'model_path': model_path,
            'lora_checkpoint': lora_checkpoint,
            'use_image': args.use_image,
            'image_dir': args.image_dir if args.use_image else None,
            'cot_paragraph': args.cot_paragraph,
            'pooling': args.pooling,
            'num_gpus_used': len(shards),
            'elapsed_seconds': round(time.time() - start_t, 2),
        },
        'input_summary': input_summary,
        'results': merged,
    }

    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(out_doc, f, indent=2, ensure_ascii=False)

    print(f'✅ 已写入: {output_file}')
    print(f'   行数: {len(merged)}，无 predicted_similarity: {no_sim}')


if __name__ == '__main__':
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
