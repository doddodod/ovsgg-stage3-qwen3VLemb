#!/usr/bin/env python
"""
Stage3 Qwen3VLEmbedding 评测脚本（DINO版本，LoRA + MLP，直接从Stage2 CoT文件读取pair）

不需要单独的input_file，直接从stage2 CoT文件中获取所有pair信息。
对每个pair用LoRA+MLP模型计算50个谓词的similarity，每张图保留top-100的三元组预测。

使用方法：
    python eval_stage3_qwen3vl_emb_lora_mlp_dino.py

    python eval_stage3_qwen3vl_emb_lora_mlp_dino.py \
        --stage2_file /path/to/stage2_cot.json \
        --output_file /path/to/output.json \
        --model_path /path/to/Qwen3-VL-Embedding-2B \
        --checkpoint /path/to/lora_mlp/checkpoint \
        --num_gpus 4

    # 使用图像
    python eval_stage3_qwen3vl_emb_lora_mlp_dino.py --use_image

    # twoParagraph模式
    python eval_stage3_qwen3vl_emb_lora_mlp_dino.py --cot_paragraph twoParagraph
"""
import os
import sys
import json
import math
import argparse
import re
from typing import Dict, Any, List, Optional, Tuple
from multiprocessing import Process, Queue, Manager
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Qwen3-VL-Embedding-2B', 'scripts'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'train'))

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
from mlp import ProjectionHead


class Qwen3VLEmbeddingModelWithLoRAAndMLP(nn.Module):
    """Wrapper model that uses Qwen3-VL-Embedding encoder with LoRA + MLP projection head."""

    def __init__(self, model_path, checkpoint, use_image=True,
                 gpu_id=None, pooling='mean'):
        super().__init__()
        self.use_image = use_image
        self.pooling = pooling

        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""

        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
        )

        checkpoint_config = {}
        config_path = os.path.join(checkpoint, "config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    checkpoint_config = json.load(f)
                print(f"{gpu_prefix}Loaded checkpoint config from: {config_path}")
            except Exception as e:
                print(f"{gpu_prefix}Warning: Failed to load checkpoint config: {e}")

        print(f"{gpu_prefix}Loading LoRA checkpoint from: {checkpoint}")
        if not os.path.exists(checkpoint):
            raise ValueError(f"Checkpoint not found: {checkpoint}")
        adapter_config_path = os.path.join(checkpoint, "adapter_config.json")
        if not os.path.exists(adapter_config_path):
            raise ValueError(f"adapter_config.json not found in checkpoint: {checkpoint}")

        self.embedder.model = PeftModel.from_pretrained(
            self.embedder.model, checkpoint, is_trainable=False
        )
        print(f"{gpu_prefix}LoRA checkpoint loaded successfully")
        if isinstance(self.embedder.model, PeftModel):
            self.embedder.model.print_trainable_parameters()

        self.embedder.model.eval()
        for param in self.embedder.model.parameters():
            param.requires_grad = False

        mlp_path = os.path.join(checkpoint, "query_projection.pt")
        if not os.path.exists(mlp_path):
            raise ValueError(f"MLP projection head not found: {mlp_path}")

        mlp_input_dim = checkpoint_config.get('mlp_input_dim', 2048)
        mlp_hidden_dim = checkpoint_config.get('mlp_hidden_dim', 2048)
        mlp_output_dim = checkpoint_config.get('mlp_output_dim', 2048)
        mlp_dropout = checkpoint_config.get('mlp_dropout', 0.1)

        self.query_projection = ProjectionHead(
            input_dim=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=mlp_output_dim,
            dropout=mlp_dropout
        )

        mlp_state_dict = torch.load(mlp_path, map_location='cpu')
        self.query_projection.load_state_dict(mlp_state_dict)
        self.query_projection.eval()
        for param in self.query_projection.parameters():
            param.requires_grad = False

        mlp_params = sum(p.numel() for p in self.query_projection.parameters())
        print(f"{gpu_prefix}MLP projection head loaded: "
              f"in={mlp_input_dim} hidden={mlp_hidden_dim} out={mlp_output_dim} "
              f"params={mlp_params:,}")

    @staticmethod
    def _pooling_mean(hidden_state, attention_mask):
        masked_hidden = hidden_state * attention_mask.unsqueeze(-1).float()
        sum_hidden = masked_hidden.sum(dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1, keepdim=True).float(), min=1e-9)
        return sum_hidden / sum_mask

    @staticmethod
    def _pooling_last_token(hidden_state, attention_mask):
        seq_lengths = attention_mask.sum(dim=1).long()
        last_indices = (seq_lengths - 1).clamp(min=0)
        batch_size = hidden_state.size(0)
        return hidden_state[torch.arange(batch_size, device=hidden_state.device), last_indices, :]

    def encode_text(self, texts, images=None):
        if not texts:
            raise ValueError("encode_text received empty texts list")

        batch_inputs = []
        for i, text in enumerate(texts):
            text_value = text if text and text.strip() else "NULL"
            image_path = images[i] if images is not None else None
            if self.use_image and image_path and os.path.exists(image_path):
                batch_inputs.append({'text': text_value, 'image': image_path})
            else:
                batch_inputs.append({'text': text_value, 'image': None})

        self.embedder.model.eval()
        self.query_projection.eval()

        conversations = []
        for ele in batch_inputs:
            conv = self.embedder.format_model_input(
                text=ele.get('text'), image=ele.get('image'),
                video=ele.get('video'), instruction=ele.get('instruction'),
                fps=ele.get('fps'), max_frames=ele.get('max_frames')
            )
            if not conv or len(conv) < 2:
                raise ValueError(f"format_model_input returned invalid conversation: {conv}")
            conversations.append(conv)

        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.embedder.model.device) for k, v in processed_inputs.items()}

        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            mask = processed_inputs.get('attention_mask')
            if self.pooling == 'last_token':
                embeddings_raw = self._pooling_last_token(outputs.last_hidden_state, mask)
            else:
                embeddings_raw = self._pooling_mean(outputs.last_hidden_state, mask)

            embeddings_raw = embeddings_raw.to(self.query_projection.fc1.weight.dtype)
            embeddings = self.query_projection(embeddings_raw)
        return embeddings


PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with"
]

STAGE2_FILE = "/public/home/wangby2025/plusLab/GroundingDINO/data_for_ovsgg/stage1_wholepic_recall/test_2000_images_dino_swinb_20_20_sgdet_raw_img_stage1_pairs_stage2_CoT.json"
OUTPUT_FILE = "/public/home/wangby2025/plusLab/GroundingDINO/data_for_ovsgg/stage3_data/trainEmb/lora_mlp/test_2000_images_dino_swinb_20_20_dino_qwen3vl4b_CoT_lora_mlp_meanEval_overall.json"
MODEL_PATH = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B"
CHECKPOINT = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/train_embedding/outputs/contrastive_lora_mlp_qwen3vlInstruct_extendedNeg_qwen30b/best_model_eval"


def extract_two_paragraphs(cot_description):
    if not cot_description or not cot_description.strip():
        return None, False
    ve_match = re.search(r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>', cot_description, re.DOTALL | re.IGNORECASE)
    rt_match = re.search(r'<REASONING_THINKING>(.*?)</REASONING_THINKING>', cot_description, re.DOTALL | re.IGNORECASE)
    if not ve_match or not rt_match:
        return None, False
    ve_text = ve_match.group(1).strip()
    rt_text = rt_match.group(1).strip()
    if not ve_text or not rt_text:
        return None, False
    return f"<VISUAL_EVIDENCE>{ve_text}</VISUAL_EVIDENCE>\n<REASONING_THINKING>{rt_text}</REASONING_THINKING>", True


def compute_similarity(query_emb, predicate_emb):
    if query_emb.dim() == 1:
        query_emb = query_emb.unsqueeze(0)
    if predicate_emb.dim() == 1:
        predicate_emb = predicate_emb.unsqueeze(0)
    q = F.normalize(query_emb, p=2, dim=-1)
    p = F.normalize(predicate_emb, p=2, dim=-1)
    return torch.sum(q * p, dim=-1).item()


def precompute_predicate_vectors(model, predicates, progress_queue=None, gpu_id=None):
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: precomputing predicate vectors (with MLP projection)..."))
    vecs = []
    for idx, pred in enumerate(predicates):
        emb = model.encode_text([f"The subject is {pred} the object."], [None])
        vecs.append(emb)
        if (idx + 1) % 10 == 0 and progress_queue is not None and gpu_id is not None:
            progress_queue.put((gpu_id, f"GPU{gpu_id}: predicate vectors {idx+1}/{len(predicates)}"))
    vecs = torch.cat(vecs, dim=0)
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: predicate vectors done, shape: {vecs.shape}"))
    return vecs


def resolve_image_path(image_path, image_dir=None):
    if not image_path:
        return None
    if os.path.isabs(image_path):
        return image_path
    if image_dir:
        return os.path.join(image_dir, image_path)
    return image_path


def load_stage2_data(stage2_file, cot_paragraph='full'):
    """Load stage2 CoT file and group pairs by image_id."""
    print(f"Loading Stage2 CoT data: {stage2_file}")
    print(f"  CoT paragraph mode: {cot_paragraph}")
    with open(stage2_file, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    results = raw.get('results', [])

    per_image = {}
    skipped_empty = 0
    skipped_segments = 0

    for item in results:
        cot = item.get('stage2_generated_description', '').strip()
        if not cot:
            skipped_empty += 1
            continue
        if cot_paragraph == 'twoParagraph':
            cot, valid = extract_two_paragraphs(cot)
            if not valid:
                skipped_segments += 1
                continue

        image_id = item['image_id']
        pair_info = {
            'image_id': image_id,
            'image_path': item.get('image_path', ''),
            'subject_id': item.get('subject_id'),
            'subject_name': item.get('subject_name', item.get('subject', '')),
            'object_id': item.get('object_id'),
            'object_name': item.get('object_name', item.get('object', '')),
            'pair_score': item.get('pair_score', 0.0),
            'cot_description': cot,
        }
        per_image.setdefault(image_id, []).append(pair_info)

    total_valid = sum(len(v) for v in per_image.values())
    print(f"  Loaded {total_valid} valid pairs across {len(per_image)} images")
    if skipped_empty:
        print(f"  Skipped {skipped_empty} pairs with empty CoT")
    if skipped_segments:
        print(f"  Skipped {skipped_segments} pairs missing required segments (twoParagraph mode)")
    return per_image


def process_data_shard(gpu_id, data_shard, model_path, checkpoint,
                       predicate_vectors_dict, result_queue, progress_queue,
                       use_image=False, image_dir=None, pooling='mean'):
    """Process a shard of images on a specific GPU."""
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)

    try:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: loading model (LoRA + MLP)..."))
        model = Qwen3VLEmbeddingModelWithLoRAAndMLP(
            model_path=model_path, checkpoint=checkpoint,
            use_image=use_image, gpu_id=gpu_id, pooling=pooling
        )
        model = model.to(device)
        model.eval()
        progress_queue.put((gpu_id, f"GPU{gpu_id}: model loaded (LoRA + MLP)"))

        if gpu_id not in predicate_vectors_dict:
            pred_vecs = precompute_predicate_vectors(model, PREDICATES, progress_queue, gpu_id)
            predicate_vectors_dict[gpu_id] = pred_vecs.cpu()
        else:
            pred_vecs = predicate_vectors_dict[gpu_id].to(device)
            progress_queue.put((gpu_id, f"GPU{gpu_id}: using shared predicate vectors"))

        if isinstance(pred_vecs, torch.Tensor) and pred_vecs.device.type == 'cpu':
            pred_vecs = predicate_vectors_dict[gpu_id].to(device)

        all_candidates = {}
        processed = 0
        total = len(data_shard)

        for image_id, pairs in data_shard.items():
            image_candidates = []
            for pair in pairs:
                cot = pair['cot_description']
                query_image = None
                if use_image:
                    resolved = resolve_image_path(pair['image_path'], image_dir)
                    if resolved and os.path.exists(resolved):
                        query_image = resolved

                query_images = [query_image] if query_image else [None]
                query_emb = model.encode_text([cot], query_images)

                for i, predicate in enumerate(PREDICATES):
                    sim = compute_similarity(query_emb, pred_vecs[i:i+1])
                    image_candidates.append({
                        'image_id': image_id,
                        'image_path': pair['image_path'],
                        'subject_id': pair['subject_id'],
                        'subject_name': pair['subject_name'],
                        'object_id': pair['object_id'],
                        'object_name': pair['object_name'],
                        'pair_score': pair['pair_score'],
                        'predicted_predicate': predicate,
                        'predicate_similarity': sim,
                        'overall_score': pair['pair_score'] * sim,
                    })

            all_candidates[image_id] = image_candidates
            processed += 1
            if processed % 10 == 0 or processed == total:
                progress_queue.put((gpu_id, f"GPU{gpu_id}: {processed}/{total} images ({processed*100//total}%)"))

        result_queue.put({'gpu_id': gpu_id, 'candidates': all_candidates})
        progress_queue.put((gpu_id, f"GPU{gpu_id}: done processing {processed} images"))

    except Exception as e:
        import traceback
        error_msg = f"GPU{gpu_id} failed: {e}\n{traceback.format_exc()}"
        print(error_msg)
        result_queue.put({'gpu_id': gpu_id, 'error': error_msg})
        progress_queue.put((gpu_id, error_msg))


def main():
    parser = argparse.ArgumentParser(
        description='Stage3 predicate prediction from Stage2 CoT (DINO pipeline, LoRA + MLP)')
    parser.add_argument('--num_gpus', type=int, default=None)
    parser.add_argument('--stage2_file', type=str, default=None)
    parser.add_argument('--output_file', type=str, default=None)
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--use_image', action='store_true', default=False)
    parser.add_argument('--image_dir', type=str,
                        default='/public/home/wangby2025/plusLab/data/vg/VG150')
    parser.add_argument('--cot_paragraph', type=str, default='full',
                        choices=['full', 'twoParagraph'])
    parser.add_argument('--pooling', type=str, default='mean',
                        choices=['mean', 'last_token'])
    parser.add_argument('--top_k', type=int, default=100,
                        help='Per-image top-k candidates to keep (default: 100)')
    args = parser.parse_args()

    stage2_file = args.stage2_file or STAGE2_FILE
    output_file = args.output_file or OUTPUT_FILE
    model_path = args.model_path or MODEL_PATH
    checkpoint = args.checkpoint or CHECKPOINT

    config_path = os.path.join(checkpoint, "config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                cfg = json.load(f)
            if 'model_path' in cfg:
                model_path = cfg['model_path']
                print(f"Read model_path from checkpoint config: {model_path}")
        except Exception as e:
            print(f"Warning: cannot read checkpoint config: {e}")

    print("=" * 80)
    print("Stage3 Predicate Prediction (DINO pipeline, LoRA + MLP)")
    print("=" * 80)
    print(f"  Stage2 file : {stage2_file}")
    print(f"  Output file : {output_file}")
    print(f"  Model       : {model_path}")
    print(f"  Checkpoint  : {checkpoint}")
    print(f"  Use image   : {args.use_image}")
    print(f"  CoT mode    : {args.cot_paragraph}")
    print(f"  Pooling     : {args.pooling}")
    print(f"  Top-k       : {args.top_k}")
    print("=" * 80)

    if not torch.cuda.is_available():
        print("Error: no CUDA device available")
        return

    total_gpus = torch.cuda.device_count()
    print(f"\nDetected {total_gpus} GPU(s)")
    for i in range(total_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        env_val = os.environ.get('NUM_GPUS')
        num_gpus_to_use = int(env_val) if env_val else total_gpus
    num_gpus = min(num_gpus_to_use, total_gpus)
    print(f"Using {num_gpus} GPU(s)")

    per_image_data = load_stage2_data(stage2_file, cot_paragraph=args.cot_paragraph)

    image_ids = sorted(per_image_data.keys())
    total_images = len(image_ids)
    print(f"\nTotal images to process: {total_images}")

    if total_images == 0:
        print("Error: no valid data to process")
        return

    images_per_gpu = math.ceil(total_images / num_gpus)
    data_shards = []
    for i in range(num_gpus):
        start = i * images_per_gpu
        end = min((i + 1) * images_per_gpu, total_images)
        shard = {img_id: per_image_data[img_id] for img_id in image_ids[start:end]}
        data_shards.append(shard)
        n_pairs = sum(len(v) for v in shard.values())
        print(f"  GPU {i}: {len(shard)} images, {n_pairs} pairs")

    print(f"\nStarting multi-GPU inference (LoRA + MLP)...\n")

    manager = Manager()
    predicate_vectors_dict = manager.dict()
    result_queue = Queue()
    progress_queue = Queue()

    processes = []
    for gpu_id in range(num_gpus):
        if data_shards[gpu_id]:
            p = Process(
                target=process_data_shard,
                args=(gpu_id, data_shards[gpu_id], model_path, checkpoint,
                      predicate_vectors_dict, result_queue, progress_queue,
                      args.use_image, args.image_dir, args.pooling)
            )
            p.start()
            processes.append(p)
            print(f"  Started GPU {gpu_id} process")

    completed_gpus = set()
    progress_messages = {}
    all_results = {}
    last_print_time = time.time()

    while len(completed_gpus) < len(processes):
        current_time = time.time()
        if current_time - last_print_time >= 0.5 or not progress_queue.empty():
            while not progress_queue.empty():
                try:
                    gid, msg = progress_queue.get_nowait()
                    progress_messages[gid] = msg
                except:
                    break
            for gid in range(num_gpus):
                if gid in progress_messages:
                    print(f"  {progress_messages[gid]}", flush=True)
            last_print_time = current_time

        try:
            result = result_queue.get(timeout=0.1)
            if 'error' in result:
                print(f"\nGPU {result['gpu_id']} failed: {result['error']}", flush=True)
                completed_gpus.add(result['gpu_id'])
            else:
                all_results[result['gpu_id']] = result
                completed_gpus.add(result['gpu_id'])
                print(f"\n  GPU {result['gpu_id']} finished", flush=True)
        except:
            pass

    for p in processes:
        p.join()
        p.terminate()

    print("\nAll GPUs finished. Merging results...")

    per_image_candidates = {}
    for gpu_id in sorted(all_results.keys()):
        result = all_results[gpu_id]
        if 'error' in result:
            continue
        for image_id, candidates in result['candidates'].items():
            per_image_candidates[image_id] = candidates

    top_k = args.top_k
    output_records = []
    total_kept = 0

    for image_id in sorted(per_image_candidates.keys()):
        candidates = per_image_candidates[image_id]
        sorted_cands = sorted(candidates, key=lambda x: x['overall_score'], reverse=True)
        top_cands = sorted_cands[:min(top_k, len(sorted_cands))]
        output_records.extend(top_cands)
        total_kept += len(top_cands)

    total_pairs = sum(len(v) for v in per_image_data.values())
    total_candidates = sum(len(v) for v in per_image_candidates.values())
    print(f"\nSummary:")
    print(f"  Images processed : {len(per_image_candidates)}")
    print(f"  Total pairs      : {total_pairs}")
    print(f"  Total candidates : {total_candidates} ({total_pairs} pairs x {len(PREDICATES)} predicates)")
    print(f"  Top-{top_k} kept  : {total_kept}")

    print(f"\nSaving to: {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    output_data = {
        'summary': {
            'stage2_file': stage2_file,
            'model_path': model_path,
            'checkpoint': checkpoint,
            'use_image': args.use_image,
            'cot_paragraph': args.cot_paragraph,
            'pooling': args.pooling,
            'top_k': top_k,
            'total_images': len(per_image_candidates),
            'total_pairs': total_pairs,
            'total_candidates_kept': total_kept,
        },
        'results': output_records,
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print("Done!")


if __name__ == "__main__":
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
