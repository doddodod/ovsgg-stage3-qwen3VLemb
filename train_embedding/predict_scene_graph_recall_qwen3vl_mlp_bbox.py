"""
Qwen3VL-Embedding-2B + MLP based Scene Graph Prediction with Per-Image Recall@50 Evaluation
Using bbox tokens and object ref tokens in query (similar to predict_scene_graph_recall.py)

This script combines:
1. Qwen3VL-Embedding-2B + MLP prediction with bbox tokens
2. Evaluation logic from predict_scene_graph_recall.py
"""

import json
import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import os
import sys
import argparse
from multiprocessing import Process, Queue, Manager
import math

# Add the Qwen3-VL-Embedding-2B scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Qwen3-VL-Embedding-2B', 'scripts'))

# Add the train directory to path for ProjectionHead
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'train'))

# Monkey-patch process_vision_info to handle unsupported parameters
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
from peft import PeftModel
import torch.nn as nn


# 50个谓词列表（与predict_scene_graph_recall.py保持一致）
PREDICATES = [
    "above", "across", "against", "along", "and", "at", "attached to", "behind",
    "belonging to", "between", "carrying", "covered in", "covering", "eating",
    "flying in", "for", "from", "growing on", "hanging from", "has", "holding",
    "in", "in front of", "laying on", "looking at", "lying on", "made of",
    "mounted on", "near", "of", "on", "on back of", "over", "painted on",
    "parked on", "part of", "playing", "riding", "says", "sitting on",
    "standing on", "to", "under", "using", "walking in", "walking on",
    "watching", "wearing", "wears", "with", "no relation"
]

# 默认配置
INPUT_FILE = "/public/home/wangby2025/plusLab/VLM2Vec/infer/test_2000_images.json"
OUTPUT_FILE = "/public/home/wangby2025/plusLab/outputs/test_2000_recall/qwen3vlemb_mlp_stage1_baseline.json"
NUM_GPUS = None  # None表示使用所有GPU
MODEL_PATH = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B"
CHECKPOINT = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/train_embedding/outputs/contrastive_lora_mlp_qwen3vlInstruct/best_model_eval"


def format_bbox_as_special_token(bbox, normalize=True, original_width=1024, original_height=1024):
    """将边界框转换为Qwen3-VL的special token格式（与Qwen2-VL相同）"""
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

def format_object_with_ref(object_label):
    """将物体标签包装在对象引用token中"""
    return f"<|object_ref_start|>{object_label}<|object_ref_end|>"


class Qwen3VLRetriever:
    """Qwen3VL-Embedding-2B + MLP based predicate retriever."""
    
    def __init__(self, model_path: str, checkpoint: str, device: str = None, 
                 use_image: bool = True, gpu_id: Optional[int] = None):
        """
        Initialize Qwen3VL-Embedding-2B + MLP model.
        
        Args:
            model_path: Path to Qwen3VL-Embedding-2B base model
            checkpoint: Path to checkpoint directory (containing LoRA adapter and MLP)
            device: Device to run on (default: auto-detect)
            use_image: Whether to use images in encoding
            gpu_id: GPU ID for multi-GPU environments
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_image = use_image
        
        # GPU identifier for multi-GPU environments
        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""
        
        print(f"{gpu_prefix}Loading Qwen3VL-Embedding-2B model from: {model_path}")
        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
            **{}
        )
        
        # Load checkpoint config to get MLP parameters
        config_path = os.path.join(checkpoint, "config.json")
        checkpoint_config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    checkpoint_config = json.load(f)
                    print(f"{gpu_prefix}📂 Loaded checkpoint config from: {config_path}")
            except Exception as e:
                print(f"{gpu_prefix}⚠️  Warning: Failed to load checkpoint config: {e}")
        
        # Load LoRA checkpoint
        print(f"{gpu_prefix}📂 Loading LoRA checkpoint from: {checkpoint}")
        if not os.path.exists(checkpoint):
            raise ValueError(f"Checkpoint not found: {checkpoint}")
        
        # Check if adapter_config.json exists
        adapter_config_path = os.path.join(checkpoint, "adapter_config.json")
        if not os.path.exists(adapter_config_path):
            raise ValueError(f"adapter_config.json not found in checkpoint: {checkpoint}")
        
        # Load LoRA adapter using PeftModel
        self.embedder.model = PeftModel.from_pretrained(
            self.embedder.model,
            checkpoint,
            is_trainable=False
        )
        
        # Set model to eval mode
        self.embedder.model.eval()
        
        # Freeze all parameters (including LoRA)
        for param in self.embedder.model.parameters():
            param.requires_grad = False
        
        print(f"{gpu_prefix}✅ LoRA checkpoint loaded successfully")
        
        # Load MLP projection head
        mlp_path = os.path.join(checkpoint, "query_projection.pt")
        if not os.path.exists(mlp_path):
            raise ValueError(f"MLP projection head not found: {mlp_path}")
        
        print(f"{gpu_prefix}📂 Loading MLP projection head from: {mlp_path}")
        
        # Get MLP parameters from config or use defaults
        mlp_input_dim = checkpoint_config.get('mlp_input_dim', 2048)
        mlp_hidden_dim = checkpoint_config.get('mlp_hidden_dim', 2048)
        mlp_output_dim = checkpoint_config.get('mlp_output_dim', 2048)
        mlp_dropout = checkpoint_config.get('mlp_dropout', 0.1)
        
        # Create MLP projection head
        self.query_projection = ProjectionHead(
            input_dim=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=mlp_output_dim,
            dropout=mlp_dropout
        )
        
        # Load MLP weights
        try:
            mlp_state_dict = torch.load(mlp_path, map_location='cpu')
            self.query_projection.load_state_dict(mlp_state_dict)
            self.query_projection.eval()
            
            # Freeze MLP parameters
            for param in self.query_projection.parameters():
                param.requires_grad = False
            
            # Move to device
            self.query_projection = self.query_projection.to(device)
            
            print(f"{gpu_prefix}✅ MLP projection head loaded successfully")
            print(f"{gpu_prefix}📊 MLP Parameters: input_dim={mlp_input_dim}, hidden_dim={mlp_hidden_dim}, output_dim={mlp_output_dim}")
        except Exception as e:
            raise ValueError(f"Failed to load MLP projection head from {mlp_path}: {e}")
        
        # Get embedding dimension from MLP output
        self.embedding_dim = mlp_output_dim
    
    @staticmethod
    def _pooling_mean(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Mean pooling over all non-padding tokens.
        
        Args:
            hidden_state: [batch_size, seq_len, hidden_dim]
            attention_mask: [batch_size, seq_len]
            
        Returns:
            [batch_size, hidden_dim]
        """
        # Mask out padding tokens
        masked_hidden = hidden_state * attention_mask.unsqueeze(-1).float()
        # Sum over sequence length
        sum_hidden = masked_hidden.sum(dim=1)  # [batch_size, hidden_dim]
        # Divide by number of non-padding tokens
        sum_mask = attention_mask.sum(dim=1, keepdim=True).float()  # [batch_size, 1]
        # Avoid division by zero
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        return sum_hidden / sum_mask
    
    def encode_text(self, texts: List[str], images: Optional[List[Optional[str]]] = None) -> torch.Tensor:
        """
        Encode texts (and optionally images) using Qwen3VL-Embedding-2B + MLP.
        
        Args:
            texts: List of text strings
            images: Optional list of image paths (or None for each item)
            
        Returns:
            Embeddings tensor [batch_size, mlp_output_dim] (after MLP projection)
        """
        if not texts or len(texts) == 0:
            raise ValueError("encode_text received empty texts list")
        
        batch_inputs = []
        for i, text in enumerate(texts):
            if text and text.strip():
                text_value = text
            else:
                text_value = "NULL"
            image_path = images[i] if images is not None else None
            if self.use_image and image_path and os.path.exists(image_path):
                batch_inputs.append({
                    'text': text_value,
                    'image': image_path
                })
            else:
                batch_inputs.append({
                    'text': text_value,
                    'image': None
                })
        
        self.embedder.model.eval()
        self.query_projection.eval()
        
        conversations = []
        for ele in batch_inputs:
            conv = self.embedder.format_model_input(
                text=ele.get('text'),
                image=ele.get('image'),
                video=ele.get('video'),
                instruction=ele.get('instruction'),
                fps=ele.get('fps'),
                max_frames=ele.get('max_frames')
            )
            if not conv or len(conv) == 0:
                raise ValueError(f"format_model_input returned empty conversation for input: {ele}")
            if not isinstance(conv, list) or len(conv) < 2:
                raise ValueError(f"format_model_input returned invalid conversation format: {conv}")
            conversations.append(conv)
        
        if not conversations or len(conversations) == 0:
            raise ValueError("format_model_input returned empty conversations list")
        
        try:
            processed_inputs = self.embedder._preprocess_inputs(conversations)
        except Exception as e:
            # If image processing fails, try without image
            import warnings
            warnings.warn(f"Image processing failed: {e}. Retrying without image.")
            # Create conversations without images
            conversations_no_image = []
            for conv in conversations:
                conv_no_img = []
                for msg in conv:
                    if isinstance(msg, dict) and 'content' in msg:
                        content_no_img = []
                        for item in msg['content']:
                            if isinstance(item, dict) and item.get('type') != 'image':
                                content_no_img.append(item)
                        if content_no_img:
                            msg_copy = msg.copy()
                            msg_copy['content'] = content_no_img
                            conv_no_img.append(msg_copy)
                    else:
                        conv_no_img.append(msg)
                if conv_no_img:
                    conversations_no_image.append(conv_no_img)
            
            if conversations_no_image:
                processed_inputs = self.embedder._preprocess_inputs(conversations_no_image)
            else:
                raise ValueError(f"Failed to process images and no fallback available: {e}")
        
        processed_inputs = {k: v.to(self.device) for k, v in processed_inputs.items()}
        
        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            # Use mean pooling (same as training)
            embeddings_raw = self._pooling_mean(outputs.last_hidden_state, processed_inputs.get('attention_mask'))
            
            # Apply MLP projection (same as training)
            embeddings = self.query_projection(embeddings_raw)
        
        return embeddings
    
    def build_predicate_index(self, predicates: List[str]) -> Tuple[torch.Tensor, List[str]]:
        """
        Build a fixed predicate embedding index.
        
        Args:
            predicates: List of unique predicate names
            
        Returns:
            Tuple of (predicate_embeddings, predicate_list)
            predicate_embeddings: Tensor of shape [num_predicates, embedding_dim]
            predicate_list: List of predicate names in the same order
        """
        print(f"Building predicate index for {len(predicates)} predicates...")
        prompt_template = "The subject is {} the object."
        
        embeddings = []
        for predicate in tqdm(predicates, desc="Encoding predicates"):
            prompt = prompt_template.format(predicate)
            # Encode text only (no image)
            embedding = self.encode_text([prompt], images=[None])
            embeddings.append(embedding.squeeze(0))
        
        predicate_embeddings = torch.stack(embeddings, dim=0)
        return predicate_embeddings, predicates
    
    def compute_similarity(self, query_embedding: torch.Tensor, 
                          predicate_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between query and predicate embeddings.
        
        Args:
            query_embedding: Query embedding [1, embedding_dim] or [embedding_dim]
            predicate_embeddings: Predicate embeddings [num_predicates, embedding_dim] or [1, embedding_dim]
            
        Returns:
            Similarity score(s) as scalar tensor or [num_predicates] tensor
        """
        # Handle different input shapes
        if query_embedding.dim() == 1:
            query_embedding = query_embedding.unsqueeze(0)
        if predicate_embeddings.dim() == 1:
            predicate_embeddings = predicate_embeddings.unsqueeze(0)
        
        # Move to device if needed
        if query_embedding.device != self.device:
            query_embedding = query_embedding.to(self.device)
        if predicate_embeddings.device != self.device:
            predicate_embeddings = predicate_embeddings.to(self.device)
        
        # Normalize embeddings for cosine similarity
        query_embedding = F.normalize(query_embedding, p=2, dim=-1)
        predicate_embeddings = F.normalize(predicate_embeddings, p=2, dim=-1)
        
        # Compute cosine similarity
        similarities = torch.matmul(query_embedding, predicate_embeddings.t())  # [1, num_predicates] or [1, 1]
        return similarities.squeeze(0) if similarities.shape[1] > 1 else similarities.squeeze()


def predict_relation_qwen3vl(retriever: Qwen3VLRetriever, image_path: str, 
                              subject_obj: Dict, object_obj: Dict,
                              original_width: int, original_height: int,
                              predicate_vectors: torch.Tensor, device: str = 'cuda') -> List[Dict]:
    """
    Predict relation using Qwen3VL-Embedding-2B + MLP retriever with bbox tokens.
    
    Args:
        retriever: Qwen3VLRetriever instance
        image_path: Path to image file
        subject_obj: Subject object dict with 'bbox' and 'class_name'
        object_obj: Object object dict with 'bbox' and 'class_name'
        original_width: Original image width
        original_height: Original image height
        predicate_vectors: Pre-computed predicate embeddings [num_predicates, embedding_dim]
        device: Device string
        
    Returns:
        List of dicts with 'predicate' and 'similarity' keys
    """
    # Verify image can be opened
    try:
        img = Image.open(image_path)
        img.verify()  # Verify it's a valid image
        img.close()
    except Exception as e:
        raise ValueError(f"Invalid image file {image_path}: {e}")
    
    # Build query text with bbox tokens and object ref tokens (similar to predict_scene_graph_recall.py)
    subj_bbox_token = format_bbox_as_special_token(
        subject_obj['bbox'], True, original_width, original_height
    )
    obj_bbox_token = format_bbox_as_special_token(
        object_obj['bbox'], True, original_width, original_height
    )
    subj_ref = format_object_with_ref(subject_obj['class_name'])
    obj_ref = format_object_with_ref(object_obj['class_name'])
    
    # Build query text (similar to predict_scene_graph_recall.py line 207)
    # Note: Qwen3VL may not have VLM_IMAGE_TOKENS, so we use a simpler format
    query_text = f"In the given image, the subject {subj_ref} is located at {subj_bbox_token}, the object {obj_ref} is located at {obj_bbox_token}. Please describe the predicate relationship between the subject and the object as the subject is *predicate* the object."
    
    # Encode query: use original image + text with bbox tokens (both go through Qwen3VL-Embedding-2B + MLP)
    query_embedding = retriever.encode_text([query_text], images=[image_path])
    query_embedding = query_embedding.squeeze(0)  # [embedding_dim]
    
    # Compute similarities with all predicates
    predicate_scores = []
    
    # Move predicate vectors to device if needed
    if predicate_vectors.device != device:
        predicate_vectors = predicate_vectors.to(device)
    
    # Compute all similarities at once
    with torch.no_grad():
        similarities = retriever.compute_similarity(query_embedding, predicate_vectors)
        # similarities shape: [num_predicates]
        
        for i, predicate in enumerate(PREDICATES):
            predicate_scores.append({
                'predicate': predicate,
                'similarity': similarities[i].item()
            })
    
    return predicate_scores


def calculate_recall_at_k_per_image(image_candidate_predictions, k=50):
    """
    计算单张图片的recall@k
    现在支持所有物体两两配对的预测结果
    
    修改：先过滤no relation，再取top-k（与evaluate_results.py对齐）
    """
    # 获取该图片中所有GT关系（只统计relation_idx >= 0的，排除-1）
    gt_relations = set()
    for pred in image_candidate_predictions:
        if pred['has_gt'] and pred['relation_idx'] >= 0:
            gt_relations.add(pred['relation_idx'])
    
    # 第一步：过滤掉no relation的预测（从所有候选中）
    non_bg_candidates = []
    for pred in image_candidate_predictions:
        if pred.get('predicted_predicate') != 'no relation':
            non_bg_candidates.append(pred)
    
    # 第二步：按相似度排序，取top-k
    predictions_sorted = sorted(non_bg_candidates, key=lambda x: x['similarity'], reverse=True)
    actual_k = min(k, len(predictions_sorted))  # 如果候选数不足k，取全部
    top_k_predictions = predictions_sorted[:actual_k]
    
    # 第三步：在top-k中，只对GT关系对进行评估，统计召回的关系（去重）
    recalled_relations = set()
    for pred in top_k_predictions:
        # 只统计GT关系对中预测正确的
        if pred['relation_idx'] in gt_relations and pred['is_correct']:
            recalled_relations.add(pred['relation_idx'])
    
    # 总GT关系数
    total_gt_relations = len(gt_relations)
    
    recall = len(recalled_relations) / total_gt_relations if total_gt_relations > 0 else 0.0
    
    # 统计总预测对数（包括无GT的配对）
    total_pairs = len(set((pred['subject'], pred['object']) for pred in image_candidate_predictions))
    gt_pairs = len(set((pred['subject'], pred['object']) for pred in image_candidate_predictions if pred['has_gt']))
    
    return {
        'recall@k': recall,
        'k': k,
        'actual_k': actual_k,  # 实际取的数量（过滤no relation后）
        'recalled_relations': len(recalled_relations),
        'total_gt_relations': total_gt_relations,
        'total_candidates': len(image_candidate_predictions),
        'top_k_candidates': len(top_k_predictions),
        'total_pairs': total_pairs,  # 总预测对数
        'gt_pairs': gt_pairs,  # 有GT的配对对数
        'non_gt_pairs': total_pairs - gt_pairs  # 无GT的配对对数
    }


def calculate_mean_recall_per_predicate(per_image_candidates, predicates, k=50):
    """
    计算每个谓词类别的mean recall@50
    
    Args:
        per_image_candidates: dict, key为image_id, value为该图片的所有候选预测列表
        predicates: 所有谓词类别列表
        k: top-k
    
    Returns:
        dict: 每个谓词的recall和整体mean recall
    
    修改：先过滤no relation，再取top-k（与evaluate_results.py对齐）
    """
    # 初始化每个谓词的统计
    predicate_stats = {pred: {'hit': 0, 'total': 0} for pred in predicates}
    
    for image_id, candidates in per_image_candidates.items():
        # 获取该图片中所有GT关系（只统计relation_idx >= 0的，排除-1）
        gt_relations = set()
        for cand in candidates:
            if cand['relation_idx'] >= 0:
                gt_relations.add(cand['relation_idx'])
        
        # 第一步：过滤掉no relation的预测（从所有候选中）
        non_bg_candidates = []
        for cand in candidates:
            if cand.get('predicted_predicate') != 'no relation':
                non_bg_candidates.append(cand)
        
        # 第二步：按相似度排序，取top-k
        predictions_sorted = sorted(non_bg_candidates, key=lambda x: x['similarity'], reverse=True)
        actual_k = min(k, len(predictions_sorted))
        top_k_predictions = predictions_sorted[:actual_k]
        
        # 统计该图片中每个谓词类别的GT
        gt_predicates_in_image = {}
        recalled_predicates_in_image = {}
        
        for cand in candidates:
            if not cand['has_gt'] or cand['relation_idx'] == -1:
                continue  # 跳过没有GT的配对
                
            gt_pred = cand['gt_predicate']
            relation_idx = cand['relation_idx']
            
            # 统计GT（每个关系只算一次）
            if relation_idx not in gt_predicates_in_image:
                gt_predicates_in_image[relation_idx] = gt_pred
                predicate_stats[gt_pred]['total'] += 1
        
        # 第三步：在top-k中，只对GT关系对进行评估，统计召回的谓词
        for cand in top_k_predictions:
            # 只统计GT关系对中预测正确的
            if cand['relation_idx'] in gt_relations and cand['is_correct']:
                relation_idx = cand['relation_idx']
                gt_pred = cand['gt_predicate']
                
                # 每个关系只算一次召回
                if relation_idx not in recalled_predicates_in_image:
                    recalled_predicates_in_image[relation_idx] = gt_pred
                    predicate_stats[gt_pred]['hit'] += 1
    
    # 计算每个谓词的recall
    per_predicate_recall = {}
    valid_predicates = []
    
    for pred in predicates:
        total = predicate_stats[pred]['total']
        hit = predicate_stats[pred]['hit']
        
        if total > 0:
            recall = hit / total
            per_predicate_recall[pred] = {
                'recall': recall,
                'hit': hit,
                'total': total
            }
            valid_predicates.append(recall)
        else:
            per_predicate_recall[pred] = {
                'recall': 0.0,
                'hit': 0,
                'total': 0
            }
    
    # 计算mean recall（只对有GT的类别计算）
    mean_recall = sum(valid_predicates) / len(valid_predicates) if valid_predicates else 0.0
    
    return {
        'mean_recall@k': mean_recall,
        'k': k,
        'per_predicate_recall': per_predicate_recall,
        'num_valid_predicates': len(valid_predicates),
        'total_predicates': len(predicates)
    }


def calculate_average_recall_at_k(per_image_candidates, k=50):
    """计算平均recall@k"""
    per_image_results = []
    total_recall = 0.0
    valid_images = 0
    
    for image_id, candidates in per_image_candidates.items():
        # 计算该图片的recall
        img_result = calculate_recall_at_k_per_image(candidates, k)
        img_result['image_id'] = image_id
        per_image_results.append(img_result)
        
        total_recall += img_result['recall@k']
        valid_images += 1
    
    # 计算平均recall
    avg_recall = total_recall / valid_images if valid_images > 0 else 0.0
    
    # 统计总体信息
    total_gt_relations = sum(r['total_gt_relations'] for r in per_image_results)
    total_recalled_relations = sum(r['recalled_relations'] for r in per_image_results)
    
    # 统计候选数不足k的图片数量
    images_with_insufficient_candidates = sum(1 for r in per_image_results if r['actual_k'] < k)
    
    return {
        'avg_recall@k': avg_recall,
        'k': k,
        'total_images': valid_images,
        'total_gt_relations': total_gt_relations,
        'total_recalled_relations': total_recalled_relations,
        'images_with_insufficient_candidates': images_with_insufficient_candidates,
        'per_image_results': per_image_results
    }


def precompute_predicate_vectors(retriever: Qwen3VLRetriever, predicates: List[str], 
                                 device: str = 'cuda', progress_queue=None, gpu_id=None):
    """
    预计算所有谓词的向量表示（只需要计算一次）
    
    Args:
        retriever: Qwen3VLRetriever instance
        predicates: 谓词列表
        device: 设备名称，如 'cuda:0'
        progress_queue: 进度队列（可选，用于多进程环境）
        gpu_id: GPU ID（可选，用于多进程环境）
    
    Returns:
        predicate_vectors: [num_predicates, embedding_dim] 的tensor
    """
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始预计算谓词向量..."))
    
    predicate_embeddings, _ = retriever.build_predicate_index(predicates)
    
    # Move to device
    predicate_embeddings = predicate_embeddings.to(device)
    
    if progress_queue is not None and gpu_id is not None:
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 谓词向量预计算完成，shape: {predicate_embeddings.shape}"))
    
    return predicate_embeddings


def process_data_shard(gpu_id, data_shard, model_path, checkpoint, predicate_vectors_dict, 
                       result_queue, progress_queue):
    """处理单个GPU的数据分片"""
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    try:
        # Initialize Qwen3VL retriever
        retriever = Qwen3VLRetriever(
            model_path=model_path,
            checkpoint=checkpoint,
            device=device,
            use_image=True,
            gpu_id=gpu_id
        )
        progress_queue.put((gpu_id, f"GPU{gpu_id}: Qwen3VL模型加载成功"))
        
        # 获取或预计算谓词向量
        if gpu_id not in predicate_vectors_dict:
            # 如果该GPU还没有谓词向量，则预计算
            predicate_vectors = precompute_predicate_vectors(
                retriever, PREDICATES, device=device,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[gpu_id] = predicate_vectors.cpu()  # 保存到CPU以便共享
        else:
            # 使用共享的谓词向量（需要移回GPU）
            predicate_vectors = predicate_vectors_dict[gpu_id].to(device)
            progress_queue.put((gpu_id, f"GPU{gpu_id}: 使用共享谓词向量，开始处理图片..."))
        
        # 处理该GPU的数据分片
        per_image_candidates = {}
        all_relations_info = []
        processed_images = 0
        total_images = len(data_shard)
        
        # 发送开始处理的消息
        progress_queue.put((gpu_id, f"GPU{gpu_id}: 开始处理 {total_images} 张图片"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            # 检查图像是否存在
            if not os.path.exists(image_path):
                progress_queue.put((gpu_id, f"⚠️  GPU{gpu_id}: 图像不存在 {image_path}"))
                continue
            
            # 获取图像尺寸
            with Image.open(image_path) as img:
                original_width, original_height = img.size
            
            # 创建物体ID到物体信息的映射
            obj_dict = {obj['id']: obj for obj in objects}
            
            # 初始化该图片的候选列表
            image_candidates = []
            image_relation_idx = 0
            
            # 创建GT关系映射
            gt_relations_map = {}
            for relation in relations:
                subject_id = relation['subject_id']
                object_id = relation['object_id']
                gt_predicate = relation['predicate']
                if (subject_id, object_id) not in gt_relations_map:
                    gt_relations_map[(subject_id, object_id)] = []
                gt_relations_map[(subject_id, object_id)].append(gt_predicate)
            
            # 对所有物体进行两两配对预测
            object_ids = list(obj_dict.keys())
            for i, subject_id in enumerate(object_ids):
                for j, object_id in enumerate(object_ids):
                    if i == j:
                        continue
                    
                    subject_obj = obj_dict[subject_id]
                    object_obj = obj_dict[object_id]
                    
                    # 预测关系（添加异常处理）
                    try:
                        predicate_scores = predict_relation_qwen3vl(
                            retriever, image_path,
                            subject_obj, object_obj,
                            original_width, original_height,
                            predicate_vectors=predicate_vectors,
                            device=device
                        )
                    except Exception as e:
                        # 如果图像处理失败，跳过这个配对
                        import traceback
                        error_msg = f"GPU{gpu_id}: 处理图像失败 {image_path}, subject={subject_obj['class_name']}, object={object_obj['class_name']}: {str(e)}"
                        progress_queue.put((gpu_id, f"⚠️  {error_msg}"))
                        # 跳过这个配对，继续处理下一个
                        continue
                    
                    # 判断该配对是否有GT关系
                    has_gt = (subject_id, object_id) in gt_relations_map
                    gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                    
                    # 记录关系信息
                    if has_gt:
                        for gt_predicate in gt_predicates:
                            all_relations_info.append({
                                'relation_idx': -1,
                                'image_id': image_id,
                                'image_relation_idx': image_relation_idx,
                                'subject_id': subject_id,
                                'object_id': object_id,
                                'subject': subject_obj['class_name'],
                                'object': object_obj['class_name'],
                                'gt_predicate': gt_predicate
                            })
                            image_relation_idx += 1
                    
                    # 将该配对的50个谓词候选加入候选池
                    relation_idx_start = image_relation_idx - len(gt_predicates) if has_gt else -1
                    
                    for pred_score in predicate_scores:
                        is_correct = False
                        if has_gt and pred_score['predicate'] in gt_predicates:
                            is_correct = True
                        
                        # 如果预测正确，找到对应的关系索引
                        relation_idx = -1
                        if is_correct and has_gt:
                            # 找到该谓词在gt_predicates中的位置
                            for idx, gt_pred in enumerate(gt_predicates):
                                if gt_pred == pred_score['predicate']:
                                    relation_idx = relation_idx_start + idx
                                    break
                        
                        image_candidates.append({
                            'relation_idx': relation_idx,
                            'global_relation_idx': -1,
                            'image_id': image_id,
                            'subject_id': subject_id,
                            'object_id': object_id,
                            'subject': subject_obj['class_name'],
                            'object': object_obj['class_name'],
                            'gt_predicate': gt_predicates[0] if gt_predicates else None,
                            'gt_predicates': gt_predicates,
                            'predicted_predicate': pred_score['predicate'],
                            'similarity': pred_score['similarity'],
                            'is_correct': is_correct,
                            'has_gt': has_gt
                        })
            
            per_image_candidates[image_id] = image_candidates
            processed_images += 1
            
            # 更新进度
            if processed_images % 5 == 0 or processed_images == total_images:
                progress_queue.put((gpu_id, f"GPU{gpu_id}: 已处理 {processed_images}/{total_images} 张图片 ({processed_images*100//total_images}%)"))
        
        # 将结果放入队列
        result_queue.put({
            'gpu_id': gpu_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info
        })
        
        progress_queue.put((gpu_id, f"✅ GPU{gpu_id}: 完成处理 {processed_images} 张图片"))
        
    except Exception as e:
        import traceback
        error_msg = f"GPU{gpu_id}处理失败: {str(e)}\n{traceback.format_exc()}"
        result_queue.put({
            'gpu_id': gpu_id,
            'error': error_msg
        })
        progress_queue.put((gpu_id, f"❌ {error_msg}"))


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Qwen3VL-Embedding-2B + MLP场景图关系预测与Per-Image Recall@50计算（使用bbox token）')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量（默认：使用所有GPU，或从NUM_GPUS环境变量/配置变量读取）')
    parser.add_argument('--input_file', type=str, default=None,
                        help='输入文件路径（默认：使用配置文件中的INPUT_FILE）')
    parser.add_argument('--output_file', type=str, default=None,
                        help='输出文件路径（默认：使用配置文件中的OUTPUT_FILE）')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Qwen3VL-Embedding-2B模型路径（默认：使用配置文件中的MODEL_PATH）')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint路径（包含LoRA adapter和MLP，默认：使用配置文件中的CHECKPOINT）')
    args = parser.parse_args()
    
    # 确定使用的GPU数量（优先级：命令行参数 > 环境变量 > 配置变量 > 所有GPU）
    num_gpus_to_use = args.num_gpus
    if num_gpus_to_use is None:
        num_gpus_to_use = os.environ.get('NUM_GPUS')
        if num_gpus_to_use is not None:
            num_gpus_to_use = int(num_gpus_to_use)
        else:
            num_gpus_to_use = NUM_GPUS
    
    # 确定输入输出文件和模型路径
    input_file = args.input_file if args.input_file else INPUT_FILE
    output_file = args.output_file if args.output_file else OUTPUT_FILE
    model_path = args.model_path if args.model_path else MODEL_PATH
    checkpoint = args.checkpoint if args.checkpoint else CHECKPOINT
    
    if checkpoint is None:
        raise ValueError("--checkpoint参数是必需的，请指定包含LoRA adapter和MLP的checkpoint路径，或在配置文件中设置CHECKPOINT默认值")
    
    print("="*80)
    print("Qwen3VL-Embedding-2B + MLP场景图关系预测与Per-Image Recall@50计算（使用bbox token）")
    print("="*80)
    
    # 检测可用GPU数量
    if not torch.cuda.is_available():
        print("❌ 错误: 未检测到CUDA设备")
        return
    
    total_gpus = torch.cuda.device_count()
    print(f"\n🔍 检测到 {total_gpus} 个GPU设备")
    for i in range(total_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        print(f"   GPU {i}: {gpu_name}")
    
    # 确定实际使用的GPU数量
    if num_gpus_to_use is None:
        num_gpus = total_gpus
        print(f"\n✅ 使用所有 {num_gpus} 个GPU")
    else:
        num_gpus = min(num_gpus_to_use, total_gpus)
        if num_gpus_to_use > total_gpus:
            print(f"\n⚠️  警告: 请求使用 {num_gpus_to_use} 个GPU，但只有 {total_gpus} 个可用，将使用 {num_gpus} 个GPU")
        else:
            print(f"\n✅ 使用指定的 {num_gpus} 个GPU (GPU 0-{num_gpus-1})")
    
    # 加载数据
    print(f"\n📖 正在加载数据: {input_file}")
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    total_images = len(data)
    total_relations = sum(len(img['relations']) for img in data)
    print(f"   加载了 {total_images} 张图片，共 {total_relations} 个关系")
    
    # 数据分片：将数据均匀分配到各个GPU
    print(f"\n📊 数据分片: 将 {total_images} 张图片分配到 {num_gpus} 个GPU")
    data_shards = []
    images_per_gpu = math.ceil(total_images / num_gpus)
    for i in range(num_gpus):
        start_idx = i * images_per_gpu
        end_idx = min((i + 1) * images_per_gpu, total_images)
        shard = data[start_idx:end_idx]
        data_shards.append(shard)
        print(f"   GPU {i}: {len(shard)} 张图片 (索引 {start_idx}-{end_idx-1})")
    
    # 使用多进程进行多GPU并行推理
    print(f"\n🚀 开始多GPU并行推理（Qwen3VL-Embedding-2B + MLP模型，使用bbox token）...\n")
    
    # 创建共享字典和队列
    manager = Manager()
    predicate_vectors_dict = manager.dict()  # 共享的谓词向量字典
    result_queue = Queue()  # 结果队列
    progress_queue = Queue()  # 进度队列
    
    # 启动多个进程
    processes = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) > 0:  # 只启动有数据的GPU进程
            p = Process(
                target=process_data_shard,
                args=(gpu_id, data_shards[gpu_id], model_path, checkpoint, 
                      predicate_vectors_dict, result_queue, progress_queue)
            )
            p.start()
            processes.append(p)
            print(f"   ✅ 启动GPU {gpu_id}进程")
    
    # 监控进度
    completed_gpus = set()
    progress_messages = {}
    
    def print_progress():
        """打印进度信息"""
        updated = False
        while not progress_queue.empty():
            try:
                gpu_id, message = progress_queue.get_nowait()
                progress_messages[gpu_id] = message
                updated = True
            except:
                break
        
        # 如果有更新，打印所有GPU的最新进度
        if updated:
            # 清屏并打印所有GPU的进度（使用\r实现覆盖）
            for gpu_id in range(num_gpus):
                if gpu_id in progress_messages:
                    print(f"   {progress_messages[gpu_id]}", flush=True)
    
    # 等待所有进程完成并收集结果
    print("\n📈 推理进度:")
    all_results = {}
    import time
    last_print_time = time.time()
    print_interval = 0.5  # 每0.5秒打印一次进度
    
    while len(completed_gpus) < len(processes):
        current_time = time.time()
        
        # 定期打印进度（每0.5秒或队列不为空时）
        if current_time - last_print_time >= print_interval or not progress_queue.empty():
            print_progress()
            last_print_time = current_time
        
        # 检查是否有新结果
        try:
            result = result_queue.get(timeout=0.1)  # 减少超时时间，更频繁检查进度
            if 'error' in result:
                print(f"\n❌ {result['error']}", flush=True)
                completed_gpus.add(result['gpu_id'])
            else:
                all_results[result['gpu_id']] = result
                completed_gpus.add(result['gpu_id'])
                print(f"\n   ✅ GPU {result['gpu_id']} 完成", flush=True)
        except:
            # 超时是正常的，继续循环检查进度
            pass
    
    # 最后打印一次所有GPU的最终进度
    print_progress()
    
    # 等待所有进程结束
    for p in processes:
        p.join()
        p.terminate()
    
    print("\n✅ 所有GPU处理完成，正在合并结果...")
    
    # 合并所有GPU的结果
    per_image_candidates = {}
    all_relations_info = []
    
    # 按GPU ID顺序合并结果
    for gpu_id in sorted(all_results.keys()):
        result = all_results[gpu_id]
        if 'error' in result:
            continue
        
        # 合并每张图片的候选
        for image_id, candidates in result['per_image_candidates'].items():
            per_image_candidates[image_id] = candidates
    
    # 重新分配关系索引（基于合并后的数据）
    print("   重新分配关系索引...")
    global_relation_idx = 0
    
    # 按图片ID排序处理，确保一致性
    for image_id in sorted(per_image_candidates.keys()):
        candidates = per_image_candidates[image_id]
        image_relation_idx = 0
        
        # 收集该图片的所有GT关系（去重，使用物体ID区分同名物体）
        gt_relations_set = set()
        gt_relations_list = []
        for cand in candidates:
            if cand['has_gt'] and cand['gt_predicate']:
                # 使用(subject_id, object_id, predicate)作为唯一标识，以区分同名物体
                subject_id = cand.get('subject_id', None)
                object_id = cand.get('object_id', None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand['gt_predicate'])
                else:
                    # 向后兼容：如果没有物体ID，则使用类别名
                    key = (cand['subject'], cand['object'], cand['gt_predicate'])
                if key not in gt_relations_set:
                    gt_relations_set.add(key)
                    gt_relations_list.append({
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'subject': cand['subject'],
                        'object': cand['object'],
                        'gt_predicate': cand['gt_predicate']
                    })
        
        # 为每个GT关系分配全局索引
        image_relation_idx_map = {}  # (subject_id, object_id, gt_predicate) 或 (subject, object, gt_predicate) -> relation_idx
        for rel_info in gt_relations_list:
            if rel_info['subject_id'] is not None and rel_info['object_id'] is not None:
                key = (rel_info['subject_id'], rel_info['object_id'], rel_info['gt_predicate'])
            else:
                key = (rel_info['subject'], rel_info['object'], rel_info['gt_predicate'])
            image_relation_idx_map[key] = global_relation_idx
            
            all_relations_info.append({
                'relation_idx': global_relation_idx,
                'image_id': image_id,
                'image_relation_idx': image_relation_idx,
                'subject_id': rel_info['subject_id'],
                'object_id': rel_info['object_id'],
                'subject': rel_info['subject'],
                'object': rel_info['object'],
                'gt_predicate': rel_info['gt_predicate']
            })
            global_relation_idx += 1
            image_relation_idx += 1
        
        # 更新候选中的关系索引
        for cand in candidates:
            if cand['has_gt'] and cand['gt_predicate']:
                # 使用物体ID进行匹配
                subject_id = cand.get('subject_id', None)
                object_id = cand.get('object_id', None)
                if subject_id is not None and object_id is not None:
                    key = (subject_id, object_id, cand['gt_predicate'])
                else:
                    # 向后兼容
                    key = (cand['subject'], cand['object'], cand['gt_predicate'])
                if key in image_relation_idx_map:
                    rel_idx = image_relation_idx_map[key]
                    cand['relation_idx'] = rel_idx
                    cand['global_relation_idx'] = rel_idx
                else:
                    cand['relation_idx'] = -1
                    cand['global_relation_idx'] = -1
            else:
                cand['relation_idx'] = -1
                cand['global_relation_idx'] = -1
    
    print(f"\n✅ 预测完成！")
    print(f"   总图片数: {len(per_image_candidates)}")
    print(f"   总GT关系数: {len(all_relations_info)}")
    total_candidates = sum(len(candidates) for candidates in per_image_candidates.values())
    print(f"   总候选预测数: {total_candidates}")
    
    # 统计配对信息
    total_pairs = 0
    total_gt_pairs = 0
    for candidates in per_image_candidates.values():
        pairs_in_image = set((cand['subject'], cand['object']) for cand in candidates)
        gt_pairs_in_image = set((cand['subject'], cand['object']) for cand in candidates if cand['has_gt'])
        total_pairs += len(pairs_in_image)
        total_gt_pairs += len(gt_pairs_in_image)
    
    print(f"   总预测配对对数: {total_pairs}")
    print(f"   有GT的配对对数: {total_gt_pairs}")
    print(f"   无GT的配对对数: {total_pairs - total_gt_pairs}")
    
    # 计算Per-Image Recall@50并取平均
    print("\n📊 计算Per-Image Recall@50（每张图片独立计算再平均）...")
    recall_results = calculate_average_recall_at_k(per_image_candidates, k=50)
    
    # 计算Mean Recall@50（针对每个谓词类别）
    print("\n📊 计算Mean Recall@50（针对所有谓词类别）...")
    mean_recall_results = calculate_mean_recall_per_predicate(per_image_candidates, PREDICATES, k=50)
    
    print("\n" + "="*80)
    print("评估结果 (Per-Image Recall@50)")
    print("="*80)
    print(f"平均 Recall@{recall_results['k']}: {recall_results['avg_recall@k']:.4f} ({recall_results['avg_recall@k']*100:.2f}%)")
    print(f"总图片数: {recall_results['total_images']}")
    print(f"总召回关系数: {recall_results['total_recalled_relations']}/{recall_results['total_gt_relations']}")
    
    # 计算平均配对统计
    avg_total_pairs = sum(r.get('total_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
    avg_gt_pairs = sum(r.get('gt_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
    avg_non_gt_pairs = sum(r.get('non_gt_pairs', 0) for r in recall_results['per_image_results']) / len(recall_results['per_image_results'])
    
    print(f"平均每张图片预测配对对数: {avg_total_pairs:.1f}")
    print(f"平均每张图片有GT的配对对数: {avg_gt_pairs:.1f}")
    print(f"平均每张图片无GT的配对对数: {avg_non_gt_pairs:.1f}")
    
    if recall_results['images_with_insufficient_candidates'] > 0:
        print(f"候选数不足{recall_results['k']}的图片: {recall_results['images_with_insufficient_candidates']}/{recall_results['total_images']}")
    print("="*80)
    
    print("\n" + "="*80)
    print("评估结果 (Mean Recall@50 - 所有谓词类别)")
    print("="*80)
    print(f"Mean Recall@{mean_recall_results['k']}: {mean_recall_results['mean_recall@k']:.4f} ({mean_recall_results['mean_recall@k']*100:.2f}%)")
    print(f"有效谓词类别数: {mean_recall_results['num_valid_predicates']}/{mean_recall_results['total_predicates']}")
    print("="*80)
    
    # 显示每个谓词的recall（前10个和后10个）
    print("\n谓词类别Recall详情（按recall排序）:")
    sorted_predicates = sorted(
        mean_recall_results['per_predicate_recall'].items(),
        key=lambda x: x[1]['recall'],
        reverse=True
    )
    
    # 只显示有GT的谓词
    predicates_with_gt = [(pred, stats) for pred, stats in sorted_predicates if stats['total'] > 0]
    
    if len(predicates_with_gt) > 0:
        print("\n  Top-10 表现最好的谓词:")
        for i, (pred, stats) in enumerate(predicates_with_gt[:10], 1):
            print(f"    {i:2d}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']:3d}/{stats['total']:3d})")
        
        if len(predicates_with_gt) > 10:
            print("\n  Bottom-10 表现最差的谓词:")
            for i, (pred, stats) in enumerate(predicates_with_gt[-10:], 1):
                print(f"    {i:2d}. {pred:20s}: R={stats['recall']:.4f} ({stats['hit']:3d}/{stats['total']:3d})")
    
    # 显示每张图片的recall分布
    per_image_recalls = [r['recall@k'] for r in recall_results['per_image_results']]
    if per_image_recalls:
        print(f"\nRecall分布统计:")
        print(f"  最大值: {max(per_image_recalls):.4f}")
        print(f"  最小值: {min(per_image_recalls):.4f}")
        print(f"  中位数: {sorted(per_image_recalls)[len(per_image_recalls)//2]:.4f}")
    
    # 为每张图片收集Top-100候选结果（用于快速评估）
    print("\n📦 正在整理每张图片的Top-100候选结果...")
    per_image_top100_candidates = {}
    total_top100_candidates = 0
    
    for image_id, candidates in per_image_candidates.items():
        # 按相似度排序
        sorted_candidates = sorted(candidates, key=lambda x: x['similarity'], reverse=True)
        # 取Top-100
        top100 = sorted_candidates[:min(100, len(sorted_candidates))]
        per_image_top100_candidates[image_id] = top100
        total_top100_candidates += len(top100)
    
    print(f"   收集了 {len(per_image_top100_candidates)} 张图片的Top-100候选")
    print(f"   总候选数: {total_top100_candidates}")
    
    # 收集所有候选用于展示（可选）
    all_candidate_predictions = []
    for candidates in per_image_candidates.values():
        all_candidate_predictions.extend(candidates)
    
    candidates_sorted = sorted(all_candidate_predictions, key=lambda x: x['similarity'], reverse=True)
    top50_global_candidates = candidates_sorted[:100]
    
    # 保存结果
    print(f"\n💾 正在保存结果到: {output_file}")
    output_data = {
        'summary': {
            'evaluation_method': 'per-image-all-pairs',
            'model': 'Qwen3VL-Embedding-2B + MLP',
            'query_format': 'bbox_tokens',
            'total_images': len(per_image_candidates),
            'total_gt_relations': len(all_relations_info),
            'total_candidates': total_candidates,
            'total_top100_candidates': total_top100_candidates,
            'avg_recall@50': recall_results['avg_recall@k'],
            'mean_recall@50': mean_recall_results['mean_recall@k'],
            'total_recalled_relations': recall_results['total_recalled_relations'],
            'total_gt_relations': recall_results['total_gt_relations'],
            'num_valid_predicates': mean_recall_results['num_valid_predicates'],
            'images_with_insufficient_candidates': recall_results['images_with_insufficient_candidates'],
            'total_pairs': total_pairs,
            'total_gt_pairs': total_gt_pairs,
            'total_non_gt_pairs': total_pairs - total_gt_pairs,
            'avg_pairs_per_image': total_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
            'avg_gt_pairs_per_image': total_gt_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0
        },
        'per_image_results': recall_results['per_image_results'],
        'mean_recall_per_predicate': mean_recall_results['per_predicate_recall'],
        'all_relations': all_relations_info,
        'per_image_top100_candidates': per_image_top100_candidates,
        'top50_global_candidates': top50_global_candidates,
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("✅ 结果已保存！")
    
    # 显示一些样例
    print("\n" + "="*80)
    print("Per-Image Recall样例（前5张图片）")
    print("="*80)
    for i, img_result in enumerate(recall_results['per_image_results'][:5], 1):
        print(f"\n{i}. 图片#{img_result['image_id']}")
        print(f"   Recall@50: {img_result['recall@k']:.4f} ({img_result['recall@k']*100:.2f}%)")
        print(f"   召回: {img_result['recalled_relations']}/{img_result['total_gt_relations']} 关系")
        actual_k_info = f" (实际取{img_result['actual_k']}个)" if img_result['actual_k'] < img_result['k'] else ""
        print(f"   候选数: {img_result['total_candidates']} (Top-{img_result['k']}中取{img_result['top_k_candidates']}个{actual_k_info})")
        print(f"   配对统计: 总配对{img_result.get('total_pairs', 0)}对, 有GT配对{img_result.get('gt_pairs', 0)}对, 无GT配对{img_result.get('non_gt_pairs', 0)}对")
    
    print("\n" + "="*80)
    print("全局Top-50候选预测样例（前10个，仅供参考）")
    print("="*80)
    for i, pred in enumerate(top50_global_candidates[:10], 1):
        status = "✅" if pred['is_correct'] else "❌"
        print(f"\n{i}. {status} 排名#{i} (相似度: {pred['similarity']:.4f})")
        print(f"   图片#{pred['image_id']}, 关系#{pred['relation_idx']}: {pred['subject']} --[{pred['predicted_predicate']}]--> {pred['object']}")
        print(f"   GT谓词: {pred['gt_predicate']}")


if __name__ == "__main__":
    # 设置multiprocessing启动方法为'spawn'，以支持CUDA多进程
    try:
        import multiprocessing
        if multiprocessing.get_start_method(allow_none=True) != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        # 如果已经设置过启动方法，忽略错误
        pass
    
    main()
