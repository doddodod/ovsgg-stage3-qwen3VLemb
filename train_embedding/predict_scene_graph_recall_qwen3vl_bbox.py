"""
Qwen3VL-Embedding-2B based Scene Graph Prediction with Per-Image Recall@50 Evaluation
Using bbox tokens and object ref tokens in query (similar to predict_scene_graph_recall.py)

This script combines:
1. Qwen3VL-Embedding-2B prediction with bbox tokens (using last token hidden state, without MLP)
2. Evaluation logic from predict_scene_graph_recall.py

    python train_embedding/predict_scene_graph_recall_qwen3vl_bbox.py \
        --input_file /public/home/wangby2025/plusLab/data/vg/stage3/test_2000_images.json \
        --output_file /path/to/output_with_lora.json \
        --model_path /public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B \
        --lora_checkpoint /public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/train_embedding/outputs/contrastive_lora/... \
        --pooling mean
"""

import json
import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Dict, Tuple, Optional, Union
from tqdm import tqdm
import os
import sys
import argparse
from multiprocessing import Process, Queue, Manager
import math
import numpy as np

# Add the Qwen3-VL-Embedding-2B scripts to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Qwen3-VL-Embedding-2B', 'scripts'))

# Monkey-patch process_vision_info to handle unsupported parameters and errors
_patched_func = None
try:
    from qwen_vl_utils.vision_process import process_vision_info as _original_process_vision_info
    import qwen_vl_utils.vision_process
    
    def _patched_process_vision_info(*args, **kwargs):
        # Remove unsupported parameters
        kwargs.pop('image_patch_size', None)
        kwargs.pop('return_video_metadata', None)
        kwargs.pop('return_video_kwargs', None)
        
        # Call the original function (same as eval_stage3_qwen3vl_emb_lora.py)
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
from peft import PeftModel
import torch.nn as nn

# 导入物体对过滤模块
try:
    from pair_filter_iou_distance import filter_object_pairs, calculate_gt_pair_recall
    PAIR_FILTER_AVAILABLE = True
except ImportError:
    PAIR_FILTER_AVAILABLE = False
    print("⚠️  警告: 无法导入pair_filter_iou_distance模块，运行时过滤功能将不可用")


# 50个谓词列表（与predict_scene_graph_recall.py保持一致）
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

# 默认配置
INPUT_FILE = "/public/home/wangby2025/plusLab/GroundingDINO/data_for_ovsgg/stage0_data/test_2000_images_dino_swinb_replaced.json"
OUTPUT_FILE = "/public/home/wangby2025/plusLab/GroundingDINO/data_for_ovsgg/stage1_wholepic_recall/qwen3vlemb_only_emb_lora_test2k_dino_swinb_replaced_ioufiltered_lasttoken.json"
NUM_GPUS = None  # None表示使用所有GPU
MODEL_PATH = "/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B"
LORA_CHECKPOINT = None # None表示不使用LoRA，使用原始模型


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
    """Qwen3VL-Embedding-2B based predicate retriever (supporting last/mean pooling, without MLP)."""
    
    def __init__(self, model_path: str, lora_checkpoint: Optional[str] = None, 
                 device: str = None, use_image: bool = True, gpu_id: Optional[int] = None,
                 pooling_type: str = 'last'):
        """
        Initialize Qwen3VL-Embedding-2B model (optionally with LoRA).
        
        Args:
            model_path: Path to Qwen3VL-Embedding-2B base model
            lora_checkpoint: Path to LoRA checkpoint directory (optional, None means no LoRA)
            device: Device to run on (default: auto-detect)
            use_image: Whether to use images in encoding
            gpu_id: GPU ID for multi-GPU environments
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_image = use_image
        self.pooling_type = pooling_type.lower()
        if self.pooling_type not in ('last', 'mean'):
            raise ValueError(f"pooling_type must be 'last' or 'mean', got: {pooling_type}")
        
        # Statistics for image processing failures
        self.image_processing_failures = 0
        self.total_image_attempts = 0
        self.image_path_not_found = 0  # Count images where path doesn't exist
        self.image_path_exists = 0  # Count images where path exists
        
        # GPU identifier for multi-GPU environments
        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""
        
        print(f"{gpu_prefix}Loading Qwen3VL-Embedding-2B model from: {model_path}")
        print(f"{gpu_prefix}Pooling type: {self.pooling_type}")
        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
            **{}
        )
        
        # Load LoRA checkpoint if provided
        if lora_checkpoint is not None:
            print(f"{gpu_prefix}📂 Loading LoRA checkpoint from: {lora_checkpoint}")
            if not os.path.exists(lora_checkpoint):
                raise ValueError(f"LoRA checkpoint not found: {lora_checkpoint}")
            
            # Check if adapter_config.json exists
            adapter_config_path = os.path.join(lora_checkpoint, "adapter_config.json")
            if not os.path.exists(adapter_config_path):
                raise ValueError(f"adapter_config.json not found in checkpoint: {lora_checkpoint}")
            
            # Load LoRA adapter using PeftModel
            self.embedder.model = PeftModel.from_pretrained(
                self.embedder.model,
                lora_checkpoint,
                is_trainable=False
            )
            
            print(f"{gpu_prefix}✅ LoRA checkpoint loaded successfully")
        else:
            print(f"{gpu_prefix}✅ Using base model without LoRA")
        
        # Set model to eval mode
        self.embedder.model.eval()
        
        # Freeze all parameters
        for param in self.embedder.model.parameters():
            param.requires_grad = False
        
        # Get embedding dimension from model config
        try:
            self.embedding_dim = self.embedder.model.config.hidden_size
        except:
            # Fallback: try to get from model
            try:
                self.embedding_dim = self.embedder.model.config.d_model
            except:
                # Default fallback
                self.embedding_dim = 2048
                print(f"{gpu_prefix}⚠️  Warning: Could not determine embedding dimension, using default: {self.embedding_dim}")
        
        print(f"{gpu_prefix}📊 Embedding dimension: {self.embedding_dim}")
    
    @staticmethod
    def _get_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Extract the last non-padding token's hidden state.
        
        Args:
            hidden_state: [batch_size, seq_len, hidden_dim]
            attention_mask: [batch_size, seq_len]
            
        Returns:
            [batch_size, hidden_dim]
        """
        # Find the last non-padding token position for each sequence
        # attention_mask: 1 for valid tokens, 0 for padding
        # Get the last position where attention_mask is 1
        seq_lengths = attention_mask.sum(dim=1).long() - 1  # [batch_size], indices of last token
        seq_lengths = torch.clamp(seq_lengths, min=0)  # Ensure non-negative
        
        # Extract last token hidden states
        batch_size = hidden_state.size(0)
        last_token_hidden = hidden_state[torch.arange(batch_size), seq_lengths]  # [batch_size, hidden_dim]
        
        return last_token_hidden
    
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
        Encode texts (and optionally images) using Qwen3VL-Embedding-2B (using last token hidden state).
        
        Args:
            texts: List of text strings
            images: Optional list of image paths (or None for each item)
            
        Returns:
            Embeddings tensor [batch_size, embedding_dim] (last token hidden state, no MLP projection)
        """
        if not texts or len(texts) == 0:
            raise ValueError("encode_text received empty texts list")
        
        batch_inputs = []
        has_images_in_batch = False  # Track if any input has images
        for i, text in enumerate(texts):
            if text and text.strip():
                text_value = text
            else:
                text_value = "NULL"
            image_path = images[i] if images is not None else None
            if self.use_image and image_path:
                if os.path.exists(image_path):
                    batch_inputs.append({
                        'text': text_value,
                        'image': image_path
                    })
                    has_images_in_batch = True
                    self.image_path_exists += 1
                else:
                    # Image path doesn't exist
                    batch_inputs.append({
                        'text': text_value,
                        'image': None
                    })
                    self.image_path_not_found += 1
            else:
                batch_inputs.append({
                    'text': text_value,
                    'image': None
                })
        
        # Track image attempts before processing (only count existing images)
        actual_image_count = 0
        if has_images_in_batch:
            actual_image_count = len([b for b in batch_inputs if b.get('image') is not None])
            self.total_image_attempts += actual_image_count
        
        self.embedder.model.eval()
        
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
        
        # Try to preprocess inputs with images
        # Note: _preprocess_inputs internally catches process_vision_info errors,
        # but errors in processor() call (image_processor) may still propagate
        # This is a known issue with certain image formats/sizes when do_resize=False
        try:
            processed_inputs = self.embedder._preprocess_inputs(conversations)
        except Exception as e:
            # Log the original batch error for debugging
            error_type = type(e).__name__
            error_msg = str(e)
            import warnings
            import traceback
            tb_str = ''.join(traceback.format_exception(type(e), e, e.__traceback__, limit=3))
            
            # Only log first batch error to avoid spam
            if not hasattr(self, '_batch_error_logged'):
                self._batch_error_logged = True
                image_paths_in_batch = [b.get('image') for b in batch_inputs if b.get('image') is not None]
                sample_path = image_paths_in_batch[0] if image_paths_in_batch else "N/A"
                warnings.warn(
                    f"Batch image processing failed ({error_type}): {error_msg[:300]}\n"
                    f"  Sample image path: {sample_path}\n"
                    f"  Batch size: {len(batch_inputs)}, Images in batch: {actual_image_count}\n"
                    f"  Traceback: {tb_str}\n"
                    f"  Will try processing individually..."
                )
            
            # Catch all exceptions (RuntimeError, ValueError, TypeError, etc.)
            # If batch processing fails, try processing individually to isolate problematic images
            # This works for both single and batch inputs
            if has_images_in_batch and actual_image_count > 0:
                # Try processing each conversation individually
                individual_embeddings = []
                individual_failures = 0
                successful_with_image = 0
                successful_without_image = 0
                
                for idx, conv in enumerate(conversations):
                    image_path = batch_inputs[idx].get('image')
                    has_image = image_path is not None
                    
                    try:
                        # Process single conversation with image
                        single_processed = self.embedder._preprocess_inputs([conv])
                        single_processed = {k: v.to(self.device) for k, v in single_processed.items()}
                        
                        with torch.no_grad():
                                single_outputs = self.embedder.model(**single_processed)
                                if self.pooling_type == 'last':
                                    single_embedding = self._get_last_token(
                                        single_outputs.last_hidden_state, 
                                        single_processed.get('attention_mask')
                                    )
                                else:
                                    single_embedding = self._pooling_mean(
                                        single_outputs.last_hidden_state,
                                        single_processed.get('attention_mask')
                                    )
                        individual_embeddings.append(single_embedding)
                        if has_image:
                            successful_with_image += 1
                    except Exception as e_single:
                        # If individual processing with image fails, try without image
                        individual_failures += 1
                        if has_image:
                            self.image_processing_failures += 1
                            
                            # Log error for debugging (only first few failures)
                            if self.image_processing_failures <= 5:
                                error_type_single = type(e_single).__name__
                                error_msg_single = str(e_single)
                                tb_str_single = ''.join(traceback.format_exception(type(e_single), e_single, e_single.__traceback__, limit=2))
                                warnings.warn(
                                    f"Individual image processing failed ({error_type_single}): {error_msg_single[:300]}\n"
                                    f"  Image path: {image_path}\n"
                                    f"  Total failures so far: {self.image_processing_failures}\n"
                                    f"  Traceback: {tb_str_single}\n"
                                    f"  Falling back to text-only for this image."
                                )
                        
                        # Create conversation without image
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
                            try:
                                single_processed = self.embedder._preprocess_inputs([conv_no_img])
                                single_processed = {k: v.to(self.device) for k, v in single_processed.items()}
                                
                                with torch.no_grad():
                                    single_outputs = self.embedder.model(**single_processed)
                                    if self.pooling_type == 'last':
                                        single_embedding = self._get_last_token(
                                            single_outputs.last_hidden_state, 
                                            single_processed.get('attention_mask')
                                        )
                                    else:
                                        single_embedding = self._pooling_mean(
                                            single_outputs.last_hidden_state,
                                            single_processed.get('attention_mask')
                                        )
                                individual_embeddings.append(single_embedding)
                                if has_image:
                                    successful_without_image += 1
                            except Exception as e_fallback:
                                # If even text-only fails, use zero embedding as fallback
                                zero_embedding = torch.zeros(1, self.embedding_dim, device=self.device)
                                individual_embeddings.append(zero_embedding)
                        else:
                            # No text content, use zero embedding
                            zero_embedding = torch.zeros(1, self.embedding_dim, device=self.device)
                            individual_embeddings.append(zero_embedding)
                
                # Log summary statistics
                if has_images_in_batch and actual_image_count > 0:
                    if not hasattr(self, '_individual_stats_logged'):
                        self._individual_stats_logged = True
                        print(f"⚠️  Individual processing stats: {successful_with_image} with image, {successful_without_image} without image, {individual_failures} failures")
                
                # Stack individual embeddings
                if individual_embeddings:
                    embeddings = torch.cat(individual_embeddings, dim=0)
                    return embeddings
                else:
                    raise ValueError(f"All individual processing attempts failed. Original error: {e}")
            else:
                # No images in batch, but processing failed - this shouldn't happen
                raise ValueError(f"Processing failed without images: {e}")
        
        processed_inputs = {k: v.to(self.device) for k, v in processed_inputs.items()}
        
        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            mask = processed_inputs.get('attention_mask')
            # Pooling over token representations (no MLP projection)
            if self.pooling_type == 'last':
                embeddings = self._get_last_token(outputs.last_hidden_state, mask)
            else:
                embeddings = self._pooling_mean(outputs.last_hidden_state, mask)
        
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
        prompt_template = "The subject is {} the object"
        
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

    # ========== Vision Token Caching ==========

    # def _get_qwen3vl_model(self):
    #     """Get the underlying Qwen3VLModel instance, handling LoRA wrapping.
        
    #     With LoRA:  PeftModel -> .base_model -> .model -> may already be Qwen3VLModel
    #     Without:    Qwen3VLForEmbedding -> .model (Qwen3VLModel)
    #     """
    #     model = self.embedder.model
    #     if hasattr(model, 'base_model'):
    #         inner = model.base_model.model
    #     else:
    #         inner = model
    #     # inner could be Qwen3VLForEmbedding (has .model = Qwen3VLModel)
    #     # or already Qwen3VLModel (no .model attribute)
    #     if hasattr(inner, 'model'):
    #         return inner.model
    #     return inner

    def _get_qwen3vl_model(self):
        """获取原始Qwen3VLModel（绕过LoRA包装）"""
        model = self.embedder.model
        
        # 如果是PeftModel，获取base_model
        if hasattr(model, 'base_model'):
            # base_model就是Qwen3VLModel
            return model.base_model
        
        # 如果已经是Qwen3VLModel，直接返回
        return model
        

    def cache_image_features(self, image_path: str) -> Optional[Dict]:
        """Run the vision encoder once on the image and cache its output.
        
        Returns a cache dict that encode_text_with_cached_vision can use to skip
        the vision encoder entirely for all subsequent queries on the same image.
        Returns None if the image is invalid or processing fails.
        """
        try:
            pil_image = Image.open(image_path)
            pil_image.verify()
            pil_image = Image.open(image_path).copy()
        except Exception:
            return None

        conv = self.embedder.format_model_input(text="cache", image=image_path)
        try:
            processed = self.embedder._preprocess_inputs([conv])
            processed = {k: v.to(self.device) for k, v in processed.items()}
        except Exception:
            return None

        pixel_values = processed.get('pixel_values')
        image_grid_thw = processed.get('image_grid_thw')
        if pixel_values is None:
            return None

        qwen_model = self._get_qwen3vl_model()
        try:
            with torch.no_grad():
                image_outputs = qwen_model.get_image_features(
                    pixel_values, image_grid_thw, return_dict=True
                )
                cached_embeds = [e.detach().clone() for e in image_outputs.pooler_output]
                cached_deepstack = [
                    e.detach().clone() for e in (image_outputs.deepstack_features or [])
                ]
        except Exception:
            return None

        del processed, pixel_values
        torch.cuda.empty_cache()

        return {
            'pil_image': pil_image,
            'image_embeds': cached_embeds,
            'deepstack_features': cached_deepstack,
            'image_grid_thw': image_grid_thw.detach().clone(),
        }

    def encode_text_with_cached_vision(self, texts: List[str], image_cache: Dict) -> torch.Tensor:
        """Encode text queries with cached vision features — vision encoder is completely skipped.

        For N queries sharing the same image, the normal path runs the vision encoder N times
        on identical pixel data. This method monkey-patches get_image_features to return the
        cached output (tiled for the batch), so only the LLM layers execute per query.
        """
        import types as _types

        N = len(texts)
        if N == 0:
            return torch.zeros(0, self.embedding_dim, device=self.device)

        pil_image = image_cache['pil_image']
        cached_embeds = image_cache['image_embeds']
        cached_deepstack = image_cache['deepstack_features']

        conversations = []
        for text in texts:
            conv = self.embedder.format_model_input(
                text=text if text and text.strip() else "NULL",
                image=pil_image,
            )
            conversations.append(conv)

        self.embedder.model.eval()
        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.device) for k, v in processed_inputs.items()}

        qwen_model = self._get_qwen3vl_model()
        original_fn = qwen_model.get_image_features

        def _cached_get_image_features(pixel_values, image_grid_thw=None, **kwargs):
            tiled_pooler = list(cached_embeds) * N
            tiled_deepstack = [feat.repeat(N, 1) for feat in cached_deepstack]
            return _types.SimpleNamespace(
                pooler_output=tiled_pooler,
                deepstack_features=tiled_deepstack,
            )

        qwen_model.get_image_features = _cached_get_image_features
        try:
            with torch.no_grad():
                outputs = self.embedder.model(**processed_inputs)
                mask = processed_inputs.get('attention_mask')
                if self.pooling_type == 'last':
                    embeddings = self._get_last_token(outputs.last_hidden_state, mask)
                else:
                    embeddings = self._pooling_mean(outputs.last_hidden_state, mask)
        finally:
            qwen_model.get_image_features = original_fn

        return embeddings


def predict_relation_qwen3vl(retriever: Qwen3VLRetriever, image_path: str, 
                              subject_obj: Dict, object_obj: Dict,
                              original_width: int, original_height: int,
                              predicate_vectors: torch.Tensor, device: str = 'cuda') -> List[Dict]:
    """
    Predict relation using Qwen3VL-Embedding-2B retriever with bbox tokens.
    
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
    query_text = f"In the given image, the subject {subj_ref} is located at {subj_bbox_token},the object{obj_ref} is located at {obj_bbox_token}.Please describe the predicate relationship between the subject and the object as the subject is *predicate* the object."
    
    # Encode query: use original image + text with bbox tokens
    # Use image path string (like eval_stage3_qwen3vl_emb_lora.py does) - this works correctly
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


def build_pair_query_text(subject_obj: Dict, object_obj: Dict,
                          original_width: int, original_height: int) -> str:
    """构建单个物体对的query文本（不含图片编码）"""
    subj_bbox_token = format_bbox_as_special_token(
        subject_obj['bbox'], True, original_width, original_height
    )
    obj_bbox_token = format_bbox_as_special_token(
        object_obj['bbox'], True, original_width, original_height
    )
    subj_ref = format_object_with_ref(subject_obj['class_name'])
    obj_ref = format_object_with_ref(object_obj['class_name'])
    
    return (f"In the given image, the subject {subj_ref} is located at {subj_bbox_token},"
            f"the object{obj_ref} is located at {obj_bbox_token}."
            f"Please describe the predicate relationship between the subject and the object "
            f"as the subject is *predicate* the object.")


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


def split_data_shard(data_shard, num_workers):
    """
    将数据分片进一步分割成多个worker的数据块
    
    Args:
        data_shard: 数据分片（图片列表）
        num_workers: worker数量
    
    Returns:
        list: 分割后的数据块列表
    """
    if num_workers <= 1:
        return [data_shard]
    
    total = len(data_shard)
    if total == 0:
        return [[] for _ in range(num_workers)]
    
    chunk_size = math.ceil(total / num_workers)
    chunks = []
    
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        if start < total:
            chunks.append(data_shard[start:end])
        else:
            chunks.append([])
    
    return chunks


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


def process_data_shard(gpu_id, data_shard, model_path, lora_checkpoint, predicate_vectors_dict, 
                       result_queue, progress_queue, filtered_pairs_dict=None, worker_id=None,
                       pooling_type: str = 'last', max_batch_size: int = 256):
    """
    在指定GPU上处理数据分片（支持多worker，使用批量推理）
    
    Args:
        gpu_id: GPU ID (0, 1, 2, ...)
        data_shard: 该GPU要处理的数据分片（图片列表）
        model_path: 模型路径
        lora_checkpoint: LoRA checkpoint路径
        predicate_vectors_dict: 共享的谓词向量字典（通过Manager创建）
        result_queue: 结果队列
        progress_queue: 进度队列
        filtered_pairs_dict: 过滤后的物体对字典，key为image_id，value为过滤后的物体对列表 [[subject_id, object_id], ...]
        worker_id: Worker ID (0, 1, 2, ...)，如果为None则表示单worker模式
        max_batch_size: 批量推理时每批最大query数量（默认256）
    """
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    
    # 构建worker标识符（用于日志输出）
    worker_str = f"Worker{worker_id}" if worker_id is not None else ""
    gpu_worker_str = f"GPU{gpu_id}" + (f" {worker_str}" if worker_id is not None else "")
    
    try:
        # Initialize Qwen3VL retriever
        if worker_id is not None:
            progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始加载模型..."))
        
        retriever = Qwen3VLRetriever(
            model_path=model_path,
            lora_checkpoint=lora_checkpoint,
            device=device,
            use_image=True,
            gpu_id=gpu_id,
            pooling_type=pooling_type
        )
        progress_queue.put((gpu_id, f"{gpu_worker_str}: Qwen3VL模型加载成功"))
        
        # 获取或预计算谓词向量
        # 使用gpu_id和worker_id的组合作为key，确保每个worker独立计算（避免竞争）
        predicate_key = f"{gpu_id}_worker{worker_id}" if worker_id is not None else str(gpu_id)
        
        if predicate_key not in predicate_vectors_dict:
            # 如果该worker还没有谓词向量，则预计算
            predicate_vectors = precompute_predicate_vectors(
                retriever, PREDICATES, device=device,
                progress_queue=progress_queue, gpu_id=gpu_id
            )
            predicate_vectors_dict[predicate_key] = predicate_vectors.cpu()  # 保存到CPU以便共享
        else:
            # 使用共享的谓词向量（需要移回GPU）
            predicate_vectors = predicate_vectors_dict[predicate_key].to(device)
            progress_queue.put((gpu_id, f"{gpu_worker_str}: 使用共享谓词向量，开始处理图片..."))
        
        # 处理该GPU的数据分片
        per_image_candidates = {}
        all_relations_info = []
        per_image_filter_stats = {}  # 存储每张图片的过滤统计信息
        processed_images = 0
        total_images = len(data_shard)
        
        # 发送开始处理的消息
        progress_queue.put((gpu_id, f"{gpu_worker_str}: 开始处理 {total_images} 张图片"))
        
        for img_idx, img_data in enumerate(data_shard):
            image_id = img_data['image_id']
            image_path = img_data['image_path']
            objects = img_data['objects']
            relations = img_data['relations']
            
            # 检查图像是否存在
            if not os.path.exists(image_path):
                progress_queue.put((gpu_id, f"⚠️  {gpu_worker_str}: 图像不存在 {image_path}"))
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
            
            # 从预过滤结果中获取过滤后的物体对
            filtered_pairs_set = None
            filter_stats = None
            gt_recall_stats = None
            
            if filtered_pairs_dict is not None and image_id in filtered_pairs_dict:
                # 读取预过滤结果
                filtered_pairs_data = filtered_pairs_dict[image_id]
                filtered_pairs_list = filtered_pairs_data.get('filtered_pairs', [])
                # 转换为集合以便快速查找
                filtered_pairs_set = {(pair[0], pair[1]) for pair in filtered_pairs_list}
                
                # 获取统计信息（如果存在）
                filter_stats = filtered_pairs_data.get('statistics')
                gt_recall_stats = filtered_pairs_data.get('gt_recall_statistics')
                
                if progress_queue is not None and filter_stats:
                    progress_queue.put((gpu_id, f"{gpu_worker_str}: 图片{image_id} - 使用预过滤结果，保留 {filter_stats.get('kept_pairs', len(filtered_pairs_set))} 对物体对"))
            
            # ========== 批量推理：收集所有物体对，批量编码，矩阵计算相似度 ==========
            
            # Step 1: 收集所有待预测的物体对
            pairs_list = []  # [(subject_id, object_id), ...]
            if filtered_pairs_set is not None:
                for subject_id, object_id in filtered_pairs_set:
                    pairs_list.append((subject_id, object_id))
            else:
                object_ids = list(obj_dict.keys())
                for i, subject_id in enumerate(object_ids):
                    for j, object_id in enumerate(object_ids):
                        if i == j:
                            continue
                        pairs_list.append((subject_id, object_id))
            
            if not pairs_list:
                per_image_candidates[image_id] = image_candidates
                if filter_stats is not None:
                    per_image_filter_stats[image_id] = {
                        'filter_statistics': filter_stats,
                        'gt_recall_statistics': gt_recall_stats
                    }
                processed_images += 1
                continue
            
            # Step 2: 缓存图像视觉特征（vision encoder只运行一次，后续所有batch复用）
            image_cache = retriever.cache_image_features(image_path)
            if image_cache is None:
                progress_queue.put((gpu_id, f"⚠️  {gpu_worker_str}: 图像无效或视觉特征缓存失败 {image_path}"))
                per_image_candidates[image_id] = image_candidates
                processed_images += 1
                continue
            
            # Step 3: 构建所有query文本
            all_query_texts = []
            for subject_id, object_id in pairs_list:
                query_text = build_pair_query_text(
                    obj_dict[subject_id], obj_dict[object_id],
                    original_width, original_height
                )
                all_query_texts.append(query_text)
            
            num_pairs = len(pairs_list)
            
            # Step 4: 分批编码（使用缓存的视觉特征，跳过重复的vision encoder）
            all_embeddings = []
            for batch_start in range(0, num_pairs, max_batch_size):
                batch_end = min(batch_start + max_batch_size, num_pairs)
                batch_texts = all_query_texts[batch_start:batch_end]
                
                try:
                    batch_embeddings = retriever.encode_text_with_cached_vision(batch_texts, image_cache)
                    all_embeddings.append(batch_embeddings)
                except Exception as e:
                    try:
                        batch_images = [image_path] * (batch_end - batch_start)
                        batch_embeddings = retriever.encode_text(batch_texts, images=batch_images)
                        all_embeddings.append(batch_embeddings)
                    except Exception as e2:
                        error_msg = f"{gpu_worker_str}: 编码失败 {image_path} batch[{batch_start}:{batch_end}]: {str(e2)}"
                        progress_queue.put((gpu_id, f"⚠️  {error_msg}"))
                        zero_embeddings = torch.zeros(batch_end - batch_start, retriever.embedding_dim, device=device)
                        all_embeddings.append(zero_embeddings)
                
                if batch_end < num_pairs:
                    torch.cuda.empty_cache()
            
            del image_cache
            
            # [num_pairs, embedding_dim]
            all_embeddings = torch.cat(all_embeddings, dim=0)
            
            # Step 5: 一次性矩阵乘法计算所有pair与所有谓词的相似度
            pred_vecs = predicate_vectors if predicate_vectors.device == torch.device(device) else predicate_vectors.to(device)
            
            with torch.no_grad():
                all_embeddings_norm = F.normalize(all_embeddings, p=2, dim=-1)
                pred_vecs_norm = F.normalize(pred_vecs, p=2, dim=-1)
                # [num_pairs, num_predicates]
                all_similarities = torch.matmul(all_embeddings_norm, pred_vecs_norm.t())
            
            del all_embeddings, all_embeddings_norm
            torch.cuda.empty_cache()
            
            # Step 6: 从相似度矩阵构建候选列表（GT判断逻辑与原代码一致）
            for pair_idx, (subject_id, object_id) in enumerate(pairs_list):
                subject_obj = obj_dict[subject_id]
                object_obj = obj_dict[object_id]
                similarities = all_similarities[pair_idx]  # [num_predicates]
                
                has_gt = (subject_id, object_id) in gt_relations_map
                gt_predicates = gt_relations_map.get((subject_id, object_id), [])
                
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
                
                relation_idx_start = image_relation_idx - len(gt_predicates) if has_gt else -1
                
                for pred_i, predicate in enumerate(PREDICATES):
                    sim_value = similarities[pred_i].item()
                    is_correct = False
                    if has_gt and predicate in gt_predicates:
                        is_correct = True
                    
                    relation_idx = -1
                    if is_correct and has_gt:
                        for idx, gt_pred in enumerate(gt_predicates):
                            if gt_pred == predicate:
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
                        'predicted_predicate': predicate,
                        'similarity': sim_value,
                        'is_correct': is_correct,
                        'has_gt': has_gt
                    })
            
            del all_similarities
            torch.cuda.empty_cache()
            
            per_image_candidates[image_id] = image_candidates
            
            # 记录过滤统计信息（如果提供了预过滤结果）
            if filter_stats is not None:
                per_image_filter_stats[image_id] = {
                    'filter_statistics': filter_stats,
                    'gt_recall_statistics': gt_recall_stats
                }
            processed_images += 1
            
            # 更新进度（每5张图片更新一次，平衡实时性和性能）
            if processed_images % 5 == 0 or processed_images == total_images:
                progress_queue.put((gpu_id, f"{gpu_worker_str}: 已处理 {processed_images}/{total_images} 张图片 ({processed_images*100//total_images}%)"))
        
        # 收集图像处理统计信息
        image_stats = {
            'total_image_attempts': retriever.total_image_attempts,
            'image_processing_failures': retriever.image_processing_failures,
            'image_path_exists': retriever.image_path_exists,
            'image_path_not_found': retriever.image_path_not_found
        }
        
        # 将结果放入队列
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'per_image_candidates': per_image_candidates,
            'all_relations_info': all_relations_info,
            'per_image_filter_stats': per_image_filter_stats,
            'image_processing_stats': image_stats
        })
        
        progress_queue.put((gpu_id, f"✅ {gpu_worker_str}: 完成处理 {processed_images} 张图片"))
        
    except Exception as e:
        import traceback
        error_msg = f"{gpu_worker_str}处理失败: {str(e)}\n{traceback.format_exc()}"
        result_queue.put({
            'gpu_id': gpu_id,
            'worker_id': worker_id,
            'error': error_msg
        })
        progress_queue.put((gpu_id, f"❌ {error_msg}"))


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Qwen3VL-Embedding-2B场景图关系预测与Per-Image Recall@50计算（使用bbox token，支持last/mean pooling，不使用MLP）')
    parser.add_argument('--num_gpus', type=int, default=None,
                        help='指定使用的GPU数量（默认：使用所有GPU，或从NUM_GPUS环境变量/配置变量读取）')
    parser.add_argument('--input_file', type=str, default=None,
                        help='输入文件路径（默认：使用配置文件中的INPUT_FILE）')
    parser.add_argument('--output_file', type=str, default=None,
                        help='输出文件路径（默认：使用配置文件中的OUTPUT_FILE）')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Qwen3VL-Embedding-2B模型路径（默认：使用配置文件中的MODEL_PATH）')
    parser.add_argument('--lora_checkpoint', type=str, default=None,
                        help='LoRA checkpoint路径（可选，默认：不使用LoRA，使用配置文件中的LORA_CHECKPOINT）')
    parser.add_argument('--filtered_pairs_file', type=str, default=None,
                        help='预过滤结果文件路径（JSON格式），如果提供则只对过滤后的物体对进行推理')
    parser.add_argument('--enable_pair_filter', action='store_true',
                        help='启用运行时物体对过滤（基于IoU和归一化中心距离），会在推理前计算过滤结果')
    parser.add_argument('--distance_threshold', type=float, default=0.1,
                        help='归一化距离阈值，仅在启用--enable_pair_filter时有效（默认0.1）')
    parser.add_argument('--save_filtered_pairs', type=str, default=None,
                        help='保存运行时过滤结果到JSON文件（保存后可通过--filtered_pairs_file复用）')
    parser.add_argument('--workers_per_gpu', type=int, default=1,
                        help='每个GPU上的worker数量（默认1，即单worker模式）')
    parser.add_argument('--pooling', type=str, default='last', choices=['last', 'mean'],
                        help='池化方式：last=最后一个非padding token（默认），mean=对非padding token做平均')
    parser.add_argument('--max_batch_size', type=int, default=256,
                        help='批量推理时每批最大query数量（默认256，可根据显存调整）')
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
    lora_checkpoint = args.lora_checkpoint if args.lora_checkpoint else LORA_CHECKPOINT
    
    print("="*80)
    print("Qwen3VL-Embedding-2B场景图关系预测与Per-Image Recall@50计算（使用bbox token，使用last token hidden state，不使用MLP）")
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
    
    print(f"\n📊 模型配置:")
    print(f"   模型路径: {model_path}")
    if lora_checkpoint:
        print(f"   LoRA checkpoint: {lora_checkpoint}")
    else:
        print(f"   LoRA checkpoint: 无（使用基础模型）")
    
    # 加载数据
    print(f"\n📖 正在加载数据: {input_file}")
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    total_images = len(data)
    total_relations = sum(len(img['relations']) for img in data)
    print(f"   加载了 {total_images} 张图片，共 {total_relations} 个关系")
    
    # 加载预过滤结果（如果提供）
    filtered_pairs_dict = None
    if args.filtered_pairs_file:
        print(f"\n📖 正在加载预过滤结果: {args.filtered_pairs_file}")
        if not os.path.exists(args.filtered_pairs_file):
            print(f"❌ 错误: 过滤结果文件不存在: {args.filtered_pairs_file}")
            return
        
        with open(args.filtered_pairs_file, 'r', encoding='utf-8') as f:
            filter_data = json.load(f)
        
        # 提取过滤结果字典
        if 'filtered_results' in filter_data:
            filtered_pairs_dict = filter_data['filtered_results']
            print(f"   加载了 {len(filtered_pairs_dict)} 张图片的过滤结果")
            
            # 显示汇总统计
            if 'summary' in filter_data:
                summary = filter_data['summary']
                print(f"   总物体对数: {summary.get('total_pairs', 'N/A')}")
                print(f"   保留物体对数: {summary.get('total_kept_pairs', 'N/A')}")
                print(f"   整体保留率: {summary.get('overall_keep_ratio', 0)*100:.2f}%")
        else:
            print("⚠️  警告: 过滤结果文件格式不正确，将使用所有物体对")
    else:
        print(f"\n🔍 未提供预过滤结果文件")
    
    # 运行时物体对过滤（如果启用且未提供预过滤文件）
    if args.enable_pair_filter and filtered_pairs_dict is None:
        if not PAIR_FILTER_AVAILABLE:
            print("\n❌ 错误: 请求启用物体对过滤，但pair_filter_iou_distance模块不可用")
            print("   请确保 pair_filter_iou_distance.py 文件存在且可导入")
            return
        
        distance_threshold = args.distance_threshold
        print(f"\n🔍 运行时物体对过滤: 已启用")
        print(f"   归一化距离阈值: {distance_threshold}")
        print(f"   过滤条件: IoU > 0 或 归一化中心距离 < {distance_threshold}")
        
        filtered_pairs_dict = {}
        total_original_pairs = 0
        total_kept_pairs_count = 0
        total_gt_pairs_count = 0
        total_recalled_gt_count = 0
        
        for img_data in tqdm(data, desc="计算物体对过滤"):
            image_id = img_data['image_id']
            objects = img_data['objects']
            relations = img_data.get('relations', [])
            image_path = img_data['image_path']
            
            if not os.path.exists(image_path):
                continue
            
            with Image.open(image_path) as img:
                img_w, img_h = img.size
            
            obj_dict = {obj['id']: obj for obj in objects}
            sorted_obj_ids = sorted(obj_dict.keys())
            objects_list = [obj_dict[oid] for oid in sorted_obj_ids]
            
            num_objects = len(objects_list)
            num_pairs = num_objects * (num_objects - 1) if num_objects > 1 else 0
            
            if num_pairs <= 4:
                all_pairs = []
                for i, oid1 in enumerate(sorted_obj_ids):
                    for j, oid2 in enumerate(sorted_obj_ids):
                        if i != j:
                            all_pairs.append([oid1, oid2])
                gt_pair_set = set((r['subject_id'], r['object_id']) for r in relations)
                gt_count = len(gt_pair_set)
                filtered_pairs_dict[image_id] = {
                    'filtered_pairs': all_pairs,
                    'statistics': {
                        'total_pairs': num_pairs,
                        'kept_pairs': num_pairs,
                        'filtered_pairs': 0,
                        'keep_ratio': 1.0,
                        'distance_threshold': distance_threshold,
                    },
                    'gt_recall_statistics': {
                        'total_gt_pairs': gt_count,
                        'recalled_gt_pairs': gt_count,
                        'missed_gt_pairs': 0,
                        'recall': 1.0
                    }
                }
                total_original_pairs += num_pairs
                total_kept_pairs_count += num_pairs
                total_gt_pairs_count += gt_count
                total_recalled_gt_count += gt_count
            else:
                filtered_pairs, filter_stats = filter_object_pairs(
                    objects_list, img_w, img_h, distance_threshold
                )
                gt_recall_stats = calculate_gt_pair_recall(filtered_pairs, relations, objects_list)
                
                filtered_id_pairs = []
                for idx1, idx2 in filtered_pairs:
                    filtered_id_pairs.append([sorted_obj_ids[idx1], sorted_obj_ids[idx2]])
                
                stats_clean = {k: v for k, v in filter_stats.items() if k != 'all_pairs_info'}
                gt_stats_clean = {k: v for k, v in gt_recall_stats.items()
                                  if k not in ('recalled_pairs_info', 'missed_pairs_info')}
                
                filtered_pairs_dict[image_id] = {
                    'filtered_pairs': filtered_id_pairs,
                    'statistics': stats_clean,
                    'gt_recall_statistics': gt_stats_clean
                }
                
                total_original_pairs += filter_stats['total_pairs']
                total_kept_pairs_count += filter_stats['kept_pairs']
                total_gt_pairs_count += gt_recall_stats['total_gt_pairs']
                total_recalled_gt_count += gt_recall_stats['recalled_gt_pairs']
        
        print(f"\n📊 运行时过滤结果:")
        print(f"   处理图片数: {len(filtered_pairs_dict)}")
        print(f"   总物体对数: {total_original_pairs}")
        print(f"   保留物体对数: {total_kept_pairs_count}")
        if total_original_pairs > 0:
            print(f"   保留率: {total_kept_pairs_count / total_original_pairs * 100:.2f}%")
        if total_gt_pairs_count > 0:
            print(f"   GT召回率: {total_recalled_gt_count / total_gt_pairs_count * 100:.2f}% ({total_recalled_gt_count}/{total_gt_pairs_count})")
        
        # 保存过滤结果到文件（如果指定了保存路径）
        if args.save_filtered_pairs:
            save_path = args.save_filtered_pairs
            print(f"\n💾 正在保存过滤结果到: {save_path}")
            
            save_data = {
                'summary': {
                    'total_images': len(filtered_pairs_dict),
                    'total_pairs': total_original_pairs,
                    'total_kept_pairs': total_kept_pairs_count,
                    'overall_keep_ratio': total_kept_pairs_count / total_original_pairs if total_original_pairs > 0 else 0,
                    'distance_threshold': distance_threshold,
                    'total_gt_pairs': total_gt_pairs_count,
                    'total_recalled_gt_pairs': total_recalled_gt_count,
                    'gt_recall': total_recalled_gt_count / total_gt_pairs_count if total_gt_pairs_count > 0 else 0
                },
                'filtered_results': filtered_pairs_dict
            }
            
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            print(f"   ✅ 过滤结果已保存，下次可通过 --filtered_pairs_file {save_path} 直接复用")
    
    if filtered_pairs_dict is None and not args.enable_pair_filter:
        print(f"   将使用所有物体对")
    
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
    
    # 如果每GPU有多个worker，需要进一步分割数据
    workers_per_gpu = args.workers_per_gpu
    total_workers = num_gpus * workers_per_gpu
    
    if workers_per_gpu > 1:
        print(f"\n📊 Worker分片: 每个GPU将使用 {workers_per_gpu} 个worker并行处理")
        print(f"   总worker数: {total_workers}")
    
    # 使用多进程进行多GPU并行推理
    print(f"\n🚀 开始多GPU并行推理 ({num_gpus} 个GPU, 每GPU {workers_per_gpu} 个worker)...\n")
    
    # 创建共享字典和队列
    manager = Manager()
    predicate_vectors_dict = manager.dict()  # 共享的谓词向量字典
    # 将过滤结果字典转换为Manager.dict以便在进程间共享
    if filtered_pairs_dict is not None:
        shared_filtered_pairs_dict = manager.dict(filtered_pairs_dict)
    else:
        shared_filtered_pairs_dict = None
    result_queue = Queue()  # 结果队列
    progress_queue = Queue()  # 进度队列
    
    # 准备worker任务列表
    worker_tasks = []
    for gpu_id in range(num_gpus):
        if len(data_shards[gpu_id]) > 0:
            if workers_per_gpu > 1:
                # 将GPU的数据分片进一步分割给多个worker
                worker_shards = split_data_shard(data_shards[gpu_id], workers_per_gpu)
                for worker_id in range(workers_per_gpu):
                    if len(worker_shards[worker_id]) > 0:
                        worker_tasks.append((gpu_id, worker_id, worker_shards[worker_id]))
            else:
                # 单worker模式
                worker_tasks.append((gpu_id, None, data_shards[gpu_id]))
    
    # 启动多个进程
    processes = []
    for gpu_id, worker_id, worker_shard in worker_tasks:
        p = Process(
        target=process_data_shard,
        args=(gpu_id, worker_shard, model_path, lora_checkpoint, 
              predicate_vectors_dict, result_queue, progress_queue,
              shared_filtered_pairs_dict, worker_id, args.pooling, args.max_batch_size)
        )
        p.start()
        processes.append(p)
        if worker_id is not None:
            print(f"   ✅ 启动GPU {gpu_id} Worker {worker_id}进程 (处理 {len(worker_shard)} 张图片)")
        else:
            print(f"   ✅ 启动GPU {gpu_id}进程 (处理 {len(worker_shard)} 张图片)")
    
    # 监控进度
    completed_gpus = set()
    progress_messages = {}
    
    def print_progress():
        """打印进度信息"""
        updated = False
        while not progress_queue.empty():
            try:
                gpu_id, message = progress_queue.get_nowait()
                # 使用gpu_id作为key，多个worker的进度会覆盖显示
                progress_messages[gpu_id] = message
                updated = True
            except:
                break
        
        # 如果有更新，打印所有GPU的最新进度
        if updated:
            # 打印所有GPU的最新进度（每个GPU显示最新的worker进度）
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
                result_key = (result['gpu_id'], result.get('worker_id'))
                completed_gpus.add(result_key)
            else:
                # 使用gpu_id和worker_id的组合作为key
                result_key = (result['gpu_id'], result.get('worker_id'))
                all_results[result_key] = result
                completed_gpus.add(result_key)
                gpu_id = result['gpu_id']
                worker_id = result.get('worker_id')
                if worker_id is not None:
                    print(f"\n   ✅ GPU {gpu_id} Worker {worker_id} 完成", flush=True)
                else:
                    print(f"\n   ✅ GPU {gpu_id} 完成", flush=True)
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
    
    # 合并所有GPU和Worker的结果
    per_image_candidates = {}
    all_relations_info = []
    all_per_image_filter_stats = {}
    
    # 按GPU ID和Worker ID顺序合并结果
    sorted_keys = sorted(all_results.keys(), key=lambda x: (x[0], x[1] if x[1] is not None else -1))
    for result_key in sorted_keys:
        result = all_results[result_key]
        if 'error' in result:
            continue
        
        # 合并每张图片的候选（如果同一张图片被多个worker处理，会合并候选列表）
        for image_id, candidates in result['per_image_candidates'].items():
            if image_id not in per_image_candidates:
                per_image_candidates[image_id] = []
            per_image_candidates[image_id].extend(candidates)
        
        # 合并关系信息
        all_relations_info.extend(result.get('all_relations_info', []))
        
        # 合并过滤统计信息
        if 'per_image_filter_stats' in result:
            all_per_image_filter_stats.update(result['per_image_filter_stats'])
    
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
    
    # 统计图像处理失败情况（合并所有worker的统计）
    total_image_attempts = sum(
        r.get('image_processing_stats', {}).get('total_image_attempts', 0)
        for r in all_results.values()
        if 'error' not in r
    )
    total_image_failures = sum(
        r.get('image_processing_stats', {}).get('image_processing_failures', 0)
        for r in all_results.values()
        if 'error' not in r
    )
    total_image_path_exists = sum(
        r.get('image_processing_stats', {}).get('image_path_exists', 0)
        for r in all_results.values()
        if 'error' not in r
    )
    total_image_path_not_found = sum(
        r.get('image_processing_stats', {}).get('image_path_not_found', 0)
        for r in all_results.values()
        if 'error' not in r
    )
    
    print(f"\n📊 图像处理统计:")
    print(f"   图像路径存在次数: {total_image_path_exists}")
    print(f"   图像路径不存在次数: {total_image_path_not_found}")
    if total_image_attempts > 0:
        failure_rate = (total_image_failures / total_image_attempts) * 100
        print(f"   图像处理尝试次数: {total_image_attempts}")
        print(f"   图像处理失败次数: {total_image_failures}")
        print(f"   失败率: {failure_rate:.2f}%")
        if total_image_failures > 0:
            print(f"   ⚠️  注意: {total_image_failures} 次图像处理失败，已自动降级为纯文本模式")
    else:
        print(f"   ⚠️  警告: 没有尝试处理任何图像！")
        if total_image_path_not_found > 0:
            print(f"   可能原因: {total_image_path_not_found} 个图像路径不存在")
    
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
    
    # 显示过滤统计信息（如果使用了预过滤结果）
    if all_per_image_filter_stats:
        print(f"\n📊 物体对过滤统计:")
        total_filter_pairs = sum(s['filter_statistics']['total_pairs'] for s in all_per_image_filter_stats.values())
        total_kept_pairs = sum(s['filter_statistics']['kept_pairs'] for s in all_per_image_filter_stats.values())
        total_gt_pairs_in_filter = sum(s['gt_recall_statistics']['total_gt_pairs'] for s in all_per_image_filter_stats.values())
        total_recalled_gt_pairs = sum(s['gt_recall_statistics']['recalled_gt_pairs'] for s in all_per_image_filter_stats.values())
        
        print(f"   总物体对数（过滤前）: {total_filter_pairs}")
        print(f"   保留物体对数（过滤后）: {total_kept_pairs}")
        print(f"   过滤率: {(1 - total_kept_pairs / total_filter_pairs) * 100:.2f}%" if total_filter_pairs > 0 else "   过滤率: N/A")
        print(f"   总GT物体对数: {total_gt_pairs_in_filter}")
        print(f"   召回GT物体对数: {total_recalled_gt_pairs}")
        print(f"   GT召回率: {total_recalled_gt_pairs / total_gt_pairs_in_filter * 100:.2f}%" if total_gt_pairs_in_filter > 0 else "   GT召回率: N/A")
    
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
            'model': 'Qwen3VL-Embedding-2B (last token hidden state, without MLP)',
            'query_format': 'bbox_tokens',
            'lora_checkpoint': lora_checkpoint if lora_checkpoint else None,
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
            'avg_gt_pairs_per_image': total_gt_pairs / len(per_image_candidates) if len(per_image_candidates) > 0 else 0,
            # 过滤统计
            'pair_filter_enabled': filtered_pairs_dict is not None,
            'filtered_pairs_file': args.filtered_pairs_file if args.filtered_pairs_file else None
        },
        'per_image_results': recall_results['per_image_results'],
        'mean_recall_per_predicate': mean_recall_results['per_predicate_recall'],
        'all_relations': all_relations_info,
        'per_image_top100_candidates': per_image_top100_candidates,
        'top50_global_candidates': top50_global_candidates,
        'per_image_filter_stats': all_per_image_filter_stats,  # 过滤统计信息（如果使用了预过滤结果）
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
