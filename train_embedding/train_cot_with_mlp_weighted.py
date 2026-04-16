#!/usr/bin/env python
import os
import sys
import json
import random
import shutil
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
from PIL import Image

import numpy as np
from tqdm import tqdm
from datetime import datetime

import wandb
import gc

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


# ------------------------------
# InfoNCE Loss with Negative Weights
# ------------------------------
class InfoNCELoss(nn.Module):
    """
    InfoNCE Loss for contrastive learning with in-batch negatives.
    
    For each query, the positive is its corresponding label.
    All other labels in the batch are used as negatives.
    
    When neg_weights=True, negative samples are weighted based on their similarity
    to the positive label. Higher similarity negatives get higher weights.
    """
    
    def __init__(self, temperature: float = 0.07, neg_weights: bool = False):
        super().__init__()
        self.temperature = temperature
        self.neg_weights = neg_weights
    
    def forward(
        self, 
        query_embeddings: torch.Tensor,
        label_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss with in-batch negatives.
        
        Args:
            query_embeddings: Query embeddings [batch_size, embedding_dim]
            label_embeddings: Label embeddings [batch_size, embedding_dim]
            
        Returns:
            Scalar loss value
        """
        batch_size = query_embeddings.shape[0]
        
        # Normalize embeddings
        query_embeddings = F.normalize(query_embeddings, p=2, dim=-1)
        label_embeddings = F.normalize(label_embeddings, p=2, dim=-1)
        
        # Compute similarity matrix: [batch_size, batch_size]
        # query_embeddings @ label_embeddings.T gives similarity between each query and each label
        similarity_matrix = torch.matmul(query_embeddings, label_embeddings.t()) / self.temperature
        
        # Labels are diagonal indices (each query matches its own label)
        labels = torch.arange(batch_size, dtype=torch.long, device=query_embeddings.device)
        
        if self.neg_weights:
            # Compute label-label similarity matrix to weight negatives
            # [batch_size, batch_size]: similarity between each label and each label
            label_similarity_matrix = torch.matmul(label_embeddings, label_embeddings.t())
            
            # For each query i, compute weighted loss
            # The weight for negative j (j != i) is based on similarity between label_i and label_j
            # Higher similarity -> higher weight -> more emphasis on separating hard negatives
            losses = []
            for i in range(batch_size):
                # Get similarity scores for query i with all labels
                query_i_similarities = similarity_matrix[i]  # [batch_size]
                
                # Get similarity between positive label_i and all other labels
                label_i_similarities = label_similarity_matrix[i]  # [batch_size]
                
                # Create weights for negative samples based on label similarity
                # Similarity is in [-1, 1] range, convert to [0, 1] for weights
                # Higher similarity -> higher weight (harder negatives get more weight)
                # We add a small epsilon to ensure minimum weight for all negatives
                neg_weights_i = (label_i_similarities + 1.0) / 2.0  # Normalize to [0, 1]
                
                # Set weight for positive sample to 0 (we don't want to weight it)
                neg_weights_i[i] = 0.0
                
                # Compute log softmax probabilities
                log_probs = F.log_softmax(query_i_similarities, dim=0)
                probs = torch.exp(log_probs)  # [batch_size]
                
                # Standard negative log likelihood for positive sample
                nll_positive = -log_probs[i]
                
                # Weighted penalty for negative samples
                # For each negative j, the penalty is weighted by its similarity to positive label_i
                # Higher similarity negatives contribute more to the loss
                # If a negative is similar to positive label (high neg_weights_i[j]) 
                # but query-label similarity is low (low probs[j], meaning pulled far),
                # then neg_weights_i[j] * probs[j] is small -> small penalty -> good (reward)
                # If a negative is similar to positive label (high neg_weights_i[j])
                # and query-label similarity is high (high probs[j], meaning pulled close),
                # then neg_weights_i[j] * probs[j] is large -> large penalty -> bad
                # This encourages pulling away hard negatives (similar to positive label)
                neg_penalty = torch.sum(neg_weights_i * probs)
                
                # Total loss: NLL for positive + weighted penalty for hard negatives
                # The penalty encourages the model to push away similar negatives more
                loss_i = nll_positive + neg_penalty
                losses.append(loss_i)
            
            loss = torch.stack(losses).mean()
        else:
            # Standard InfoNCE loss without weighting
            loss = F.cross_entropy(similarity_matrix, labels, reduction='mean')
        
        return loss


# ------------------------------
# Model Wrapper with LoRA and MLP
# ------------------------------
class Qwen3VLEmbeddingModelWithLoRAAndMLP(nn.Module):
    """
    Wrapper model that uses Qwen3-VL-Embedding encoder with LoRA fine-tuning,
    and adds a trainable MLP projection head that is applied to both query and label embeddings.
    """
    
    def __init__(
        self,
        model_path: str,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[List[str]] = None,
        use_image: bool = False,
        temperature: float = 0.07,
        mlp_input_dim: int = 2048,
        mlp_hidden_dim: int = 2048,
        mlp_output_dim: int = 2048,
        mlp_dropout: float = 0.1,
        neg_weights: bool = False
    ):
        super().__init__()
        self.use_image = use_image
        self.temperature = temperature
        
        # Load Qwen3-VL-Embedding model
        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
            **{}
        )
        
        # Freeze base model parameters before applying LoRA
        for param in self.embedder.model.parameters():
            param.requires_grad = False
        
        # Set default LoRA target modules if not provided
        if lora_target_modules is None:
            # Common target modules for transformer models
            lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        
        # Configure LoRA
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="FEATURE_EXTRACTION"
        )
        
        # Apply LoRA to the model (this will unfreeze LoRA parameters)
        self.embedder.model = get_peft_model(self.embedder.model, lora_config)
        
        # Register embedder.model as a submodule so that model.parameters() can find it
        # Since Qwen3VLEmbedder is not a nn.Module, we need to register its model directly
        self.model = self.embedder.model
        
        # Add trainable MLP projection head for both query and label embeddings
        # The same projection head is shared for both query and label
        self.query_projection = ProjectionHead(
            input_dim=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            output_dim=mlp_output_dim,
            dropout=mlp_dropout
        )
        # MLP parameters are trainable by default (requires_grad=True)
        
        # Check dimension compatibility
        # Get embedding dimension from model config
        embedding_dim = self.embedder.model.config.text_config.hidden_size if hasattr(self.embedder.model.config, 'text_config') else mlp_input_dim
        if mlp_output_dim != embedding_dim:
            import warnings
            warnings.warn(
                f"⚠️  MLP output dimension ({mlp_output_dim}) != embedding dimension ({embedding_dim}). "
                f"This may cause dimension mismatch in loss computation. "
                f"Consider setting mlp_output_dim={embedding_dim}.",
                UserWarning
            )
        
        # Loss function with neg_weights parameter
        self.loss_fn = InfoNCELoss(temperature=temperature, neg_weights=neg_weights)
    
    def train(self, mode: bool = True):
        """Override train to set model mode"""
        super().train(mode)
        return self
    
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
        Encode texts (and optionally images) using Qwen3-VL-Embedding model.
        
        Args:
            texts: List of text strings
            images: Optional list of image paths (or None for each item)
            
        Returns:
            Embeddings tensor [batch_size, embedding_dim]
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
        
        # Format inputs using embedder's method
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
            conversations.append(conv)
        
        # Preprocess inputs
        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.embedder.model.device) for k, v in processed_inputs.items()}
        
        # Forward pass (with gradients enabled for LoRA)
        # Directly call model to bypass @torch.no_grad() in embedder.forward()
        outputs = self.embedder.model(**processed_inputs)
        attention_mask = processed_inputs.get('attention_mask')
        
        # Pool embeddings (mean pooling over all non-padding tokens)
        embeddings = self._pooling_mean(outputs.last_hidden_state, attention_mask)
        
        return embeddings
    
    def forward(
        self,
        query_texts: List[str],
        label_texts: List[str],
        query_images: Optional[List[Optional[str]]] = None,
        label_images: Optional[List[Optional[str]]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for contrastive learning.
        
        Args:
            query_texts: List of query texts
            label_texts: List of label texts (positive samples)
            query_images: Optional list of query image paths
            label_images: Optional list of label image paths (usually None for text-only labels)
            
        Returns:
            Dictionary with 'loss' and optionally 'query_emb', 'label_emb', 'query_emb_raw', 'label_emb_raw'
        """
        # Encode queries
        query_embeddings_raw = self.encode_text(query_texts, query_images)  # [batch_size, embedding_dim]
        
        # Encode labels
        label_embeddings_raw = self.encode_text(label_texts, label_images)  # [batch_size, embedding_dim]
        
        # Apply MLP projection to both query and label embeddings (using the same projection head)
        query_embeddings = self.query_projection(query_embeddings_raw)  # [batch_size, mlp_output_dim]
        label_embeddings = self.query_projection(label_embeddings_raw)  # [batch_size, mlp_output_dim]
        
        # Check dimension compatibility for loss computation
        if query_embeddings.shape[-1] != label_embeddings.shape[-1]:
            raise ValueError(
                f"Dimension mismatch: query_embeddings.shape[-1]={query_embeddings.shape[-1]} "
                f"!= label_embeddings.shape[-1]={label_embeddings.shape[-1]}. "
                f"MLP output dimension must match for InfoNCE loss."
            )
        
        # Compute loss (with in-batch negatives, optionally weighted)
        loss = self.loss_fn(query_embeddings, label_embeddings)
        
        return {
            'loss': loss,
            'query_emb': query_embeddings,
            'query_emb_raw': query_embeddings_raw,
            'label_emb': label_embeddings,
            'label_emb_raw': label_embeddings_raw
        }


# ------------------------------
# Dataset
# ------------------------------
class ContrastiveDataset(Dataset):
    """
    Dataset for contrastive learning.
    
    Each sample contains:
    - query: text (and optionally image)
    - label: text (and optionally image)
    """
    
    def __init__(
        self, 
        json_path: str,
        use_image: bool = False,
        image_dir: Optional[str] = None
    ):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        raw_samples = data if isinstance(data, list) else data.get('results', [])
        
        # Filter out samples with empty query or label
        self.samples = []
        filtered_count = 0
        for sample in raw_samples:
            query = sample.get('query', '')
            label = sample.get('label', '')
            # Only keep samples where both query and label are non-empty after stripping whitespace
            if query and query.strip() and label and label.strip():
                self.samples.append(sample)
            else:
                filtered_count += 1
        
        self.use_image = use_image
        self.image_dir = image_dir
        
        print(f"Loaded {len(raw_samples)} samples from {json_path}")
        if filtered_count > 0:
            print(f"⚠️  Filtered out {filtered_count} samples with empty query or label")
        print(f"Using {len(self.samples)} valid samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        query = sample.get('query', '')
        label = sample.get('label', '')
        
        if not query or not label:
            raise ValueError(f"Missing query or label for sample index {idx}")
        
        query_image = None
        label_image = None
        
        if self.use_image and self.image_dir:
            # If image_id is available, use it to construct image path
            image_id = sample.get('image_id', '')
            if image_id:
                possible_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
                for ext in possible_extensions:
                    image_path = os.path.join(self.image_dir, f"{image_id}{ext}")
                    if os.path.exists(image_path):
                        query_image = image_path
                        label_image = image_path  # Use same image for both query and label
                        break
        
        return {
            'query_text': query,
            'label_text': label,
            'query_image': query_image,
            'label_image': label_image
        }


# ------------------------------
# Data Collator
# ------------------------------
def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for DataLoader."""
    return {
        'query_text': [item['query_text'] for item in batch],
        'label_text': [item['label_text'] for item in batch],
        'query_image': [item['query_image'] for item in batch],
        'label_image': [item['label_image'] for item in batch]
    }


# ------------------------------
# Helper Functions
# ------------------------------
def try_unwrap_peft(model):
    """Try to unwrap PEFT wrapper to get base model"""
    from peft import PeftModel
    if isinstance(model, PeftModel):
        return model.get_base_model()
    return model


def enable_gradient_checkpointing(model, _seen=None):
    """Enable gradient checkpointing for transformer model to save memory"""
    if _seen is None:
        _seen = set()
    
    unwrapped = try_unwrap_peft(model)
    
    uid = id(unwrapped)
    if uid in _seen:
        return
    _seen.add(uid)
    
    # Skip LoRA leaf modules
    if "lora" in unwrapped.__class__.__name__.lower():
        return
    
    # Disable KV cache
    if hasattr(unwrapped, "config"):
        try:
            unwrapped.config.use_cache = False
        except Exception:
            pass
    
    # Enable checkpointing
    if hasattr(unwrapped, "gradient_checkpointing_enable"):
        try:
            unwrapped.gradient_checkpointing_enable()
            print(f"🔥 gradient_checkpointing_enable() applied on {unwrapped.__class__.__name__}")
        except Exception as e:
            print(f"⚠ Failed to apply gradient_checkpointing_enable() on {type(unwrapped).__name__}: {e}")
    
    if hasattr(unwrapped, "enable_input_require_grads"):
        try:
            unwrapped.enable_input_require_grads()
            print(f"🔥 enable_input_require_grads() applied on {unwrapped.__class__.__name__}")
        except Exception as e:
            print(f"⚠ Failed to apply enable_input_require_grads() on {type(unwrapped).__name__}: {e}")
    
    # Recurse into submodules
    for name in ["model", "transformer", "language_model", "vision_model", "vision_tower", "encoder"]:
        if hasattr(unwrapped, name):
            sub = getattr(unwrapped, name)
            enable_gradient_checkpointing(sub, _seen=_seen)


def evaluate(model, val_loader, device, is_distributed=False):
    """Evaluation function"""
    model_to_eval = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    model_to_eval.eval()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()
    
    all_losses = []
    batch_count = 0

    with torch.no_grad():
        for batch in val_loader:
            out = model_to_eval(
                query_texts=batch['query_text'],
                label_texts=batch['label_text'],
                query_images=batch['query_image'],
                label_images=batch['label_image']
            )
            loss_tensor = out["loss"] if isinstance(out, dict) else out

            all_losses.append(loss_tensor.detach().cpu())
            batch_count += 1

    if all_losses:
        local_losses_tensor = torch.stack(all_losses)
        local_sum_loss = local_losses_tensor.sum().to(device)
        local_batch_count = torch.tensor(float(batch_count), device=device)
    else:
        local_sum_loss = torch.tensor(0.0, device=device)
        local_batch_count = torch.tensor(0.0, device=device)

    if is_distributed:
        dist.all_reduce(local_sum_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_batch_count, op=dist.ReduceOp.SUM)
        if local_batch_count.item() > 0:
            mean_loss = float(local_sum_loss.item() / local_batch_count.item())
        else:
            mean_loss = 0.0
    else:
        if batch_count > 0:
            mean_loss = float(local_sum_loss.item() / batch_count)
        else:
            mean_loss = 0.0

    model_to_eval.train()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()
    
    return mean_loss


def get_model_parameters_for_optimizer(model, grouped=False):
    """
    Get parameters for optimizer, handling DDP/DataParallel wrapper and MLP.
    
    Args:
        model: The model (may be wrapped in DDP)
        grouped: If True, return grouped parameters for different learning rates
        
    Returns:
        If grouped=True: List of parameter groups [{"params": lora_params, ...}, {"params": mlp_params, ...}]
        If grouped=False: List of all parameters
    """
    if isinstance(model, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
        model = model.module
    
    if grouped:
        # Return grouped parameters for different learning rates
        param_groups = []
        
        # Get LoRA parameters from embedder.model
        if hasattr(model, 'embedder') and hasattr(model.embedder, 'model'):
            embedder_params = [p for p in model.embedder.model.parameters() if p.requires_grad]
            if len(embedder_params) > 0:
                param_groups.append({"params": embedder_params})
        
        # Get MLP parameters
        if hasattr(model, 'query_projection'):
            mlp_params = [p for p in model.query_projection.parameters() if p.requires_grad]
            if len(mlp_params) > 0:
                param_groups.append({"params": mlp_params})
        
        # Fallback: if no grouped params found, return all params as single group
        if len(param_groups) == 0:
            all_params = [p for p in model.parameters() if p.requires_grad]
            if len(all_params) > 0:
                param_groups.append({"params": all_params})
        
        return param_groups
    else:
        # Collect all trainable parameters (original behavior)
        params = []
        
        # Get LoRA parameters from embedder.model
        if hasattr(model, 'embedder') and hasattr(model.embedder, 'model'):
            embedder_params = [p for p in model.embedder.model.parameters() if p.requires_grad]
            params.extend(embedder_params)
        
        # Get MLP parameters
        if hasattr(model, 'query_projection'):
            mlp_params = [p for p in model.query_projection.parameters() if p.requires_grad]
            params.extend(mlp_params)
        
        # Fallback: try to get parameters from the model directly
        if len(params) == 0:
            params = [p for p in model.parameters() if p.requires_grad]
        
        return params


def clip_grad_norm(model, max_norm=1.0):
    """Clip gradient norm, handling DDP/DataParallel wrapper"""
    if isinstance(model, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
        torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=max_norm)
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)


def set_seed(seed: int, deterministic: bool = True):
    """Set global random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_model_safe(model_obj, out_dir):
    """Save model, ensuring LoRA adapter and MLP are saved"""
    os.makedirs(out_dir, exist_ok=True)
    
    # Get actual model (handle DDP wrapper)
    actual_model = model_obj.module if hasattr(model_obj, 'module') else model_obj
    
    # Save LoRA adapter
    if hasattr(actual_model, 'embedder') and hasattr(actual_model.embedder, 'model'):
        peft_model = actual_model.embedder.model
        if isinstance(peft_model, PeftModel):
            peft_model.save_pretrained(out_dir)
            print(f"💾 LoRA adapter saved to: {out_dir}")
        else:
            # If not wrapped in PeftModel, try to save state dict
            torch.save(actual_model.state_dict(), os.path.join(out_dir, "pytorch_model.bin"))
            print(f"💾 Model state dict saved to: {out_dir}")
    
    # Save MLP projection head
    if hasattr(actual_model, 'query_projection'):
        mlp_path = os.path.join(out_dir, "query_projection.pt")
        torch.save(actual_model.query_projection.state_dict(), mlp_path)
        print(f"💾 MLP projection head saved to: {mlp_path}")
    
    # Save config
    config_path = os.path.join(out_dir, "config.json")
    config = {
        'model_path': actual_model.embedder.model.config.name_or_path if hasattr(actual_model.embedder.model.config, 'name_or_path') else None,
        'use_image': actual_model.use_image,
        'temperature': actual_model.temperature,
        'mlp_input_dim': actual_model.query_projection.input_dim if hasattr(actual_model, 'query_projection') else None,
        'mlp_hidden_dim': actual_model.query_projection.hidden_dim if hasattr(actual_model, 'query_projection') else None,
        'mlp_output_dim': actual_model.query_projection.output_dim if hasattr(actual_model, 'query_projection') else None,
        'mlp_dropout': actual_model.query_projection.dropout.p if hasattr(actual_model, 'query_projection') and hasattr(actual_model.query_projection, 'dropout') else None,
        'neg_weights': actual_model.loss_fn.neg_weights if hasattr(actual_model, 'loss_fn') else False,
    }
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)


# ------------------------------
# Train Loop
# ------------------------------
def train_loop(
    model_path: str,
    train_json_path: str,
    val_json_path: str,
    output_dir: str,
    use_image: bool = False,
    image_dir: Optional[str] = None,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: Optional[List[str]] = None,
    temperature: float = 0.07,
    mlp_input_dim: int = 2048,
    mlp_hidden_dim: int = 2048,
    mlp_output_dim: int = 2048,
    mlp_dropout: float = 0.1,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    num_train_epochs: int = 3,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    eval_steps: Optional[int] = None,
    save_steps: Optional[int] = None,
    use_wandb: bool = False,
    wandb_project: str = 'qwen3vl_contrastive_lora_mlp',
    wandb_run_name: Optional[str] = None,
    wandb_mode: str = 'offline',
    use_ddp: bool = False,
    ddp_backend: str = 'nccl',
    find_unused_parameters: bool = False,
    show_progress_bar: bool = False,
    gradient_checkpointing: bool = True,
    use_grouped_lr: bool = False,
    lora_lr: float = 1e-5,
    mlp_lr: float = 3e-5,
    neg_weights: bool = False
):
    # DDP setup - automatically detect multi-GPU environment
    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank_env = int(os.environ.get("LOCAL_RANK", -1))
    rank_env = int(os.environ.get("RANK", -1))
    
    # Auto-detect multi-GPU: check CUDA_VISIBLE_DEVICES or torch.cuda.device_count()
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    
    # If WORLD_SIZE is set (e.g., by torchrun), use DDP
    # Otherwise, if multiple GPUs are available and LOCAL_RANK is set, use DDP
    auto_ddp = (world_size_env > 1) or (num_gpus > 1 and (local_rank_env >= 0 or rank_env >= 0))
    
    use_ddp = use_ddp or auto_ddp
    dist_initialized = False
    rank = 0
    local_rank = local_rank_env if local_rank_env >= 0 else (rank_env if rank_env >= 0 else 0)

    if use_ddp:
        os.environ.setdefault('TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC', '600')
        os.environ.setdefault('NCCL_ASYNC_ERROR_HANDLING', '1')
        os.environ.setdefault('NCCL_DEBUG', 'INFO')
        
        if torch.cuda.is_available():
            try:
                torch.cuda.set_device(local_rank)
            except Exception:
                pass
        
        # Initialize process group if not already initialized
        if not dist.is_initialized():
            # Set default environment variables if not set
            if 'MASTER_ADDR' not in os.environ:
                os.environ['MASTER_ADDR'] = 'localhost'
            if 'MASTER_PORT' not in os.environ:
                os.environ['MASTER_PORT'] = '12355'
            
            # Determine world_size and rank
            if world_size_env > 1:
                # Use environment variables (set by torchrun)
                world_size = world_size_env
                rank = rank_env if rank_env >= 0 else local_rank
            elif num_gpus > 1:
                # Multiple GPUs available, use them
                world_size = num_gpus
                rank = local_rank if local_rank >= 0 else 0
            else:
                # Single GPU, skip DDP
                use_ddp = False
                dist_initialized = False
                world_size = 1
                rank = 0
            
            if use_ddp:
                try:
                    dist.init_process_group(
                        backend=ddp_backend,
                        init_method='env://',
                        world_size=world_size,
                        rank=rank
                    )
                    dist_initialized = True
                    rank = dist.get_rank()
                    local_rank = dist.get_rank()  # Update local_rank
                except Exception as e:
                    if dist.is_available() and dist.is_initialized():
                        dist_initialized = True
                        rank = dist.get_rank()
                        local_rank = dist.get_rank()
                        if rank == 0:
                            print(f"⚠️  Warning: dist.process_group already initialized: {e}")
                    else:
                        print(f"⚠️  Warning: Failed to initialize DDP: {e}")
                        print("   Falling back to single GPU mode")
                        use_ddp = False
                        dist_initialized = False
        else:
            dist_initialized = True
            rank = dist.get_rank()
            local_rank = dist.get_rank()
            if rank == 0:
                print("⚠️  Warning: dist.process_group already initialized, using existing group")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    is_main_process = (rank == 0)

    # Set random seed
    set_seed(seed, deterministic=True)
    if is_main_process:
        print(f"🌱 Random seed set to: {seed}")

    if is_main_process:
        print(f"Using device: {device} | world_size: {dist.get_world_size() if dist_initialized else 1} | local_rank: {local_rank}")

    # Load model
    if is_main_process:
        print("Loading Qwen3-VL-Embedding model with LoRA and MLP...")
        if neg_weights:
            print("⚠️  Negative weighting enabled: Similar negatives will be weighted more heavily")
    
    model = Qwen3VLEmbeddingModelWithLoRAAndMLP(
        model_path=model_path,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_target_modules=lora_target_modules,
        use_image=use_image,
        temperature=temperature,
        mlp_input_dim=mlp_input_dim,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_output_dim=mlp_output_dim,
        mlp_dropout=mlp_dropout,
        neg_weights=neg_weights
    )
    
    # Print trainable parameters info
    if is_main_process:
        # Get the actual model (handle wrapper)
        model_to_check = model.module if hasattr(model, 'module') else model
        
        # Try to use PEFT's print_trainable_parameters if available
        peft_model = None
        if hasattr(model_to_check, 'embedder') and hasattr(model_to_check.embedder, 'model'):
            peft_model = model_to_check.embedder.model
            if isinstance(peft_model, PeftModel):
                print("\n" + "="*60)
                print("📊 Trainable Parameters (LoRA from PEFT):")
                print("="*60)
                peft_model.print_trainable_parameters()
                print("="*60 + "\n")
        
        # Calculate MLP parameters
        mlp_params = 0
        if hasattr(model_to_check, 'query_projection'):
            mlp_params = sum(p.numel() for p in model_to_check.query_projection.parameters())
            mlp_trainable = sum(p.numel() for p in model_to_check.query_projection.parameters() if p.requires_grad)
            print(f"\n📊 MLP Projection Head Parameters:")
            print(f"  Total parameters: {mlp_params:,}")
            print(f"  Trainable parameters: {mlp_trainable:,}")
        
        # Also print manual calculation for comparison
        # Access parameters from the actual model (embedder.model), not the wrapper
        if hasattr(model_to_check, 'embedder') and hasattr(model_to_check.embedder, 'model'):
            actual_model = model_to_check.embedder.model
            total_params = sum(p.numel() for p in actual_model.parameters())
            trainable_params = sum(p.numel() for p in actual_model.parameters() if p.requires_grad)
        else:
            # Fallback to wrapper parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Add MLP parameters
        if hasattr(model_to_check, 'query_projection'):
            total_params += mlp_params
            trainable_params += mlp_trainable
        
        print(f"\n📊 Model Parameters (Manual Calculation):")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Frozen parameters: {total_params - trainable_params:,}")
        if total_params > 0:
            print(f"  Trainable ratio: {100 * trainable_params / total_params:.2f}%")
        else:
            print(f"  Trainable ratio: N/A (total_params is 0)")
        
        # Print which modules have trainable parameters
        if trainable_params > 0:
            print(f"\n📋 Trainable Parameter Details:")
            # Access named_parameters from the actual model
            if hasattr(model_to_check, 'embedder') and hasattr(model_to_check.embedder, 'model'):
                actual_model = model_to_check.embedder.model
                trainable_params_dict = {name: param for name, param in actual_model.named_parameters() if param.requires_grad}
            else:
                trainable_params_dict = {name: param for name, param in model.named_parameters() if param.requires_grad}
            
            # Add MLP parameters
            if hasattr(model_to_check, 'query_projection'):
                mlp_params_dict = {f"query_projection.{name}": param for name, param in model_to_check.query_projection.named_parameters() if param.requires_grad}
                trainable_params_dict.update(mlp_params_dict)
            
            # Get target modules from PEFT config if available
            target_modules_list = lora_target_modules or []
            if peft_model is not None and isinstance(peft_model, PeftModel):
                try:
                    peft_config = peft_model.peft_config
                    if peft_config:
                        config_values = list(peft_config.values())
                        if config_values and hasattr(config_values[0], 'target_modules'):
                            target_modules_list = config_values[0].target_modules
                except Exception:
                    pass
            
            trainable_modules = {}
            for name, param in trainable_params_dict.items():
                # Extract module path
                parts = name.split('.')
                module_key = None
                if 'query_projection' in name:
                    module_key = '.'.join(parts[:2])  # e.g., "query_projection.fc1"
                else:
                    for i, part in enumerate(parts):
                        if 'lora' in part.lower() or any(tm in part for tm in target_modules_list):
                            module_key = '.'.join(parts[max(0, i-2):i+1])
                            break
                    if module_key is None:
                        module_key = '.'.join(parts[-2:]) if len(parts) >= 2 else parts[-1]
                
                if module_key not in trainable_modules:
                    trainable_modules[module_key] = []
                trainable_modules[module_key].append((name, param))
            
            for module_name, param_list in sorted(trainable_modules.items()):
                param_count = sum(p.numel() for _, p in param_list)
                print(f"  {module_name}: {param_count:,} parameters")
                if len(param_list) <= 10:
                    for pname, p in param_list[:10]:
                        print(f"    - {pname}: {p.shape} ({p.numel():,} params)")
                else:
                    print(f"    ... ({len(param_list)} parameter groups)")
        print()

    # Enable gradient checkpointing to save memory
    if gradient_checkpointing:
        if is_main_process:
            print("\n============================")
            print("🔥 Enabling gradient checkpointing to save memory...")
            print("============================\n")
        # Enable gradient checkpointing on the underlying model
        if hasattr(model, 'embedder') and hasattr(model.embedder, 'model'):
            enable_gradient_checkpointing(model.embedder.model)
        else:
            enable_gradient_checkpointing(model)
        if is_main_process:
            print("\n============================")
            print("✅ Gradient checkpointing enabled")
            print("============================\n")

    model = model.to(device)

    # Check if model has trainable parameters before DDP wrapping
    trainable_param_count = sum(p.numel() for p in get_model_parameters_for_optimizer(model))
    
    if is_main_process:
        print(f"🔍 Checking trainable parameters before DDP: {trainable_param_count:,}")
    
    if dist_initialized:
        if trainable_param_count == 0:
            if is_main_process:
                print("❌ Error: Model has no trainable parameters. Cannot use DDP.")
            raise RuntimeError("Model has no trainable parameters. Cannot use DistributedDataParallel.")
        
        # Proceed with DDP wrapping
        # DDP will recursively find parameters even if model.parameters() returns empty initially
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=find_unused_parameters
        )
        
        dist.barrier()
        if is_main_process:
            print("✅ All processes synchronized after DDP initialization")
            print(f"   Using {dist.get_world_size()} GPUs for training")

    if is_main_process:
        print(model)

    # Load datasets
    if is_main_process:
        print("Loading training dataset...")
        print(f"Using images in training: {use_image}")
    
    train_dataset = ContrastiveDataset(
        json_path=train_json_path,
        use_image=use_image,
        image_dir=image_dir
    )

    val_dataset = None
    if val_json_path:
        if is_main_process:
            print("Loading validation dataset...")
        val_dataset = ContrastiveDataset(
            json_path=val_json_path,
            use_image=use_image,
            image_dir=image_dir
        )

    # DataLoader
    if dist_initialized:
        num_workers = 0
        pin_memory = False
        if is_main_process:
            print("⚠️  DDP mode detected: Using num_workers=0 to avoid NCCL deadlocks")
    else:
        num_workers = 4
        pin_memory = True
    
    train_sampler = DistributedSampler(train_dataset) if dist_initialized else None
    drop_last = dist_initialized
    train_loader = DataLoader(
        train_dataset,
        batch_size=per_device_train_batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
        drop_last=drop_last
    )
    
    val_loader = None
    if val_dataset is not None:
        val_sampler = DistributedSampler(val_dataset, shuffle=False) if dist_initialized else None
        val_loader = DataLoader(
            val_dataset,
            batch_size=per_device_eval_batch_size,
            sampler=val_sampler,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=False,
            drop_last=drop_last
        )

    # Optimizer
    if use_grouped_lr:
        # Use grouped learning rates for LoRA and MLP
        param_groups = get_model_parameters_for_optimizer(model, grouped=True)
        
        # Assign learning rates to parameter groups
        # First group: LoRA parameters (embedder.model)
        # Second group: MLP parameters (query_projection)
        if len(param_groups) >= 2:
            param_groups[0]["lr"] = lora_lr
            param_groups[0]["weight_decay"] = weight_decay
            param_groups[1]["lr"] = mlp_lr
            param_groups[1]["weight_decay"] = weight_decay
        elif len(param_groups) == 1:
            # Fallback: if only one group found, use lora_lr
            param_groups[0]["lr"] = lora_lr
            param_groups[0]["weight_decay"] = weight_decay
        
        optimizer = torch.optim.AdamW(param_groups)
        
        if is_main_process:
            print(f"📊 Using grouped learning rates:")
            for i, group in enumerate(param_groups):
                param_count = sum(p.numel() for p in group["params"])
                lr = group.get("lr", "N/A")
                print(f"  - Group {i+1}: {param_count:,} parameters, lr={lr}")
    else:
        # Use unified learning rate
        optimizer = torch.optim.AdamW(
            get_model_parameters_for_optimizer(model, grouped=False),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        if is_main_process:
            print(f"📊 Using unified learning rate: {learning_rate}")

    # Calculate training steps
    num_batches_per_epoch = len(train_loader)
    num_update_steps_per_epoch = num_batches_per_epoch // gradient_accumulation_steps
    total_steps = int(num_train_epochs) * num_update_steps_per_epoch
    warmup_steps = int(total_steps * warmup_ratio)

    if is_main_process:
        print(f"📊 Training config:")
        print(f"  - Batches per epoch (per device): {num_batches_per_epoch}")
        print(f"  - Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"  - Update steps per epoch: {num_update_steps_per_epoch}")
        print(f"  - Total epochs: {int(num_train_epochs)}")
        print(f"  - Total update steps: {total_steps}")
        print(f"  - Warmup steps: {warmup_steps}")
        print(f"  - Distributed: {dist_initialized}")
        print(f"  - World size: {dist.get_world_size() if dist_initialized else 1}")
        print(f"  - Negative weights: {neg_weights}")

    # Learning rate scheduler
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Initialize tracking variables
    global_step = 0
    best_loss = float('inf')
    best_eval_loss = float('inf')
    saved_checkpoints = []  # Track saved checkpoints for rotation
    max_checkpoints = 3  # Maximum number of checkpoints to keep

    # Initialize wandb (main process only)
    # Default to offline mode to avoid connection issues
    if is_main_process and use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            mode=wandb_mode if wandb_mode else 'offline',  # Default to offline
            config={
                'model_path': model_path,
                'train_json_path': train_json_path,
                'val_json_path': val_json_path,
                'use_image': use_image,
                'lora_r': lora_r,
                'lora_alpha': lora_alpha,
                'lora_dropout': lora_dropout,
                'mlp_input_dim': mlp_input_dim,
                'mlp_hidden_dim': mlp_hidden_dim,
                'mlp_output_dim': mlp_output_dim,
                'mlp_dropout': mlp_dropout,
                'temperature': temperature,
                'neg_weights': neg_weights,
                'per_device_train_batch_size': per_device_train_batch_size,
                'gradient_accumulation_steps': gradient_accumulation_steps,
                'num_train_epochs': num_train_epochs,
                'learning_rate': learning_rate,
                'use_grouped_lr': use_grouped_lr,
                'lora_lr': lora_lr if use_grouped_lr else None,
                'mlp_lr': mlp_lr if use_grouped_lr else None,
                'weight_decay': weight_decay,
                'warmup_ratio': warmup_ratio,
            }
        )

    # Training loop
    for epoch in range(int(num_train_epochs)):
        if epoch > 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            torch.cuda.empty_cache()
            gc.collect()

        model.train()
        epoch_losses = []
        optimizer.zero_grad()

        if dist_initialized:
            try:
                train_loader.sampler.set_epoch(epoch)
            except Exception:
                pass

        iterator = enumerate(train_loader)
        if is_main_process and show_progress_bar:
            iterator = enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}"))

        for batch_idx, batch in iterator:
            # Forward
            out = model(
                query_texts=batch['query_text'],
                label_texts=batch['label_text'],
                query_images=batch['query_image'],
                label_images=batch['label_image']
            )
            loss_tensor = out["loss"] if isinstance(out, dict) else out
            assert isinstance(loss_tensor, torch.Tensor), f"Expected Tensor, got {type(loss_tensor)}"

            original_loss = loss_tensor.detach().item()
            loss = loss_tensor / gradient_accumulation_steps
            loss.backward()

            epoch_losses.append(original_loss)

            # Gradient accumulation
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                clip_grad_norm(model, max_norm=max_grad_norm)

                if dist_initialized:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dist.barrier()

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1

                accumulated_batch_losses = epoch_losses[-gradient_accumulation_steps:]
                accumulated_loss_avg = float(np.mean(accumulated_batch_losses))
                
                if dist_initialized:
                    accumulated_loss_tensor = torch.tensor(accumulated_loss_avg, dtype=torch.float32, device=device)
                    dist.all_reduce(accumulated_loss_tensor, op=dist.ReduceOp.SUM)
                    world_size = dist.get_world_size()
                    accumulated_loss_avg = float(accumulated_loss_tensor.item() / world_size)
                    
                    original_loss_tensor = torch.tensor(original_loss, dtype=torch.float32, device=device)
                    dist.all_reduce(original_loss_tensor, op=dist.ReduceOp.SUM)
                    original_loss = float(original_loss_tensor.item() / world_size)

                current_lrs = scheduler.get_last_lr()
                if is_main_process and use_wandb:
                    log_dict = {
                        "train/loss_step": accumulated_loss_avg,
                        "train/loss_batch": original_loss,
                        "epoch": epoch + 1,
                        "global_step": global_step
                    }
                    if use_grouped_lr and len(current_lrs) >= 2:
                        log_dict["lr/lora"] = current_lrs[0]
                        log_dict["lr/mlp"] = current_lrs[1]
                        log_dict["lr"] = current_lrs[0]  # Also log first LR for compatibility
                    else:
                        log_dict["lr"] = current_lrs[0]
                    wandb.log(log_dict, step=global_step)
                if is_main_process and global_step % 100 == 0:
                    if use_grouped_lr and len(current_lrs) >= 2:
                        print(f"[Step {global_step}] Epoch {epoch+1}/{int(num_train_epochs)} | AccumLoss: {accumulated_loss_avg:.4f} | LoRA LR: {current_lrs[0]:.2e} | MLP LR: {current_lrs[1]:.2e}")
                    else:
                        print(f"[Step {global_step}] Epoch {epoch+1}/{int(num_train_epochs)} | AccumLoss: {accumulated_loss_avg:.4f} | LR: {current_lrs[0]:.2e}")

                # Periodic evaluation
                if eval_steps is not None and eval_steps > 0 and val_loader is not None:
                    if global_step % int(eval_steps) == 0:
                        val_loss = evaluate(model, val_loader, device, is_distributed=dist_initialized)
                        if is_main_process and use_wandb:
                            wandb.log({"eval/loss": val_loss}, step=global_step)
                        if is_main_process:
                            print(f"[Eval Step {global_step}] Validation Loss: {val_loss:.4f}")

                        if is_main_process and val_loss < best_eval_loss:
                            best_eval_loss = val_loss
                            best_dir_eval = os.path.join(output_dir, "best_model_eval")
                            save_model_safe(model.module if hasattr(model, 'module') else model, best_dir_eval)
                            print(f"🏆 New best eval model saved at step {global_step} (val_loss: {best_eval_loss:.4f})")
                
                # Periodic checkpoint saving (by steps)
                if save_steps is not None and save_steps > 0:
                    if global_step % int(save_steps) == 0:
                        if is_main_process:
                            save_dir = os.path.join(output_dir, f"checkpoint-step{global_step}")
                            save_model_safe(model.module if hasattr(model, 'module') else model, save_dir)
                            saved_checkpoints.append(save_dir)
                            print(f"💾 Checkpoint saved to: {save_dir}")
                            
                            # Remove oldest checkpoint if exceeding max_checkpoints
                            if len(saved_checkpoints) > max_checkpoints:
                                oldest_checkpoint = saved_checkpoints.pop(0)
                                if os.path.exists(oldest_checkpoint):
                                    try:
                                        shutil.rmtree(oldest_checkpoint)
                                        print(f"🗑️  Removed oldest checkpoint: {oldest_checkpoint} (keeping max {max_checkpoints} checkpoints)")
                                    except Exception as e:
                                        print(f"⚠️  Failed to remove checkpoint {oldest_checkpoint}: {e}")

        # End of epoch
        avg_epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

        if dist_initialized:
            loss_tensor = torch.tensor(avg_epoch_loss, dtype=torch.float32, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            world_size = dist.get_world_size()
            avg_epoch_loss = float(loss_tensor.item() / world_size)

        if is_main_process and use_wandb:
            wandb.log({"train/epoch_loss": avg_epoch_loss, "epoch": epoch + 1}, step=global_step)
        if is_main_process:
            print(f"📊 Epoch {epoch+1} Avg Loss: {avg_epoch_loss:.4f}")
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"⏱️  Epoch {epoch+1} finished at: {now}")
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()

        # Evaluate at end of epoch
        if val_loader is not None:
            val_loss_epoch = evaluate(model, val_loader, device, is_distributed=dist_initialized)
            if is_main_process and use_wandb:
                wandb.log({"eval/epoch_loss": val_loss_epoch, "epoch": epoch + 1}, step=global_step)
            if is_main_process:
                print(f"📊 Epoch {epoch+1} Validation Loss: {val_loss_epoch:.4f}")
            
            # Save best validation model at end of epoch
            if is_main_process and val_loss_epoch < best_eval_loss:
                best_eval_loss = val_loss_epoch
                if use_wandb:
                    wandb.run.summary["best_eval_loss"] = best_eval_loss
                best_dir_eval = os.path.join(output_dir, "best_model_eval")
                save_model_safe(model.module if hasattr(model, 'module') else model, best_dir_eval)
                print(f"🏆 New best validation model saved at epoch {epoch+1} (val_loss: {best_eval_loss:.4f})")
            
            torch.cuda.empty_cache()
            gc.collect()

        # Save checkpoint at end of epoch (if save_steps is None, only save at final epoch)
        if save_steps is None:
            if is_main_process and (epoch + 1) == int(num_train_epochs):
                save_dir = os.path.join(output_dir, f"checkpoint-epoch{epoch+1}")
                save_model_safe(model.module if hasattr(model, 'module') else model, save_dir)
                saved_checkpoints.append(save_dir)
                print(f"💾 Final checkpoint saved to: {save_dir}")
                
                # Remove oldest checkpoint if exceeding max_checkpoints
                if len(saved_checkpoints) > max_checkpoints:
                    oldest_checkpoint = saved_checkpoints.pop(0)
                    if os.path.exists(oldest_checkpoint):
                        try:
                            shutil.rmtree(oldest_checkpoint)
                            print(f"🗑️  Removed oldest checkpoint: {oldest_checkpoint} (keeping max {max_checkpoints} checkpoints)")
                        except Exception as e:
                            print(f"⚠️  Failed to remove checkpoint {oldest_checkpoint}: {e}")

        # Save best model (by train loss)
        if is_main_process and avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            if use_wandb:
                wandb.run.summary["best_train_loss"] = best_loss
            best_dir = os.path.join(output_dir, "best_model")
            save_model_safe(model.module if hasattr(model, 'module') else model, best_dir)
            print(f"🏆 Best model saved — loss: {best_loss:.6f} — {best_dir}")

    # Wait for all processes to complete
    if dist_initialized:
        try:
            dist.barrier()
            if is_main_process:
                print("✅ All processes completed, starting cleanup...")
        except Exception as e:
            if is_main_process:
                print(f"⚠️  Warning: dist.barrier() failed: {e}")

    # Final save
    if is_main_process:
        final_dir = os.path.join(output_dir, "final")
        save_model_safe(model.module if hasattr(model, 'module') else model, final_dir)
        if use_wandb:
            wandb.finish()

        print(f"\n{'='*60}")
        print("✅ Training Complete!")
        print(f"{'='*60}")
        print(f"📁 Final model saved to: {final_dir}")
        print(f"🏆 Best train model saved to: {os.path.join(output_dir, 'best_model')}")
        print(f"🎯 Best train loss: {best_loss:.6f}")
        if val_loader is not None:
            print(f"🏆 Best validation model saved to: {os.path.join(output_dir, 'best_model_eval')}")
            print(f"🎯 Best validation loss: {best_eval_loss:.6f}")

    # Cleanup
    if dist_initialized:
        try:
            dist.destroy_process_group()
            if is_main_process:
                print("✅ Distributed process group destroyed successfully")
        except Exception as e:
            if is_main_process:
                print(f"⚠️  Warning: Failed to destroy process group: {e}")


# ------------------------------
# Main
# ------------------------------
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Qwen3-VL-Embedding with LoRA and MLP for contrastive learning with negative weighting")
    
    # Model arguments
    parser.add_argument("--model_path", type=str, 
                        default="/public/home/wangby2025/plusLab/ovsgg-stage3-qwen3VLemb/Qwen3-VL-Embedding-2B",
                        help="Path to Qwen3-VL-Embedding-2B model")
    
    # Data arguments
    parser.add_argument("--train_json_path", type=str,
                        default="/public/home/wangby2025/plusLab/data/vg/stage3/stage2_data/qwen3vl-30B/base_val_3000_pairs.json",
                        help="Path to training JSON file")
    parser.add_argument("--val_json_path", type=str,
                        default="/public/home/wangby2025/plusLab/data/vg/stage3/stage2_data/qwen3vl-30B/base_train_300_pairs.json",
                        help="Path to validation JSON file")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="Directory containing images (optional)")
    parser.add_argument("--use_image", action="store_true", default=False,
                        help="Whether to use images in training")
    
    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                        help="LoRA dropout")
    parser.add_argument("--lora_target_modules", type=str, default=None,
                        help="Comma-separated list of target modules for LoRA (e.g., 'q_proj,k_proj,v_proj,o_proj')")
    
    # MLP arguments
    parser.add_argument("--mlp_input_dim", type=int, default=2048,
                        help="MLP input dimension (should match embedding dimension)")
    parser.add_argument("--mlp_hidden_dim", type=int, default=2048,
                        help="MLP hidden dimension")
    parser.add_argument("--mlp_output_dim", type=int, default=2048,
                        help="MLP output dimension")
    parser.add_argument("--mlp_dropout", type=float, default=0.1,
                        help="MLP dropout rate")
    
    # Training arguments
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for saving models")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="Temperature parameter for InfoNCE loss")
    parser.add_argument("--neg_weights", action="store_true", default=True,
                        help="Enable negative weighting: weight negatives based on similarity to positive label")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4,
                        help="Training batch size per device")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4,
                        help="Evaluation batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Number of gradient accumulation steps")
    parser.add_argument("--num_train_epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate (used when --use_grouped_lr is False)")
    parser.add_argument("--use_grouped_lr", action="store_true", default=False,
                        help="Use different learning rates for LoRA and MLP parameters")
    parser.add_argument("--lora_lr", type=float, default=1e-5,
                        help="Learning rate for LoRA parameters (used when --use_grouped_lr is True)")
    parser.add_argument("--mlp_lr", type=float, default=3e-5,
                        help="Learning rate for MLP parameters (used when --use_grouped_lr is True)")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Maximum gradient norm")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--eval_steps", type=int, default=None,
                        help="Evaluate every N steps")
    parser.add_argument("--save_steps", type=int, default=None,
                        help="Save checkpoint every N training steps (keeps max 3 checkpoints, oldest will be deleted). If None, only saves at final epoch.")
    
    # Wandb arguments
    parser.add_argument("--use_wandb", action="store_true",
                        help="Use wandb for logging")
    parser.add_argument("--wandb_project", type=str, default="qwen3vl_contrastive_cot_lora_mlp_weighted",
                        help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Wandb run name")
    parser.add_argument("--wandb_mode", type=str, default="offline",
                        choices=["online", "offline", "disabled"],
                        help="Wandb mode")
    
    # DDP arguments
    parser.add_argument("--use_ddp", action="store_true",
                        help="Use distributed data parallel")
    parser.add_argument("--ddp_backend", type=str, default="nccl",
                        help="DDP backend")
    parser.add_argument("--find_unused_parameters", action="store_true",
                        help="Find unused parameters in DDP")
    
    # Other arguments
    parser.add_argument("--show_progress_bar", action="store_true",
                        help="Show progress bar during training")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True,
                        help="Enable gradient checkpointing to save memory (default: True)")
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false",
                        help="Disable gradient checkpointing")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Parse LoRA target modules
    lora_target_modules = None
    if args.lora_target_modules:
        lora_target_modules = [m.strip() for m in args.lora_target_modules.split(',')]
    
    train_loop(
        model_path=args.model_path,
        train_json_path=args.train_json_path,
        val_json_path=args.val_json_path,
        output_dir=args.output_dir,
        use_image=args.use_image,
        image_dir=args.image_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=lora_target_modules,
        temperature=args.temperature,
        mlp_input_dim=args.mlp_input_dim,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_output_dim=args.mlp_output_dim,
        mlp_dropout=args.mlp_dropout,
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
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_mode=args.wandb_mode,
        use_ddp=args.use_ddp,
        ddp_backend=args.ddp_backend,
        find_unused_parameters=args.find_unused_parameters,
        show_progress_bar=args.show_progress_bar,
        gradient_checkpointing=args.gradient_checkpointing,
        use_grouped_lr=args.use_grouped_lr,
        lora_lr=args.lora_lr,
        mlp_lr=args.mlp_lr,
        neg_weights=args.neg_weights
    )


if __name__ == "__main__":
    main()
