"""
Qwen3-VL model wrapper with REPA (Representation Alignment) loss for fair comparison.

This module implements a Qwen3-VL model that adds REPA loss to align final visual tokens
(post-merge, in LLM hidden space) with VGGT geometric features.

Key Design:
- Inherits from Qwen3VLForConditionalGeneration
- Adds REPA loss: L_total = L_lm + lambda_repa * L_repa
- L_repa: token-wise cosine distance between normalized visual and projected VGGT features
- No 3D position encoding or point cloud injection (for fair comparison)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List, Tuple, Union
from transformers import Qwen3VLForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast


class Qwen3VLForCaptioningWithREPA(Qwen3VLForConditionalGeneration):
    """
    Qwen3-VL model extended with REPA (Representation Alignment) loss.
    
    Architecture:
    - Base: Qwen3VLForConditionalGeneration (Qwen3-VL-4B-Instruct)
    - Addition: Linear projector to align VGGT features with visual features
    - Loss: L_total = L_lm + lambda_repa * L_repa
    
    Args:
        config: Qwen3VLConfig with additional parameters:
            - lambda_repa: Weight for REPA loss (default: 0.1)
            - vggt_dim: Dimension of VGGT features (default: 2048)
            - spatial_merge_size: Qwen3-VL spatial merge size (default: 2)
    """
    
    def __init__(self, config):
        super().__init__(config)
        
        # REPA configuration
        self.lambda_repa = getattr(config, 'lambda_repa', 0.1)
        self.vggt_dim = getattr(config, 'vggt_dim', 2048)
        self.spatial_merge_size = getattr(config.vision_config, 'spatial_merge_size', 2)
        
        # Get LLM hidden dimension from text_config (Qwen3-VL structure)
        if hasattr(config, 'text_config'):
            self.qwen_hidden_dim = config.text_config.hidden_size
        elif hasattr(config, 'hidden_size'):
            self.qwen_hidden_dim = config.hidden_size
        else:
            raise ValueError("Cannot find hidden_size in config or config.text_config")
        
        # Projector: VGGT features -> LLM hidden space
        self.vggt_projector = nn.Linear(self.vggt_dim, self.qwen_hidden_dim)
        
        # Initialize projector with small random weights
        nn.init.xavier_uniform_(self.vggt_projector.weight)
        nn.init.zeros_(self.vggt_projector.bias)
        
        print(f"[Qwen3VLWithREPA] Initialized with:")
        print(f"  lambda_repa: {self.lambda_repa}")
        print(f"  vggt_dim: {self.vggt_dim}")
        print(f"  qwen_hidden_dim: {self.qwen_hidden_dim}")
        print(f"  spatial_merge_size: {self.spatial_merge_size}")
    
    def get_visual_tokens_for_repa(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """
        Extract post-merge visual tokens for REPA alignment via the parent's API.

        Returns:
            visual_tokens: (total_visual_tokens, hidden_size)
        """
        all_embeds = []
        if pixel_values is not None:
            image_embeds, _ = super().get_image_features(pixel_values, image_grid_thw)
            all_embeds.append(torch.cat(image_embeds, dim=0))
        if pixel_values_videos is not None:
            video_embeds, _ = super().get_video_features(pixel_values_videos, video_grid_thw)
            all_embeds.append(torch.cat(video_embeds, dim=0))
        return torch.cat(all_embeds, dim=0) if all_embeds else None
    
    def interpolate_vggt_to_visual_grid(
        self,
        vggt_feat: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        batch_idx: int,
        num_images_in_batch: int
    ) -> torch.Tensor:
        """
        Interpolate VGGT features to match Qwen3-VL visual token grid.
        
        Reference: modeling_qwen_vggt_for_reference.py interpolation logic
        
        Args:
            vggt_feat: (num_images, h_vggt, w_vggt, vggt_dim)
                Raw VGGT features for this batch sample
            image_grid_thw: (num_total_images, 3)
                Grid dimensions [t, h, w] for ALL images in the batch
            batch_idx: Index in image_grid_thw where this batch sample starts
            num_images_in_batch: Number of images for this batch sample
        
        Returns:
            interpolated: (total_tokens_for_this_sample, vggt_dim)
                Flattened and interpolated VGGT features matching visual tokens
        """
        # Get spatial_merge_size from config
        spatial_merge_size = self.spatial_merge_size
        
        interpolated_list = []
        
        for i in range(num_images_in_batch):
            feat_i = vggt_feat[i]  # (h_vggt, w_vggt, vggt_dim)
            h_vggt, w_vggt, vggt_dim = feat_i.shape
            
            # Get target dimensions from image_grid_thw
            grid_idx = batch_idx + i
            t, h_pre_merge, w_pre_merge = image_grid_thw[grid_idx].tolist()
            
            # Calculate post-merge dimensions (Qwen3-VL applies spatial merge)
            target_h = h_pre_merge // spatial_merge_size
            target_w = w_pre_merge // spatial_merge_size
            
            # Reshape for interpolation: (1, vggt_dim, h_vggt, w_vggt)
            feat_for_interp = feat_i.permute(2, 0, 1).unsqueeze(0)
            
            # Interpolate using bilinear mode (following reference implementation)
            feat_interp = F.interpolate(
                feat_for_interp.float(),
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
            
            # Back to original dtype
            feat_interp = feat_interp.to(feat_i.dtype)
            
            # Flatten spatial dimensions: (1, vggt_dim, target_h, target_w) -> (target_h * target_w, vggt_dim)
            feat_flat = feat_interp.squeeze(0).permute(1, 2, 0).reshape(-1, vggt_dim)
            
            # Handle temporal dimension (replicate for video frames)
            if t > 1:
                feat_flat = feat_flat.repeat(t, 1)  # (t * target_h * target_w, vggt_dim)
            
            interpolated_list.append(feat_flat)
        
        # Concatenate all images for this batch sample
        return torch.cat(interpolated_list, dim=0)
    
    def compute_repa_loss(
        self,
        visual_tokens: torch.Tensor,
        vggt_features: List[torch.Tensor],
        image_grid_thw: torch.LongTensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute REPA loss: token-wise cosine distance between visual and VGGT features.
        
        Args:
            visual_tokens: (total_visual_tokens, hidden_size)
                Final visual tokens from Qwen3-VL (post-merge, LLM hidden space)
            vggt_features: List[Tensor]
                VGGT features for each batch sample
                Each tensor: (num_images, h_vggt, w_vggt, vggt_dim)
            image_grid_thw: (num_total_images, 3)
                Grid dimensions [t, h, w] for ALL images across the batch
        
        Returns:
            loss: Scalar REPA loss
            info: Dictionary with loss components for logging
        """
        if not vggt_features or all(f is None for f in vggt_features):
            # No VGGT features provided, return zero loss
            return torch.tensor(0.0, device=visual_tokens.device), {
                'repa_loss': 0.0,
                'num_aligned_tokens': 0
            }
        
        # Project VGGT features to LLM hidden space
        batch_size = len(vggt_features)
        projected_vggt_list = []
        visual_token_offset = 0
        grid_offset = 0
        
        for batch_idx in range(batch_size):
            vggt_feat = vggt_features[batch_idx]
            
            if vggt_feat is None or vggt_feat.numel() == 0:
                continue
            
            vggt_feat = vggt_feat.to(device=visual_tokens.device, dtype=visual_tokens.dtype)
            
            # vggt_feat shape: (num_images, h_vggt, w_vggt, vggt_dim)
            num_images = vggt_feat.shape[0]
            
            # Interpolate VGGT features to match visual token grid
            interpolated = self.interpolate_vggt_to_visual_grid(
                vggt_feat,
                image_grid_thw,
                grid_offset,
                num_images
            )  # (num_tokens_for_this_sample, vggt_dim)
            
            # Project to LLM hidden space
            projected = self.vggt_projector(interpolated)  # (num_tokens, hidden_size)
            
            projected_vggt_list.append(projected)
            
            # Update offsets
            visual_token_offset += interpolated.shape[0]
            grid_offset += num_images
        
        if not projected_vggt_list:
            return torch.tensor(0.0, device=visual_tokens.device), {
                'repa_loss': 0.0,
                'num_aligned_tokens': 0
            }
        
        # Concatenate all projected VGGT features
        projected_vggt = torch.cat(projected_vggt_list, dim=0)  # (total_tokens, hidden_size)
        
        # Ensure shapes match
        assert projected_vggt.shape[0] == visual_tokens.shape[0], (
            f"Shape mismatch: projected_vggt {projected_vggt.shape[0]} vs "
            f"visual_tokens {visual_tokens.shape[0]}"
        )
        
        # Normalize both features
        visual_norm = F.normalize(visual_tokens, p=2, dim=-1)
        vggt_norm = F.normalize(projected_vggt, p=2, dim=-1)
        
        # Compute cosine similarity (normalized dot product)
        cosine_sim = (visual_norm * vggt_norm).sum(dim=-1)  # (total_tokens,)
        
        # REPA loss: mean(1 - cosine_similarity)
        repa_loss = (1.0 - cosine_sim).mean()
        
        return repa_loss, {
            'repa_loss': repa_loss.item(),
            'num_aligned_tokens': visual_tokens.shape[0],
            'mean_cosine_sim': cosine_sim.mean().item()
        }
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        vggt_features: Optional[List[torch.Tensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """
        Forward pass with REPA loss.
        
        Additional Args:
            vggt_features: List[Tensor] (optional)
                VGGT features for each batch sample
                Each tensor: (num_images, h_vggt, w_vggt, vggt_dim)
                If None or empty, only LM loss is computed
        
        Returns:
            CausalLMOutputWithPast with:
                - loss: L_total = L_lm + lambda_repa * L_repa (if labels provided)
                - logits: Language model logits
                - Additional info in 'repa_info' attribute (if available)
        """
        # Call parent forward to get LM loss and outputs
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs
        )
        
        # If no labels, return outputs as-is (inference mode)
        if labels is None:
            return outputs
        
        # Compute REPA loss if VGGT features are provided
        repa_loss = torch.tensor(0.0, device=outputs.loss.device)
        repa_info = {'repa_loss': 0.0, 'num_aligned_tokens': 0}
        
        if vggt_features is not None and any(f is not None for f in vggt_features):
            if pixel_values is not None or pixel_values_videos is not None:
                visual_tokens = self.get_visual_tokens_for_repa(
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw
                )
                
                if visual_tokens is not None:
                    repa_loss, repa_info = self.compute_repa_loss(
                        visual_tokens,
                        vggt_features,
                        image_grid_thw if image_grid_thw is not None 
                        else video_grid_thw
                    )
        
        # Combine losses
        lm_loss = outputs.loss
        
        # Ensure repa_loss has gradient (even if zero)
        if not isinstance(repa_loss, torch.Tensor):
            repa_loss = torch.tensor(0.0, device=lm_loss.device, requires_grad=True)
        
        # Create new loss tensor that requires grad
        total_loss = lm_loss + self.lambda_repa * repa_loss
        
        # Ensure total_loss requires grad
        if not total_loss.requires_grad:
            # If lm_loss doesn't have grad, create trainable loss from repa only
            if repa_loss.requires_grad:
                total_loss = repa_loss * self.lambda_repa
                # Add lm_loss as constant (detached)
                total_loss = total_loss + lm_loss.detach()
        
        # Update outputs
        outputs.loss = total_loss
        
        # Store loss components for logging
        outputs.repa_info = {
            'lm_loss': lm_loss.item(),
            'repa_loss': repa_info['repa_loss'],
            'total_loss': total_loss.item(),
            'lambda_repa': self.lambda_repa,
            'num_aligned_tokens': repa_info.get('num_aligned_tokens', 0),
            'mean_cosine_sim': repa_info.get('mean_cosine_sim', 0.0)
        }
        
        return outputs
    
    def get_trainable_params(self) -> Dict[str, int]:
        """Get counts of trainable parameters by component."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        projector = sum(p.numel() for p in self.vggt_projector.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'vggt_projector': projector,
            'base_model': total - projector
        }
