"""
Enhanced Scan2Cap dataset loader for Qwen3-VL + REPA baseline.
Now supports VG-LLM-Data annotation format.

Supported annotation formats:
1. VG-LLM-Data format (with 'video' field for frame paths)
2. Standard Qwen3-VL conversation format  
3. Simple caption format

VG-LLM-Data format example:
{
  "id": "scene0000_00_12",
  "scene_id": "scene0000_00",
  "object_id": 12,
  "video": "scene0000_00/0.jpg scene0000_00/15.jpg ...",
  "conversations": [
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "..."}]},
    {"role": "assistant", "content": [{"type": "text", "text": "A wooden chair..."}]}
  ]
}
"""

import os
import json
import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple, Any
from torch.utils.data import Dataset
from transformers import AutoProcessor


class Scan2CapQwen3Dataset(Dataset):
    """
    Enhanced Dataset for Scan2Cap with Qwen3-VL + REPA.
    Supports VG-LLM-Data and other annotation formats.
    
    Args:
        annotation_file: Path to Scan2Cap annotation JSON
        posed_images_root: Root directory for posed images
        vggt_root: Root directory for VGGT features (optional)
        processor: Qwen3-VL processor
        max_frames: Maximum number of frames to sample per scene (default: 32)
        skip_missing_vggt: If True, skip samples without VGGT features
        video_data_root: Root for video/frame paths in annotation (default: scannet_frames_25k)
    """
    
    def __init__(
        self,
        annotation_file: str,
        posed_images_root: str,
        vggt_root: Optional[str] = None,
        processor: Optional[Any] = None,
        max_frames: int = 32,
        skip_missing_vggt: bool = False,
        video_data_root: str = "scannet_frames_25k"
    ):
        super().__init__()
        
        self.annotation_file = annotation_file
        self.posed_images_root = posed_images_root
        self.vggt_root = vggt_root
        self.processor = processor
        self.max_frames = max_frames
        self.skip_missing_vggt = skip_missing_vggt
        self.video_data_root = video_data_root
        
        # Load annotations
        print(f"Loading annotations from: {annotation_file}")
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)
        
        print(f"Loaded {len(self.annotations)} samples from {annotation_file}")
        
        # Detect annotation format
        if len(self.annotations) > 0:
            sample = self.annotations[0]
            if 'video' in sample:
                print("✓ Detected VG-LLM-Data format (with 'video' field)")
                self.format_type = 'vg-llm'
            elif 'conversations' in sample:
                print("✓ Detected standard conversation format")
                self.format_type = 'conversation'
            else:
                print("✓ Detected simple caption format")
                self.format_type = 'simple'
        
        # Filter samples if needed
        if skip_missing_vggt and vggt_root is not None:
            original_count = len(self.annotations)
            self.annotations = [
                ann for ann in self.annotations
                if self._vggt_exists(ann)
            ]
            print(f"Filtered to {len(self.annotations)} samples with VGGT features "
                  f"(removed {original_count - len(self.annotations)})")
        
        # Validate directories
        if not os.path.exists(posed_images_root):
            raise ValueError(f"posed_images_root does not exist: {posed_images_root}")
        
        if vggt_root is not None and not os.path.exists(vggt_root):
            print(f"Warning: vggt_root does not exist: {vggt_root}")
            print("VGGT features will be None for all samples")
    
    def _vggt_exists(self, annotation: Dict) -> bool:
        """Check if VGGT features exist for this annotation."""
        if self.vggt_root is None:
            return False
        
        scene_id = annotation.get('scene_id')
        object_id = annotation.get('object_id')
        
        if scene_id is None or object_id is None:
            return False
        
        vggt_path = os.path.join(
            self.vggt_root,
            scene_id,
            str(object_id),
            'features.pt'
        )
        
        return os.path.exists(vggt_path)
    
    def _load_vggt_features(self, annotation: Dict) -> Optional[torch.Tensor]:
        """Load pre-extracted VGGT features."""
        if self.vggt_root is None:
            return None
        
        scene_id = annotation.get('scene_id')
        object_id = annotation.get('object_id')
        
        if scene_id is None or object_id is None:
            return None
        
        vggt_path = os.path.join(
            self.vggt_root,
            scene_id,
            str(object_id),
            'features.pt'
        )
        
        if not os.path.exists(vggt_path):
            if not self.skip_missing_vggt:
                print(f"Warning: VGGT features not found: {vggt_path}")
            return None
        
        try:
            features = torch.load(vggt_path, map_location='cpu')
            return features
        except Exception as e:
            print(f"Error loading VGGT features from {vggt_path}: {e}")
            return None
    
    def _load_images_from_video_field(self, video_field: str, scene_id: str) -> List[Image.Image]:
        """
        Load images from VG-LLM-Data 'video' field.
        
        VG-LLM-Data format: "scene0000_00/0.jpg scene0000_00/15.jpg ..."
        """
        # Split frame paths
        frame_paths = video_field.strip().split()
        
        images = []
        for frame_path in frame_paths[:self.max_frames]:
            # Frame path is relative to posed_images_root/video_data_root
            parts = frame_path.split('/')
            if len(parts) == 2:
                path_scene_id, frame_filename = parts
                frame_id = os.path.splitext(frame_filename)[0]
            else:
                print(f"Warning: Unexpected frame path format: {frame_path}")
                continue
            
            # Construct full path
            img_path = os.path.join(
                self.posed_images_root,
                self.video_data_root,
                path_scene_id,
                'color',
                f"{frame_id}.jpg"
            )
            
            if not os.path.exists(img_path):
                # Try alternative path without color subdirectory
                alt_img_path = os.path.join(
                    self.posed_images_root,
                    self.video_data_root,
                    path_scene_id,
                    f"{frame_id}.jpg"
                )
                if os.path.exists(alt_img_path):
                    img_path = alt_img_path
                else:
                    images.append(Image.new('RGB', (640, 480), color='black'))
                    continue
            
            try:
                img = Image.open(img_path).convert('RGB')
                images.append(img)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                images.append(Image.new('RGB', (640, 480), color='black'))
        
        return images
    
    def _load_posed_images(
        self,
        scene_id: str,
        frame_indices: Optional[List[int]] = None
    ) -> List[Image.Image]:
        """Load posed images for a scene (fallback method)."""
        scene_dir = os.path.join(
            self.posed_images_root,
            self.video_data_root,
            scene_id
        )
        
        color_dir = os.path.join(scene_dir, 'color')
        
        if not os.path.exists(color_dir):
            raise ValueError(f"Scene color directory not found: {color_dir}")
        
        available_frames = sorted([
            int(f.split('.')[0])
            for f in os.listdir(color_dir)
            if f.endswith('.jpg')
        ])
        
        if not available_frames:
            raise ValueError(f"No frames found in {color_dir}")
        
        if frame_indices is None:
            num_frames = min(self.max_frames, len(available_frames))
            step = len(available_frames) / num_frames
            frame_indices = [
                available_frames[int(i * step)]
                for i in range(num_frames)
            ]
        
        images = []
        for frame_idx in frame_indices:
            img_path = os.path.join(color_dir, f"{frame_idx}.jpg")
            
            if not os.path.exists(img_path):
                closest_idx = min(available_frames, key=lambda x: abs(x - frame_idx))
                img_path = os.path.join(color_dir, f"{closest_idx}.jpg")
            
            try:
                img = Image.open(img_path).convert('RGB')
                images.append(img)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                images.append(Image.new('RGB', (640, 480), color='black'))
        
        return images
    
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample."""
        annotation = self.annotations[idx]
        
        sample_id = annotation.get('id', idx)
        scene_id = annotation['scene_id']
        object_id = annotation.get('object_id')
        
        # Extract caption (support multiple formats)
        caption = None
        if 'conversations' in annotation:
            for conv in annotation['conversations']:
                if conv.get('role') == 'assistant' or conv.get('from') == 'gpt':
                    content = conv.get('content', conv.get('value'))
                    if isinstance(content, list):
                        for item in content:
                            if item.get('type') == 'text':
                                caption = item.get('text', '')
                                break
                    else:
                        caption = content
                    break
        elif 'caption' in annotation:
            caption = annotation['caption']
        else:
            caption = ""
        
        # Load images
        images = []
        try:
            if 'video' in annotation:
                # VG-LLM-Data format
                images = self._load_images_from_video_field(
                    annotation['video'],
                    scene_id
                )
            else:
                # Fallback
                frame_indices = annotation.get('frame_indices')
                images = self._load_posed_images(scene_id, frame_indices)
        except Exception as e:
            print(f"Error loading images for {scene_id}: {e}")
            images = [Image.new('RGB', (640, 480), color='black')]
        
        # Load VGGT features
        vggt_feat = self._load_vggt_features(annotation)
        
        return {
            'sample_id': sample_id,
            'scene_id': scene_id,
            'object_id': object_id,
            'images': images,
            'caption': caption,
            'vggt_feat': vggt_feat,
            'annotation': annotation
        }


def collate_fn_qwen3(batch: List[Dict], processor: AutoProcessor) -> Dict[str, Any]:
    """Collate function for Qwen3-VL batch processing."""
    sample_ids = [item['sample_id'] for item in batch]
    
    messages_batch = []
    images_batch = []
    captions_batch = []
    
    for item in batch:
        images = item['images']
        caption = item['caption']
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"} for _ in images
                ] + [{"type": "text", "text": "Describe this scene."}]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": caption}]
            }
        ]
        
        messages_batch.append(messages)
        images_batch.extend(images)
        captions_batch.append(caption)
    
    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in messages_batch
    ]
    
    inputs = processor(
        text=texts,
        images=images_batch if images_batch else None,
        padding=True,
        return_tensors="pt"
    )
    
    labels = inputs['input_ids'].clone()
    
    vggt_features = []
    for item in batch:
        vggt_feat = item['vggt_feat']
        if vggt_feat is not None:
            if vggt_feat.ndim == 3:
                vggt_feat = vggt_feat.unsqueeze(0)
            vggt_features.append(vggt_feat)
        else:
            vggt_features.append(None)
    
    output = {
        'input_ids': inputs['input_ids'],
        'attention_mask': inputs['attention_mask'],
        'labels': labels,
        'sample_ids': sample_ids,
    }
    
    if 'pixel_values' in inputs:
        output['pixel_values'] = inputs['pixel_values']
    if 'image_grid_thw' in inputs:
        output['image_grid_thw'] = inputs['image_grid_thw']
    if 'pixel_values_videos' in inputs:
        output['pixel_values_videos'] = inputs['pixel_values_videos']
    if 'video_grid_thw' in inputs:
        output['video_grid_thw'] = inputs['video_grid_thw']
    
    output['vggt_features'] = vggt_features if any(f is not None for f in vggt_features) else None
    
    return output
