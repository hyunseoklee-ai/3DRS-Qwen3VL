"""
Scan2Cap dataset loader for Qwen3-VL + REPA baseline.

This dataset loads:
- Scan2Cap annotations (Qwen3-VL format)
- posed_images from Video-3D-LLM dataset
- VGGT features (pre-extracted or on-the-fly)

Directory structure expected:
- posed_images_root/
  └── scannet_frames_25k/
      └── {scene_id}/
          ├── color/
          │   ├── 0.jpg
          │   ├──1.jpg
          │   └── ...
          └── pose/
              ├── 0.txt
              └── ...

- vggt_root/ (if using pre-extracted features)
  └── {scene_id}/
      └── {object_id}/
          └── features.pt  # (num_views, h_vggt, w_vggt, vggt_dim)

- annotation_file: JSON file in Qwen3-VL format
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
    Dataset for Scan2Cap with Qwen3-VL + REPA.
    
    Args:
        annotation_file: Path to Scan2Cap annotation JSON (Qwen3-VL format)
        posed_images_root: Root directory for posed images
        vggt_root: Root directory for VGGT features (optional)
        processor: Qwen3-VL processor
        max_frames: Maximum number of frames to sample per scene (default: 8)
        skip_missing_vggt: If True, skip samples without VGGT features
    """
    
    def __init__(
        self,
        annotation_file: str,
        posed_images_root: str,
        vggt_root: Optional[str] = None,
        processor: Optional[Any] = None,
        max_frames: int = 8,
        skip_missing_vggt: bool = False
    ):
        super().__init__()
        
        self.annotation_file = annotation_file
        self.posed_images_root = posed_images_root
        self.vggt_root = vggt_root
        self.processor = processor
        self.max_frames = max_frames
        self.skip_missing_vggt = skip_missing_vggt
        
        # Load annotations
        print(f"Loading annotations from: {annotation_file}")
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)
        
        print(f"Loaded {len(self.annotations)} samples from {annotation_file}")
        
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
    
    def _get_vggt_path(self, scene_id: str) -> str:
        """Return the expected path for a scene's VGGT feature file."""
        return os.path.join(self.vggt_root, scene_id, 'vggt.npz')

    def _vggt_exists(self, annotation: Dict) -> bool:
        """Check if VGGT features exist for this annotation's scene."""
        if self.vggt_root is None:
            return False

        scene_id = self._extract_scene_id(annotation)
        if scene_id is None:
            return False

        return os.path.exists(self._get_vggt_path(scene_id))

    def _extract_scene_id(self, annotation: Dict) -> Optional[str]:
        """Extract scene_id from an annotation dict."""
        if 'scene_id' in annotation:
            return annotation['scene_id']
        if 'images' in annotation and annotation['images']:
            first_image = annotation['images'][0]
            parts = first_image.split('/')
            if len(parts) >= 3:
                return parts[2]
        if 'metadata' in annotation and 'scene_id' in annotation['metadata']:
            return annotation['metadata']['scene_id']
        return None

    def _load_vggt_features(self, annotation: Dict) -> Optional[torch.Tensor]:
        """
        Load pre-extracted VGGT features from scene-level .npz file.

        The .npz (saved by extract_vggt_feature.py) contains:
            feature : (1, S, P_total, 2C)  -- aggregated tokens (4-D)
            ps_idx  : int                   -- where patch tokens start per frame
            h_patch : int                   -- patch grid height  (optional, for reshaping)
            w_patch : int                   -- patch grid width   (optional, for reshaping)

        Returns:
            Patch features as (S', h_patch, w_patch, 2C) or None
            where S' = min(S, max_frames)
        """
        if self.vggt_root is None:
            return None

        scene_id = self._extract_scene_id(annotation)
        if scene_id is None:
            return None

        vggt_path = self._get_vggt_path(scene_id)
        if not os.path.exists(vggt_path):
            if not self.skip_missing_vggt:
                print(f"Warning: VGGT features not found: {vggt_path}")
            return None

        try:
            data = np.load(vggt_path)
            feature = data['feature']        # (1, S, P_total, 2C)
            ps_idx = int(data['ps_idx'])

            # feature is 4-D: (1, S, P_total, dim)
            feature = torch.from_numpy(feature).squeeze(0)  # (S, P_total, dim)
            S, P_total, dim = feature.shape

            # Strip special tokens -> patch tokens only
            patch_features = feature[:, ps_idx:, :]  # (S, num_patches, dim)
            num_patches = patch_features.shape[1]

            # Determine spatial grid dimensions
            if 'h_patch' in data and 'w_patch' in data:
                h_patch = int(data['h_patch'])
                w_patch = int(data['w_patch'])
            else:
                # Fallback: width is always 518//14=37, derive height
                w_patch = 37
                h_patch = num_patches // w_patch

            patch_features = patch_features.reshape(S, h_patch, w_patch, dim)

            # Subsample frames to match max_frames used in training
            if S > self.max_frames:
                indices = np.linspace(0, S - 1, num=self.max_frames, dtype=int)
                patch_features = patch_features[indices]

            return patch_features
        except Exception as e:
            print(f"Error loading VGGT features from {vggt_path}: {e}")
            return None
    
    def _load_posed_images(
        self,
        scene_id: str,
        frame_indices: Optional[List[int]] = None
    ) -> List[Image.Image]:
        """
        Load posed images for a scene.
        
        Args:
            scene_id: ScanNet scene ID (e.g., 'scene0000_00')
            frame_indices: List of frame indices to load (if None, sample uniformly)
        
        Returns:
            List of PIL Images
        """
        scene_dir = os.path.join(
            self.posed_images_root,
            'scannet_frames_25k',
            scene_id
        )
        
        color_dir = os.path.join(scene_dir, 'color')
        
        if not os.path.exists(color_dir):
            raise ValueError(f"Scene color directory not found: {color_dir}")
        
        # Get available frame indices
        available_frames = sorted([
            int(f.split('.')[0])
            for f in os.listdir(color_dir)
            if f.endswith('.jpg')
        ])
        
        if not available_frames:
            raise ValueError(f"No frames found in {color_dir}")
        
        # Sample frames if not specified
        if frame_indices is None:
            num_frames = min(self.max_frames, len(available_frames))
            # Uniform sampling
            step = len(available_frames) / num_frames
            frame_indices = [
                available_frames[int(i * step)]
                for i in range(num_frames)
            ]
        
        # Load images
        images = []
        for frame_idx in frame_indices:
            img_path = os.path.join(color_dir, f"{frame_idx}.jpg")
            
            if not os.path.exists(img_path):
                print(f"Warning: Frame not found: {img_path}, using closest available")
                # Find closest available frame
                closest_idx = min(available_frames, key=lambda x: abs(x - frame_idx))
                img_path = os.path.join(color_dir, f"{closest_idx}.jpg")
            
            try:
                img = Image.open(img_path).convert('RGB')
                images.append(img)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                # Create dummy image
                images.append(Image.new('RGB', (640, 480), color='black'))
        
        return images
    
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single sample.
        
        Returns:
            Dictionary with:
                - sample_id: Unique sample identifier
                - scene_id: ScanNet scene ID
                - object_id: Object ID
                - images: List of PIL Images
                - caption: Ground truth caption
                - vggt_feat: VGGT features (num_views, h_vggt, w_vggt, vggt_dim) or None
        """
        annotation = self.annotations[idx]
        
        # Extract metadata
        sample_id = annotation.get('id', idx)
        
        scene_id = self._extract_scene_id(annotation)
        if scene_id is None:
            print(f"Warning: Cannot find scene_id in annotation {idx}, using 'unknown'")
            scene_id = 'unknown'
        
        # Extract object_id
        if 'object_id' in annotation:
            object_id = annotation['object_id']
        elif 'metadata' in annotation and 'object_id' in annotation['metadata']:
            object_id = annotation['metadata']['object_id']
        else:
            object_id = None
        
        # Extract caption (support both formats)
        if 'conversations' in annotation:
            # Qwen3-VL conversation format
            caption = None
            for conv in annotation['conversations']:
                if conv.get('role') == 'assistant' or conv.get('from') == 'gpt':
                    caption = conv.get('content', conv.get('value'))
                    break
        elif 'caption' in annotation:
            caption = annotation['caption']
        else:
            caption = ""
        
        # Load posed images
        if 'images' in annotation and annotation['images']:
            # Load from 'images' field (paths list)
            images = []
            for img_path in annotation['images'][:self.max_frames]:  # Limit to max_frames
                # Handle different path formats
                # Expected: scannet/posed_images/scene0000_00/01140.jpg
                if img_path.startswith('scannet/posed_images/'):
                    img_path = img_path.replace('scannet/posed_images/', '')
                
                # Current structure: posed_images/posed_images/scene_id/XXXXX.jpg
                # Try both possible locations
                possible_paths = [
                    os.path.join(self.posed_images_root, 'posed_images', img_path),  # Double posed_images
                    os.path.join(self.posed_images_root, img_path),  # Single posed_images
                ]
                
                full_path = None
                for path in possible_paths:
                    if os.path.exists(path):
                        full_path = path
                        break
                
                if full_path:
                    try:
                        img = Image.open(full_path).convert('RGB')
                        images.append(img)
                    except Exception as e:
                        print(f"Warning: Cannot load {full_path}: {e}")
                        images.append(Image.new('RGB', (640, 480), color='black'))
                else:
                    print(f"Warning: Image not found in any location: {img_path}")
                    images.append(Image.new('RGB', (640, 480), color='black'))
            
            if not images:
                print(f"Warning: No images loaded for sample {sample_id}")
                images = [Image.new('RGB', (640, 480), color='black')]
        else:
            # Fallback to frame_indices method
            frame_indices = annotation.get('frame_indices')
            try:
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
            'annotation': annotation  # Keep full annotation for reference
        }


def collate_fn_qwen3(batch: List[Dict], processor: AutoProcessor) -> Dict[str, Any]:
    """
    Collate function for Qwen3-VL batch processing.
    
    Args:
        batch: List of samples from Scan2CapQwen3Dataset
        processor: Qwen3-VL processor
    
    Returns:
        Dictionary with:
            - input_ids: (batch_size, seq_len)
            - attention_mask: (batch_size, seq_len)
            - labels: (batch_size, seq_len)
            - pixel_values: Tensor or List of tensors
            - image_grid_thw: (num_total_images, 3)
            - vggt_features: List[Tensor] or None
                Each tensor: (num_images, h_vggt, w_vggt, vggt_dim)
            - sample_ids: List of sample IDs
    """
    sample_ids = [item['sample_id'] for item in batch]
    
    # Prepare messages for processor
    messages_batch = []
    images_batch = []
    captions_batch = []
    
    for item in batch:
        images = item['images']
        caption = item['caption']
        
        # Create Qwen3-VL conversation format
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
    
    # Process with Qwen3-VL processor
    # Apply chat template
    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in messages_batch
    ]
    
    # Process images and text together
    inputs = processor(
        text=texts,
        images=images_batch if images_batch else None,
        padding=True,
        return_tensors="pt"
    )
    
    # Create labels: mask everything except assistant response with -100
    # Qwen3-VL chat format: ...<|im_start|>assistant\n{response}<|im_end|>

    labels = inputs['input_ids'].clone()
    im_start_id = processor.tokenizer.convert_tokens_to_ids('<|im_start|>')
    nl_tokens = processor.tokenizer.encode('\n', add_special_tokens=False)
    assistant_tokens = processor.tokenizer.encode('assistant', add_special_tokens=False)

    for i in range(labels.shape[0]):
        ids = labels[i].tolist()
        # Find last <|im_start|> followed by "assistant" tokens — that's the response header
        target_pos = -1
        for j in range(len(ids) - len(assistant_tokens)):
            if ids[j] == im_start_id:
                # Check if next tokens spell "assistant"
                match = True
                for k, tok in enumerate(assistant_tokens):
                    if j + 1 + k >= len(ids) or ids[j + 1 + k] != tok:
                        match = False
                        break
                if match:
                    # Mask everything up to and including the "\n" after "assistant"
                    header_end = j + 1 + len(assistant_tokens)
                    # Skip newline token(s) after "assistant"
                    while header_end < len(ids) and ids[header_end] in nl_tokens:
                        header_end += 1
                    target_pos = header_end
        if target_pos > 0:
            labels[i, :target_pos] = -100
        else:
            # No assistant header found — mask entire sequence to avoid garbage loss
            labels[i, :] = -100
    
    # Collect VGGT features
    vggt_features = []
    for item in batch:
        vggt_feat = item['vggt_feat']
        if vggt_feat is not None:
            # Ensure correct shape: (num_images, h, w, dim)
            if vggt_feat.ndim == 3:
                # Add num_images dimension
                vggt_feat = vggt_feat.unsqueeze(0)
            vggt_features.append(vggt_feat)
        else:
            # No VGGT features for this sample
            vggt_features.append(None)
    
    # Prepare output dictionary
    output = {
        'input_ids': inputs['input_ids'],
        'attention_mask': inputs['attention_mask'],
        'labels': labels,
        'sample_ids': sample_ids,
    }
    
    # Add visual inputs
    if 'pixel_values' in inputs:
        output['pixel_values'] = inputs['pixel_values']
    if 'image_grid_thw' in inputs:
        output['image_grid_thw'] = inputs['image_grid_thw']
    if 'pixel_values_videos' in inputs:
        output['pixel_values_videos'] = inputs['pixel_values_videos']
    if 'video_grid_thw' in inputs:
        output['video_grid_thw'] = inputs['video_grid_thw']
    
    # Add VGGT features (List, not stacked since they may have different shapes)
    output['vggt_features'] = vggt_features if any(f is not None for f in vggt_features) else None
    
    return output
