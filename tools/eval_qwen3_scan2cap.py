#!/usr/bin/env python3
"""
Evaluation script for Qwen3-VL + REPA on Scan2Cap.

This script generates captions for the eval/test set and computes metrics.

Usage:
    python tools/eval_qwen3_scan2cap.py \
        --model_path checkpoints/qwen3_scan2cap_repa/final \
        --ann_eval data/scan2cap_val_qwen3.json \
        --posed_images_root data/posed_images \
        --output_file results/qwen3_scan2cap.jsonl \
        --max_frames 8 \
        --batch_size 1
"""

import os
import sys
import argparse
import json
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from tqdm import tqdm
import logging

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from threeds.models.qwen3_vl_repa import Qwen3VLForCaptioningWithREPA
from threeds.data.scan2cap_qwen3 import Scan2CapQwen3Dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Qwen3-VL + REPA on Scan2Cap')
    
    # Model args
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    
    # Data args
    parser.add_argument('--ann_eval', type=str, required=True,
                       help='Path to evaluation annotation JSON')
    parser.add_argument('--posed_images_root', type=str, required=True,
                       help='Root directory for posed images')
    parser.add_argument('--max_frames', type=int, default=8,
                       help='Maximum frames per scene')
    
    # Generation args
    parser.add_argument('--output_file', type=str, required=True,
                       help='Output JSONL file for predictions')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for evaluation')
    parser.add_argument('--max_new_tokens', type=int, default=128,
                       help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Generation temperature')
    parser.add_argument('--top_p', type=float, default=0.9,
                       help='Top-p sampling')
    
    # System args
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    return parser.parse_args()


@torch.no_grad()
def generate_captions(model, dataloader, processor, args):
    """Generate captions for all samples."""
    model.eval()
    
    results = []
    
    pbar = tqdm(dataloader, desc='Generating captions')
    
    for batch in pbar:
        sample_ids = batch['sample_ids']
        
        # Prepare inputs for generation (no labels)
        generation_inputs = {}
        
        # Build prompt messages
        for i, sample_id in enumerate(sample_ids):
            # Get original sample data
            sample_idx = [j for j, s in enumerate(dataloader.dataset.annotations) 
                         if s.get('id', j) == sample_id][0]
            sample = dataloader.dataset[sample_idx]
            
            images = sample['images']
            
            # Create generation prompt
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"} for _ in images
                    ] + [{"type": "text", "text": "Describe this scene."}]
                }
            ]
            
            # Process with processor
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Process inputs
            inputs = processor(
                text=[text],
                images=images,
                return_tensors="pt"
            )
            
            # Move to device
            inputs = {
                k: v.to(args.device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            
            # Generate
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=True
            )
            
            # Decode
            generated_text = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
            
            # Extract assistant response (after the prompt)
            # This is a simple approach - may need refinement
            if "assistant" in generated_text.lower():
                pred_caption = generated_text.split("assistant")[-1].strip()
            else:
                pred_caption = generated_text.strip()
            
            # Get ground truth captions
            gt_captions = []
            if 'conversations' in sample['annotation']:
                for conv in sample['annotation']['conversations']:
                    if conv.get('role') == 'assistant' or conv.get('from') == 'gpt':
                        gt_captions.append(conv.get('content', conv.get('value')))
            elif 'caption' in sample['annotation']:
                gt_captions.append(sample['annotation']['caption'])
            
            # Store result
            result = {
                'sample_id': sample_id,
                'scene_id': sample['scene_id'],
                'object_id': sample['object_id'],
                'pred_response': pred_caption,
                'gt_response': gt_captions if gt_captions else [""]
            }
            
            results.append(result)
    
    return results


def compute_metrics(results_file):
    """Compute Scan2Cap metrics using existing eval script."""
    logger.info(f"\nComputing metrics from {results_file}...")
    
    # Import metrics from existing 3D-RS eval script
    try:
        from llava.eval.caption_eval.bleu.bleu import Bleu
        from llava.eval.caption_eval.rouge.rouge import Rouge
        from llava.eval.caption_eval.meteor.meteor import Meteor
        from llava.eval.caption_eval.cider.cider import Cider
    except ImportError:
        logger.warning("Could not import 3D-RS evaluation metrics. "
                      "Please run the metrics manually using llava/eval/eval_scan2cap.py")
        return None
    
    # Load results
    with open(results_file, 'r') as f:
        data = [json.loads(line.strip()) for line in f.readlines()]
    
    # Prepare for evaluation
    cider = Cider()
    bleu = Bleu()
    meteor = Meteor()
    rouge = Rouge()
    
    res, gts = {}, {}
    for item in data:
        # Format: add sos/eos, lowercase, tokenize punctuation
        res[item['sample_id']] = [
            'sos ' + item['pred_response'].replace('.', ' . ').replace(',', ' , ').lower() + ' eos'
        ]
        gts[item['sample_id']] = [
            'sos ' + gt.replace('.', ' . ').replace(',', ' , ').lower() + ' eos'
            for gt in item['gt_response']
        ]
    
    # Compute metrics
    cider_score = cider.compute_score(gts, res)
    bleu_score = bleu.compute_score(gts, res)
    meteor_score = meteor.compute_score(gts, res)
    rouge_score = rouge.compute_score(gts, res)
    
    metrics = {
        'CIDEr': cider_score[0] * 100,
        'BLEU-4': bleu_score[0][-1] * 100,
        'METEOR': meteor_score[0] * 100,
        'ROUGE': rouge_score[0] * 100
    }
    
    return metrics


def main():
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("Evaluating Qwen3-VL + REPA on Scan2Cap")
    logger.info("=" * 80)
    logger.info(f"Arguments:\n{json.dumps(vars(args), indent=2)}")
    
    # Load processor
    logger.info(f"\nLoading processor from {args.model_path}...")
    processor = AutoProcessor.from_pretrained(args.model_path)
    
    # Load model
    logger.info(f"Loading model from {args.model_path}...")
    model = Qwen3VLForCaptioningWithREPA.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        trust_remote_code=True
    )
    
    # Create dataset (no VGGT features needed for eval)
    logger.info(f"\nLoading dataset from {args.ann_eval}...")
    dataset = Scan2CapQwen3Dataset(
        annotation_file=args.ann_eval,
        posed_images_root=args.posed_images_root,
        vggt_root=None,  # No VGGT needed for eval
        processor=processor,
        max_frames=args.max_frames,
        skip_missing_vggt=False
    )
    
    logger.info(f"Dataset size: {len(dataset)}")
    
    # Create dataloader
    from functools import partial
    from threeds.data.scan2cap_qwen3 import collate_fn_qwen3
    collate_fn = partial(collate_fn_qwen3, processor=processor)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    # Generate captions
    logger.info("\nGenerating captions...")
    results = generate_captions(model, dataloader, processor, args)
    
    # Save results
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    logger.info(f"\nSaved predictions to {args.output_file}")
    
    # Compute metrics
    metrics = compute_metrics(args.output_file)
    
    if metrics is not None:
        logger.info("\n" + "=" * 80)
        logger.info("Evaluation Results:")
        logger.info("=" * 80)
        for metric_name, value in metrics.items():
            logger.info(f"{metric_name}: {value:.2f}")
        logger.info("=" * 80)
        
        # Save metrics
        metrics_file = args.output_file.replace('.jsonl', '_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"\nSaved metrics to {metrics_file}")
    
    logger.info("\nEvaluation completed!")


if __name__ == '__main__':
    main()
