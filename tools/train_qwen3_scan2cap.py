#!/usr/bin/env python3
"""
Training script for Qwen3-VL-4B-Instruct + REPA on Scan2Cap.

This script trains the model for 1 epoch (or configurable) with REPA loss.

Usage:
    python tools/train_qwen3_scan2cap.py \
        --model_name Qwen/Qwen3-VL-4B-Instruct \
        --ann_train data/scan2cap_train_qwen3.json \
        --posed_images_root data/posed_images \
        --vggt_root data/vggt_features \
        --output_dir checkpoints/qwen3_scan2cap_repa \
        --epochs 1 \
        --batch_size 2 \
        --lr 2e-5 \
        --lambda_repa 0.1 \
        --max_frames 8
"""

import os
import sys
import argparse
import json
import contextlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoProcessor, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
import logging
import deepspeed
from deepspeed import DeepSpeedEngine
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from threeds.models.qwen3_vl_repa import Qwen3VLForCaptioningWithREPA
from threeds.data.scan2cap_qwen3 import Scan2CapQwen3Dataset, collate_fn_qwen3

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train Qwen3-VL + REPA on Scan2Cap')
    
    # Model args
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-VL-4B-Instruct',
                       help='Pretrained model name or path')
    parser.add_argument('--lambda_repa', type=float, default=0.1,
                       help='Weight for REPA loss')
    
    # LoRA args
    parser.add_argument('--use_lora', action='store_true',
                       help='Use LoRA for efficient fine-tuning')
    parser.add_argument('--lora_rank', type=int, default=8,
                       help='LoRA rank (r)')
    parser.add_argument('--lora_alpha', type=int, default=16,
                       help='LoRA alpha (scaling factor)')
    parser.add_argument('--lora_dropout', type=float, default=0.05,
                       help='LoRA dropout')
    parser.add_argument('--lora_target_modules', type=str, 
                       default='q_proj,k_proj,v_proj,o_proj',
                       help='Comma-separated list of target modules for LoRA')
    parser.add_argument('--vggt_dim', type=int, default=2048,
                       help='VGGT feature dimension')
    
    # Data args
    parser.add_argument('--ann_train', type=str, required=True,
                       help='Path to training annotation JSON')
    parser.add_argument('--posed_images_root', type=str, required=True,
                       help='Root directory for posed images')
    parser.add_argument('--vggt_root', type=str, default=None,
                       help='Root directory for VGGT features (optional)')
    parser.add_argument('--max_frames', type=int, default=8,
                       help='Maximum frames per scene')
    parser.add_argument('--skip_missing_vggt', action='store_true',
                       help='Skip samples without VGGT features')
    
    # Training args
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for checkpoints')
    parser.add_argument('--epochs', type=int, default=1,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=2,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--warmup_steps', type=int, default=100,
                       help='Warmup steps')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                       help='Gradient accumulation steps')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help='Max gradient norm for clipping')
    parser.add_argument('--bf16', action='store_true', default=True,
                       help='Use bfloat16 mixed precision training (default: True)')
    parser.add_argument('--no_bf16', dest='bf16', action='store_false',
                       help='Disable bfloat16 mixed precision training')
    parser.add_argument('--log_every', type=int, default=10,
                       help='Log every N steps')
    parser.add_argument('--save_every', type=int, default=500,
                       help='Save checkpoint every N steps')
    
    # System args
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Distributed training args
    # Note: DeepSpeed will add its own --deepspeed and --deepspeed_config arguments
    # via deepspeed.add_config_arguments() below
    parser.add_argument('--ddp', action='store_true',
                       help='Enable DDP (torchrun) for multi-GPU training')
    parser.add_argument('--local_rank', type=int, default=-1,
                       help='Local rank for distributed training')
    parser.add_argument('--world_size', type=int, default=1,
                       help='Number of distributed processes')
    
    # Add DeepSpeed config arguments (adds --deepspeed, --deepspeed_config, etc.)
    parser = deepspeed.add_config_arguments(parser)
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_optimizer_and_scheduler(model, args, num_training_steps):
    """Create optimizer and learning rate scheduler."""
    # Separate learning rates for projector and base model
    param_groups = [
        {
            'params': [p for n, p in model.named_parameters() 
                      if 'vggt_projector' in n and p.requires_grad],
            'lr': args.lr,
            'name': 'vggt_projector'
        },
        {
            'params': [p for n, p in model.named_parameters() 
                      if 'vggt_projector' not in n and p.requires_grad],
            'lr': args.lr * 0.1,  # Lower LR for base model
            'name': 'base_model'
        }
    ]
    
    
    # Initialize training engine
    if args.deepspeed:
        # Load DeepSpeed config and resolve "auto" values from script arguments
        import json as _json
        with open(args.deepspeed_config) as _f:
            ds_config = _json.load(_f)
        
        def _resolve(val, replacement):
            return replacement if val == "auto" else val
        
        ds_config["train_micro_batch_size_per_gpu"] = _resolve(
            ds_config.get("train_micro_batch_size_per_gpu", "auto"), args.batch_size)
        ds_config["gradient_accumulation_steps"] = _resolve(
            ds_config.get("gradient_accumulation_steps", "auto"), args.gradient_accumulation_steps)
        ds_config["train_batch_size"] = _resolve(
            ds_config.get("train_batch_size", "auto"),
            args.batch_size * args.gradient_accumulation_steps * args.world_size)
        ds_config["gradient_clipping"] = _resolve(
            ds_config.get("gradient_clipping", "auto"), args.max_grad_norm)
        
        # Remove optimizer from config - we pass our own optimizer to deepspeed.initialize()
        ds_config.pop("optimizer", None)
        
        # Allow custom optimizer with ZeRO-Offload (avoids DeepSpeedCPUAdam requirement
        # which fails when system CUDA version doesn't match PyTorch CUDA version)
        ds_config["zero_force_ds_cpu_optimizer"] = False
        
        if "fp16" in ds_config:
            ds_config["fp16"]["enabled"] = _resolve(
                ds_config["fp16"].get("enabled", "auto"), False)
        if "bf16" in ds_config:
            ds_config["bf16"]["enabled"] = _resolve(
                ds_config["bf16"].get("enabled", "auto"), True)
        
        # Create optimizer ourselves so DeepSpeed doesn't fall back to DummyOptim
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=num_training_steps,
        )
        
        model_engine, optimizer, _, scheduler = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=ds_config,
            model_parameters=model.parameters(),
            lr_scheduler=scheduler,
        )
        
        scheduler.warmup_min_lr = 0
        scheduler.warmup_max_lr = args.lr
        scheduler.warmup_num_steps = args.warmup_steps
        scheduler.total_num_steps = num_training_steps
            
        logger.info(f"DeepSpeed initialized with config: {args.deepspeed_config}")
        logger.info(f"DeepSpeed rank: {model_engine.local_rank}")
        logger.info(f"Batch size per GPU: {args.batch_size}")
        logger.info(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        logger.info(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps * args.world_size}")
    elif args.ddp:
        # DDP with regular PyTorch optimizer/scheduler
        logger.info("Initializing DDP...")
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=num_training_steps,
        )
        model_engine = None
    else:
        # Single GPU
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=num_training_steps,
        )
        model_engine = None
    
    return optimizer, scheduler, model_engine


def train_epoch(model, dataloader, optimizer, scheduler, args, epoch, model_engine=None):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0
    total_lm_loss = 0
    total_repa_loss = 0
    num_batches = 0
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for step, batch in enumerate(pbar):
        # Move batch to device
        batch = {
            k: v.to(args.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        
        # Forward pass with optional bf16 autocast (for non-DeepSpeed)
        # DeepSpeed handles bf16 internally via its config
        use_autocast = getattr(args, 'bf16', True) and model_engine is None
        ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext()
        
        with ctx:
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                labels=batch['labels'],
                pixel_values=batch.get('pixel_values'),
                image_grid_thw=batch.get('image_grid_thw'),
                vggt_features=batch.get('vggt_features')
            )
        
        loss = outputs.loss / args.gradient_accumulation_steps
        
        # Backward pass (DeepSpeed, DDP, or regular)
        if model_engine is not None and not isinstance(model_engine, DDP):
            # DeepSpeed handles backward and mixed precision internally
            model_engine.backward(loss)
        else:
            # DDP or regular PyTorch
            loss.backward()
        
        # Accumulate losses for logging
        cur_loss = outputs.loss.item()
        cur_lm_loss = outputs.repa_info['lm_loss'] if hasattr(outputs, 'repa_info') else cur_loss
        cur_repa_loss = outputs.repa_info['repa_loss'] if hasattr(outputs, 'repa_info') else 0.0
        total_loss += cur_loss
        total_lm_loss += cur_lm_loss
        total_repa_loss += cur_repa_loss
        num_batches += 1
        
        # Update weights
        if (step + 1) % args.gradient_accumulation_steps == 0:
            if model_engine is not None and not isinstance(model_engine, DDP):
                # DeepSpeed handles clipping and step internally
                model_engine.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        
        # Logging (show per-step values for trend visibility)
        if (step + 1) % args.log_every == 0:
            avg_loss = total_loss / num_batches
            avg_lm_loss = total_lm_loss / num_batches
            avg_repa_loss = total_repa_loss / num_batches
            
            pbar.set_postfix({
                'loss': f'{cur_loss:.4f}',
                'lm': f'{cur_lm_loss:.4f}',
                'repa': f'{cur_repa_loss:.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.2e}'
            })
            
            cos_sim = outputs.repa_info.get('mean_cosine_sim', 0.0) if hasattr(outputs, 'repa_info') else 0.0
            logger.info(
                f"Step {step+1}/{len(dataloader)}: "
                f"loss={cur_loss:.4f} (avg={avg_loss:.4f}), "
                f"lm={cur_lm_loss:.4f}, repa={cur_repa_loss:.4f}, "
                f"cos_sim={cos_sim:.4f}, lr={scheduler.get_last_lr()[0]:.2e}"
            )
        
        # Save checkpoint
        if (step + 1) % args.save_every == 0:
            checkpoint_dir = os.path.join(args.output_dir, f'checkpoint-{epoch}-{step+1}')
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            model.save_pretrained(checkpoint_dir)
            logger.info(f"Saved checkpoint to {checkpoint_dir}")
    
    return total_loss / num_batches


def main():
    args = parse_args()

    # Setup distributed training
    if args.deepspeed or args.ddp:
        # Initialize distributed backend
        if args.local_rank == -1:
            args.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        if args.world_size == 1:
            args.world_size = int(os.environ.get("WORLD_SIZE", 1))
        
        # Map our args to DeepSpeed-compatible names for "auto" config resolution
        if args.deepspeed:
            # DeepSpeed looks for these specific argument names
            if not hasattr(args, 'train_micro_batch_size_per_gpu'):
                args.train_micro_batch_size_per_gpu = args.batch_size
            if not hasattr(args, 'train_batch_size'):
                args.train_batch_size = (
                    args.batch_size * 
                    args.gradient_accumulation_steps * 
                    args.world_size
                )
        
        if args.ddp:
            # Initialize process group for DDP
            if not dist.is_initialized():
                dist.init_process_group(
                    backend='nccl',
                    init_method='env://',
                    world_size=args.world_size,
                    rank=args.local_rank
                )
            logger.info(f"DDP initialized: rank {args.local_rank}/{args.world_size}")
        
        torch.cuda.set_device(args.local_rank)
        args.device = torch.device("cuda", args.local_rank)
        
        # Only print on rank 0
        if args.local_rank != 0:
            logger.setLevel(logging.WARNING)
    
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save args (convert device to string for JSON serialization)
    args_dict = vars(args).copy()
    if 'device' in args_dict and hasattr(args_dict['device'], '__str__'):
        args_dict['device'] = str(args_dict['device'])
    
    with open(os.path.join(args.output_dir, 'train_args.json'), 'w') as f:
        json.dump(args_dict, f, indent=2)
    
    logger.info("=" * 80)
    logger.info("Training Qwen3-VL + REPA on Scan2Cap")
    logger.info("=" * 80)
    logger.info(f"Arguments:\n{json.dumps(args_dict, indent=2)}")
    
    # Load processor
    logger.info(f"\nLoading processor from {args.model_name}...")
    processor = AutoProcessor.from_pretrained(args.model_name)
    
    # Load model
    logger.info(f"Loading model from {args.model_name}...")
    
    # First load base model
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    config = Qwen3VLConfig.from_pretrained(args.model_name)
    
    # Add REPA config
    config.lambda_repa = args.lambda_repa
    config.vggt_dim = args.vggt_dim
    
    # Load model with REPA
    # Determine dtype: bf16 by default (matches DeepSpeed config), falls back to fp32
    model_dtype = torch.bfloat16 if getattr(args, 'bf16', True) else torch.float32
    logger.info(f"Loading model with dtype: {model_dtype}")
    
    model = Qwen3VLForCaptioningWithREPA.from_pretrained(
        args.model_name,
        config=config,
        torch_dtype=model_dtype,
        device_map=args.device,
        trust_remote_code=True
    )
    
    # Apply LoRA if enabled
    if args.use_lora:
        logger.info("\nApplying LoRA configuration...")
        
        # Parse target modules
        target_modules = [m.strip() for m in args.lora_target_modules.split(',')]
        
        # LoRA config
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        # Apply LoRA to model
        model = get_peft_model(model, lora_config)
        
        logger.info(f"LoRA applied with rank={args.lora_rank}, alpha={args.lora_alpha}")
        logger.info(f"Target modules: {target_modules}")
        
        # Print trainable parameters
        model.print_trainable_parameters()
    else:
        # Regular freezing strategy (no LoRA)
        pass
    
    
    # Freeze only vision encoder, train LLM backbone + projector
    for name, param in model.named_parameters():
        if 'visual' in name or 'vision' in name:
            # Freeze vision encoder (keep pre-trained weights)
            param.requires_grad = False
        else:
            # Train LLM backbone, LM head, and projector
            # param.requires_grad = True
            pass
    
    # Ensure vggt_projector is trainable
    for name, param in model.named_parameters():
        if 'vggt_projector' in name:
            param.requires_grad = True
    
    # Log trainable parameters
    trainable_params = model.get_trainable_params()
    logger.info(f"\nTrainable parameters:")
    for k, v in trainable_params.items():
        logger.info(f"  {k}: {v:,} ({v/1e6:.2f}M)")
    
    # Create dataset
    logger.info(f"\nLoading dataset from {args.ann_train}...")
    dataset = Scan2CapQwen3Dataset(
        annotation_file=args.ann_train,
        posed_images_root=args.posed_images_root,
        vggt_root=args.vggt_root,
        processor=processor,
        max_frames=args.max_frames,
        skip_missing_vggt=args.skip_missing_vggt
    )
    
    logger.info(f"Dataset size: {len(dataset)}")
    
    # Create dataloader
    from functools import partial
    collate_fn = partial(collate_fn_qwen3, processor=processor)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Create optimizer and scheduler
    num_training_steps = len(dataloader) * args.epochs // args.gradient_accumulation_steps
    logger.info(f"\nTotal training steps: {num_training_steps}")
    
    optimizer, scheduler, model_engine = create_optimizer_and_scheduler(model, args, num_training_steps)
    
    # Training loop
    logger.info("\n" + "=" * 80)
    logger.info("Starting training")
    logger.info("=" * 80 + "\n")
    
    for epoch in range(args.epochs):
        avg_loss = train_epoch(model, dataloader, optimizer, scheduler, args, epoch, model_engine)
        logger.info(f"\nEpoch {epoch} completed. Average loss: {avg_loss:.4f}")
        
        # Save epoch checkpoint
        checkpoint_dir = os.path.join(args.output_dir, f'epoch-{epoch}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        processor.save_pretrained(checkpoint_dir)
        logger.info(f"Saved checkpoint to {checkpoint_dir}")
    
    # Save final checkpoint
    final_dir = os.path.join(args.output_dir, 'final')
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    
    logger.info("\n" + "=" * 80)
    logger.info(f"Training completed! Model saved to {final_dir}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
