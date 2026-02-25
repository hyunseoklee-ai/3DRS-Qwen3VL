#!/bin/bash
# Quick training script for Qwen3-VL + REPA

# Option 1: Full fine-tuning (default)
# python tools/train_qwen3_scan2cap.py \
#     --model_name Qwen/Qwen3-VL-2B-Instruct \
#     --ann_train data/scan2cap_train_mini.json \
#     --posed_images_root data/posed_images \
#     --output_dir checkpoints/quick_test_lora \
#     --epochs 1 \
#     --batch_size 1 \
#     --max_frames 8 \
#     --use_lora \
#     --lora_rank 8 \
#     --lora_alpha 16 \
#     --log_every 1
# NUM_GPUS
NUM_GPUS=2
deepspeed --num_gpus=$NUM_GPUS tools/train_qwen3_scan2cap.py \
    --deepspeed \
    --deepspeed_config scripts/zero3.json \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_mini.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/quick_test_lora \
    --epochs 1 \
    --batch_size 1 \
    --max_frames 8 \
    --use_lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --log_every 1
    

# Option 2: LoRA fine-tuning (memory efficient)
# Uncomment below to use LoRA
# python tools/train_qwen3_scan2cap.py \
#     --model_name Qwen/Qwen3-VL-2B-Instruct \
#     --ann_train data/scan2cap_train_mini.json \
#     --posed_images_root data/posed_images \
#     --output_dir checkpoints/quick_test_lora \
#     --use_lora \
#     --lora_rank 8 \
#     --lora_alpha 16 \
#     --epochs 1 \
#     --batch_size 2 \
#     --max_frames 8 \
#     --log_every 1
