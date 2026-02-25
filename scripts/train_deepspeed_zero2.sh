#!/bin/bash
# Multi-GPU training with torchrun + DeepSpeed ZeRO-2

NUM_GPUS=4
MASTER_PORT=29500

# Set visible GPUs
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Calculate effective batch size
BATCH_SIZE_PER_GPU=2
GRADIENT_ACCUM=2
# Effective batch size = 4 GPUs × 2 per_gpu × 2 accum = 16

torchrun --nnodes=1 --nproc_per_node=${NUM_GPUS} --master_port ${MASTER_PORT} \
    tools/train_qwen3_scan2cap.py \
    --deepspeed \
    --deepspeed_config scripts/zero2.json \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_deepspeed_zero2 \
    --epochs 3 \
    --batch_size ${BATCH_SIZE_PER_GPU} \
    --gradient_accumulation_steps ${GRADIENT_ACCUM} \
    --max_frames 16 \
    --lr 2e-5 \
    --log_every 10 \
    --save_every 500
